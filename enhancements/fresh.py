"""Fresh matched continuation, with an optional token-matched width check."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import time

import torch

from next_round_regimes import eligible_pool
from positive_regime_confirmation import configured
from revision_batch_width import matched_subset
from revision_saved_audit import read
from third_eye.cluster import require_gpu_allocation
from third_eye.data.splits import load_manifest
from third_eye.evaluation.final import load_final_manifest
from third_eye.evaluation.runner import generate_greedy, verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.experiments.regime_revision import unique_batch
from third_eye.io import digest, file_digest, write_json
from third_eye.training.hf_backend import HFBackend
from third_eye.updates.corrections import collect_corrections

from pilot import assert_prior, check_zero_update, fixture_logits, install_prior


DEVELOPMENT_SEEDS = tuple(range(2026122400, 2026122408))
CONFIRMATION_SEEDS = tuple(range(2026122500, 2026122520))
# At eight example presentations per step, 24 steps give six full passes
# through the wide batch and 24 full passes through the narrow batch.
WIDTH_STEPS = 24


def width_batches(backend, pool, seed):
    wide = unique_batch(pool, 32, seed)
    if wide is None:
        return {}
    lengths = [sum(token != -100 for token in
                   backend._encode(row.example.prompt, row.completion)["labels"][1:]) for row in wide]
    subset = matched_subset(lengths)
    narrow = [wide[i] for i in subset]
    exposure = {8: (WIDTH_STEPS*8//8) * sum(lengths[i] for i in subset),
                32: (WIDTH_STEPS*8//32) * sum(lengths)}
    if abs(exposure[8]-exposure[32]) / exposure[32] > .005:
        raise ValueError("Supervised-token exposure differs by more than 0.5%")
    return {8: (narrow, exposure[8]), 32: (wide, exposure[32])}


def verdicts(backend, items, verifier):
    result = {}
    for role, examples in items.items():
        generated = generate_greedy(backend, examples, 512, [0] * len(examples))
        outcomes = verify_completions(verifier, examples, generated)
        result[role] = [{"id": ex.id, "passed": bool(value)}
                        for ex, value in zip(examples, outcomes, strict=True)]
    return result


def run(args):
    require_gpu_allocation()
    started = time.monotonic()
    seed_set = DEVELOPMENT_SEEDS if args.phase == "development" else CONFIRMATION_SEEDS
    if args.seed not in seed_set:
        raise ValueError("Seed is outside the declared phase")
    if args.width and args.phase != "confirmation":
        raise ValueError("Width sensitivity requires the confirmation protocol")
    req = read(args.request)
    for field in ("config", "manifest", "final_manifest"):
        if file_digest(req[field]) != req[field + "_sha256"]:
            raise ValueError(f"Frozen {field} checksum differs")
    _, development = load_manifest(req["manifest"])
    _, final = load_final_manifest(req["final_manifest"], req["manifest"])
    items = ({role: values for role, values in development.items()
              if role in ("target_dev", "ood_dev", "retention_dev")}
             if args.phase == "development" else final)
    cfg = configured(req, args.seed)
    t = cfg.training
    if (t.micro_batch_size, t.gradient_accumulation_steps, t.dropout) != (1, 8, 0):
        raise ValueError("Matched exposure requires the frozen training configuration")
    backend = HFBackend(cfg)
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    parent = backend.snapshot()
    check_zero_update(parent)
    args.output.mkdir(parents=True, exist_ok=False)
    seed = args.seed
    initial_pool, _ = collect_corrections(backend, development["train"], verifier, cfg.protocol, seed)
    first = unique_batch(eligible_pool(backend, initial_pool)[0], 8, seed + 17)
    if first is None:
        write_json(args.output / "terminal.json", {"seed": seed, "reason": "initial correction scarcity"})
        return
    backend.train(first, seed + 101, max_steps=25)
    prior = backend.snapshot()
    pool, _ = collect_corrections(backend, development["train"], verifier, cfg.protocol, seed + 10_000)
    eligible, _ = eligible_pool(backend, pool)
    if args.width:
        branches = width_batches(backend, eligible, seed + 10_019)
    else:
        batch = unique_batch(eligible, 8, seed + 10_019)
        branches = {8: (batch, None)} if batch else {}
    if not branches:
        write_json(args.output / "terminal.json", {"seed": seed, "reason": "continuation correction scarcity"})
        return
    steps = WIDTH_STEPS if args.width else 25
    write_json(args.output / "commitment.json", {
        "seed": seed, "phase": args.phase, "steps": steps, "config_sha256": cfg.fingerprint,
        "first_batch_sha256": digest([row.to_dict() for row in first]),
        "donors": {str(k): {"batch_sha256": digest([row.to_dict() for row in v[0]]),
                            "supervised_tokens": v[1]} for k, v in branches.items()},
        "items_sha256": {role: digest([x.id for x in group]) for role, group in items.items()}})
    backend.restore(parent)
    m0 = verdicts(backend, items, verifier)
    backend.restore(prior)
    m1 = verdicts(backend, items, verifier)
    initial_prior_logits = fixture_logits(backend, development["train"])
    result = {"m0": m0, "m1": m1, "widths": {}}
    for width, (batch, _) in branches.items():
        d = {}
        for arm, start in (("d", parent), ("s", prior)):
            backend.restore(start)
            fit = backend.train(batch, seed + 10_031, max_steps=steps)
            if fit["optimizer_steps"] != steps:
                raise ValueError("Fresh arm optimizer budget changed")
            d[arm] = verdicts(backend, items, verifier)
            if arm == "d":
                direct = backend.snapshot()
        backend.restore(parent)
        install_prior(backend.model, prior)
        if not torch.equal(initial_prior_logits, fixture_logits(backend, development["train"])):
            raise ValueError("Fresh trainable adapter changed the starting logits")
        backend.restore(direct)
        d["t"] = verdicts(backend, items, verifier)
        backend.restore(parent)
        fit = backend.train(batch, seed + 10_031, max_steps=steps)
        if fit["optimizer_steps"] != steps:
            raise ValueError("Fresh adapter optimizer budget changed")
        assert_prior(backend.model, prior)
        d["f"] = verdicts(backend, items, verifier)
        assert_prior(backend.model, prior)
        backend.model.delete_adapter("frozen_prior")
        backend.model.set_adapter("default")
        result["widths"][str(width)] = d
    write_json(args.output / "result.json", {"seed": seed, "phase": args.phase,
               "job_id": os.environ["SLURM_JOB_ID"], "elapsed_seconds": time.monotonic()-started,
               "commitment_sha256": file_digest(args.output / "commitment.json"), **result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "confirmation"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

