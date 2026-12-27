"""Extend the archived transplantation and fresh-adapter screen."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from pilot import assert_prior, initialize_arms, load_states, prepare, score, validate, validation_record
from third_eye.cluster import require_gpu_allocation
from third_eye.evaluation.runner import generate_greedy, verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.io import digest, file_digest, write_json
from third_eye.training.hf_backend import HFBackend


def archive_replay(backend, states, final, cached, verifier, parent):
    """Replay the first original generation batch in each evaluation role."""
    report = {}
    for index, name in enumerate(("m0", "m1", "d0_native", "d0_direct")):
        backend.restore(states[name])
        path = parent / "scoring" / name / "items.jsonl"
        texts = {}
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    texts[row["role"], row["id"]] = row["completion"]
        by_role = {}
        for role, examples in final.items():
            items = examples[:backend.config.protocol.generation_batch_size]
            ids = [item.id for item in items]
            predictions = generate_greedy(backend, items, 512, [0] * len(items))
            matches = np.equal(verify_completions(verifier, items, predictions),
                               cached[role][index, :len(items)])
            if not matches.all():
                mismatched = [item_id for item_id, ok in zip(ids, matches, strict=True) if not ok]
                raise ValueError(f"Archived verifier verdict drift in {name}/{role}: {mismatched}")
            archived = [texts.get((role, item_id)) for item_id in ids]
            by_role[role] = {
                "item_ids_sha256": digest(ids),
                "verdict_matches": len(items),
                "archived_texts": sum(text is not None for text in archived),
                "exact_text_matches": sum(a == b for a, b in zip(archived, predictions, strict=True)),
            }
        report[name] = by_role
        print(f"Reproduced archived verdicts for {name}: {by_role}", flush=True)
    return report


def run(args, seeds, endpoints, binding):
    require_gpu_allocation()
    if json.loads(args.validated.read_text(encoding="utf-8")) != validation_record(args.seed, binding):
        raise ValueError("Matching E1 CPU preflight receipt required")
    start = time.monotonic()
    parent, splits, batches, final, cached, seal, direct, donor, cfg = prepare(args, seeds)
    backend = HFBackend(cfg)
    states = dict(load_states(backend, parent, seal, endpoints))
    backend.config = cfg
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    replay = archive_replay(backend, states, final, cached, verifier, parent)
    initialize_arms(backend, states, splits)
    fresh = backend.snapshot()
    if fresh.keys() != states["m0"].keys() or any(
        fresh[key].dtype != original.dtype or not torch.equal(fresh[key], original)
        for key, original in states["m0"].items()
    ) or backend.state_hash() != direct["start_hash"]:
        raise ValueError("Fresh and direct adapter initial tensors must be identical")
    if not all(verify_completions(verifier, [c.example for c in batches[0]],
                                  [c.completion for c in batches[0]])):
        raise ValueError("Archived donor failed reverification")
    write_json(args.output / "replay" / f"{args.seed}.json", {
        "seed": args.seed, "verified": True, "initial_adapter_hash": direct["start_hash"],
        "binding": binding, "archived_replay": replay,
    })
    for mode in ("t", "f"):
        output = args.output / mode / str(args.seed) / "result.json"
        if output.exists():
            raise FileExistsError(output)
        if mode == "t":
            backend.restore(states["d0_direct"])
            train = None
        else:
            backend.restore(fresh)
            train = backend.train(batches[0], direct["optimizer_seed"], max_steps=direct["steps"])
            if train["optimizer_steps"] != direct["steps"]:
                raise ValueError("Fresh adapter optimizer budget changed")
        snapshot_hash = backend.state_hash()
        rows = score(backend, final, verifier, cached, mode)
        assert_prior(backend.model, states["m1"])
        if backend.state_hash() != snapshot_hash:
            raise ValueError("Scoring changed the active adapter")
        write_json(output, {
            "scope": "retrospective archived pilot", "seed": args.seed, "mode": mode, "draw": 0,
            "job_id": os.environ["SLURM_JOB_ID"], "elapsed_seconds": time.monotonic() - start,
            "prior_adapter_hash": seal["states"]["m1"]["adapter_hash"], "active_adapter_hash": snapshot_hash,
            "archived_commitment_sha256": file_digest(parent / "commitment.json"),
            "donor_batch_sha256": donor["batch_sha256"], "training": train, "roles": rows,
            "replay_sha256": file_digest(args.output / "replay" / f"{args.seed}.json"),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "run"))
    parser.add_argument("--seed", type=int, required=True)
    for arg in ("base", "cohort", "request", "confirmation", "registry", "audit-receipt", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--archives", nargs=2, type=Path, required=True)
    parser.add_argument("--validated", type=Path)
    args = parser.parse_args()
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    seeds = tuple(cohort["extension_seeds"])
    if len(set(seeds)) != 4 or cohort["draw"] != 0:
        raise ValueError("E1 must add four distinct seeds on draw zero")
    args.parents = args.base / "positive/parents"
    endpoints = None
    if args.seed == cohort["migrated_seed"]:
        args.parents = args.base / "revision_20261122/migration"
        endpoints = args.base / "revision_20261122/token_loss_20261130/endpoints" / str(args.seed)
    binding = {"cohort_sha256": file_digest(args.cohort), "extension_sha256": file_digest(__file__)}
    if args.mode == "validate":
        validate(args, seeds, endpoints, binding)
    elif args.validated is None:
        parser.error("--validated is required for run")
    else:
        run(args, seeds, endpoints, binding)


if __name__ == "__main__":
    main()
