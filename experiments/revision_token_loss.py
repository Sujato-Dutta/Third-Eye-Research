"""Evaluate exact correction-token losses on frozen continuation endpoints."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import tempfile

import numpy as np

from long_horizon_trajectories import copy_checkpoint, saved_config
from revision_paired_probe import checked_inputs
from revision_replay import spec
from revision_response_audit import interval, outcomes
from revision_saved_audit import DRAW_COUNT, ROLES, paired_data, read
from third_eye.cluster import require_compute_allocation, require_gpu_allocation
from third_eye.experiments.positive_regime import DECLARATION
from third_eye.io import digest, file_digest, write_json


def state_sources(args, parent, seal, seed):
    paths = {}
    for name in ("m0", "m1", *(f"d{d}_{arm}" for d in range(DRAW_COUNT) for arm in ("native", "direct"))):
        source = parent / "checkpoints" / name
        if not source.is_dir():
            source = args.endpoints / str(seed) / "checkpoints" / name
        state_path = source / "state.json"
        if file_digest(state_path) != seal["states"][name]["state_sha256"]:
            raise ValueError(f"Checkpoint metadata changed: {seed}/{name}")
        state = read(state_path)
        if state["adapter_hash"] != seal["states"][name]["adapter_hash"]:
            raise ValueError(f"Wrong adapter: {seed}/{name}")
        for file in state["weights"]:
            path = source / file
            if not path.is_file() and not path.with_suffix(path.suffix + ".gz").is_file():
                raise FileNotFoundError(f"Missing adapter bytes: {seed}/{name}/{file}")
        paths[name] = source
    return paths


def input_binding(args, seed):
    archive = spec(args, seed)
    _, batches = checked_inputs(archive)
    seal = read(archive.parent / "commitment.json")
    return batches, seal, state_sources(args, archive.parent, seal, seed)


def score(args):
    require_gpu_allocation()
    from third_eye.training.hf_backend import HFBackend

    batches, seal, states = input_binding(args, args.seed)
    cfg = saved_config(read(states["m0"] / "state.json")["config"])
    backend = HFBackend(cfg)
    examples = [[replace(row.example, answer=row.completion) for row in batch] for batch in batches]

    def tokens(items):
        rows = [backend._encode(example.prompt, example.answer) for example in items]
        count = sum(sum(token != -100 for token in row["labels"][1:]) for row in rows)
        if count <= 0:
            raise ValueError("Continuation batch lacks scored solution tokens")
        return digest(rows), count

    encoded = [tokens(items) for items in examples]
    losses = {}
    for name, state in states.items():
        with tempfile.TemporaryDirectory(prefix="third_eye_token_loss_") as temp:
            checkpoint = Path(temp) / "adapter"
            saved = copy_checkpoint(state, checkpoint)
            backend.config = saved_config(saved["config"])
            backend.load_checkpoint(checkpoint)
        expected = seal["states"][name]["adapter_hash"]
        if backend.state_hash() != expected:
            raise ValueError(f"Checkpoint failed reload: {name}")
        indices = range(DRAW_COUNT) if name in ("m0", "m1") else [int(name[1])]
        losses[name] = {}
        for draw in indices:
            if tokens(examples[draw]) != encoded[draw]:
                raise ValueError("Paired checkpoint changed the solution-token mask")
            value = backend.measure_loss(examples[draw])
            if not np.isfinite(value) or backend.state_hash() != expected:
                raise ValueError("Loss is nonfinite or evaluation changed the adapter")
            losses[name][str(draw)] = float(value)
    write_json(args.output, {"passed": True, "seed": args.seed, "job_id": os.environ["SLURM_JOB_ID"],
                            "confirmation_sha256": file_digest(args.confirmation), "worker_sha256": file_digest(__file__),
                            "token_batches": [dict(token_sha256=h, solution_tokens=n) for h, n in encoded],
                            "loss_nats_per_solution_token": losses})


def within_seed_correlation(first, second, weights):
    """Correlate paired response differences after removing each seed's mean."""
    x = first - first.mean(axis=1, keepdims=True)
    y = second - second.mean(axis=1, keepdims=True)
    xy, xx, yy = (term.mean(axis=1) for term in (x*y, x*x, y*y))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ xy) / np.sqrt((weights @ xx) * (weights @ yy))


def review(args):
    expected = file_digest(args.confirmation)
    worker_hash = file_digest(__file__)
    rows = [read(args.receipts / f"{seed}.json") for seed in DECLARATION["seeds"]]
    if any(not row["passed"] or row["seed"] != seed or row["confirmation_sha256"] != expected
           or row["worker_sha256"] != worker_hash or len(row["token_batches"]) != DRAW_COUNT
           for seed, row in zip(DECLARATION["seeds"], rows)):
        raise ValueError("Complete same-code receipts for all 20 seeds required")
    matrices, _ = outcomes(args.inputs, read(args.prior))
    losses = np.asarray([[[row["loss_nats_per_solution_token"][state][str(d)]
                          for d, state in enumerate(keys)] for keys in (
        ["m1"]*DRAW_COUNT, [f"d{d}_native" for d in range(DRAW_COUNT)],
        ["m0"]*DRAW_COUNT, [f"d{d}_direct" for d in range(DRAW_COUNT)])] for row in rows])
    n = len(losses)
    rng = np.random.default_rng(20261130)
    weights = rng.multinomial(n, np.full(n, 1/n), size=5000) / n
    definitions = ("native_before", "native_after", "direct_before", "direct_after",
                   "native_reduction", "direct_reduction", "native_minus_direct_reduction")
    native = losses[:, 0] - losses[:, 1]
    direct = losses[:, 2] - losses[:, 3]
    differences = native - direct
    averaged = np.concatenate((losses, np.stack((native, direct, differences), axis=1)), axis=1).mean(axis=2)
    summaries = dict(zip(definitions, ({"mean_nats_per_token": float(column.mean()),
        "ci95_nats_per_token": np.quantile(weights @ column, [.025, .975]).tolist()} for column in averaged.T)))
    gains = {}
    for role in ROLES:
        m0, m1, arms = paired_data(matrices[role])
        gains[role] = ((arms[:, :, 0].astype(float) - m1[:, None])
                       - (arms[:, :, 1].astype(float) - m0[:, None])).mean(axis=2)
    gains["equal_role_utility"] = np.mean(list(gains.values()), axis=0)
    correlations = {}
    for role, gain in gains.items():
        point = within_seed_correlation(differences, gain, np.full(n, 1/n))
        summary = interval(point, within_seed_correlation(differences, gain, weights))
        correlations[role] = {"pearson_r": None if summary["mean_pp"] is None else summary["mean_pp"] / 100,
            "ci95": None if summary["ci95_pp"] is None else [x / 100 for x in summary["ci95_pp"]],
            "valid_bootstrap_draws": summary["valid_bootstrap_draws"]}
    write_json(args.output, {"passed": True, "parents": n, "draws_per_parent": DRAW_COUNT,
                            "loss": summaries, "within_seed_correlations_with_gain_gap": correlations,
                            "inference": "ordinary 95% seed-cluster bootstrap, conditional on the archived batches and items",
                            "receipt_sha256": {str(row["seed"]): file_digest(args.receipts / f"{row['seed']}.json") for row in rows}})


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "score", "review"))
    for name in ("work", "request", "registry", "confirmation", "endpoints", "output", "receipts", "prior"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--inputs", type=Path, nargs=2)
    parser.add_argument("--seed", type=int, choices=DECLARATION["seeds"])
    parser.add_argument("--seeds", type=int, nargs="+", default=DECLARATION["seeds"], choices=DECLARATION["seeds"])
    args = parser.parse_args()
    if args.output is None or args.output.exists():
        parser.error("--output must name a new receipt")
    if args.mode == "inventory":
        available, missing = [], {}
        for seed in args.seeds:
            try:
                input_binding(args, seed)
            except FileNotFoundError as error:
                missing[str(seed)] = str(error)
            else:
                available.append(seed)
        write_json(args.output, {"available": available, "missing": missing})
    elif args.mode == "score":
        score(args)
    else:
        review(args)


if __name__ == "__main__":
    main()
