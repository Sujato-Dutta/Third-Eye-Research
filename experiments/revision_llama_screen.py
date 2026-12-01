"""Development-only recipe screen for a second-backbone matched replication."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from next_round_regimes import development_scores, eligible_pool, read
from third_eye.cluster import require_compute_allocation, require_gpu_allocation
from third_eye.config import Config
from third_eye.data.splits import load_manifest
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.experiments.regime_revision import unique_batch
from third_eye.io import digest, file_digest, write_json
from third_eye.updates.corrections import collect_corrections


SEEDS = tuple(range(2026120100, 2026120104))
RECIPES = (
    ("anchor", 8, 1e-5, 10),
    ("lower_rate", 8, 3e-6, 10),
    ("fewer_steps", 8, 1e-5, 5),
    ("wider_batch", 16, 1e-5, 10),
)


def inputs(path):
    request = read(path)
    for field in ("config", "manifest", "model_sources"):
        if file_digest(request[field]) != request[field+"_sha256"]:
            raise ValueError(f"Frozen screen input changed: {field}")
    cfg = Config.load(request["config"])
    if (cfg.model.name != "meta-llama/Llama-3.2-3B-Instruct"
            or cfg.model.revision != "0cb88a4f764b7a12671c53f0838cd831a0843b95"
            or (cfg.training.rank, cfg.training.alpha, cfg.protocol.correction_attempts) != (16, 32, 8)
            or cfg.model.chat_kwargs.get("date_string") != "11 Oct 2026"):
        raise ValueError("Expected the verified rank-16 replication backbone")
    os.environ["THIRD_EYE_MODEL_SOURCES"] = request["model_sources"]
    _, splits = load_manifest(request["manifest"])
    if {name: len(exs) for name, exs in splits.items()} != {
            "train": 1024, "target_dev": 256, "ood_dev": 256, "retention_dev": 512}:
        raise ValueError("Expected frozen training and development inventories")
    return request, cfg, splits


def run(request, cfg, splits, seed):
    require_gpu_allocation()
    from third_eye.training.hf_backend import HFBackend

    stamp = perf_counter()
    folder = Path(request["output"]) / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    cfg = replace(cfg, protocol=replace(cfg.protocol, seed=seed, depth=1, candidate_size=8, probe_steps=0))
    backend = HFBackend(cfg)
    parent, original = backend.snapshot(), backend.state_hash()
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    baseline = development_scores(backend, splits, verifier, folder / "parent")
    pool, stats = collect_corrections(backend, splits["train"], verifier, cfg.protocol, seed)
    pool, rejected = eligible_pool(backend, pool)
    write_json(folder / "harvest.json", {"stats": stats, "length_rejections": rejected,
                                       "verified": [c.to_dict() for c in pool]})
    records = []
    for name, size, lr, steps in RECIPES:
        batch = unique_batch(pool, size, seed+17)
        row = {"recipe": name, "batch": size, "learning_rate": lr, "steps": steps,
               "available": batch is not None}
        if batch is not None:
            backend.restore(parent)
            if backend.state_hash() != original:
                raise ValueError("Screen arm failed to restore parent")
            backend.config = replace(cfg, training=replace(cfg.training, learning_rate=lr, max_steps=steps))
            fit = backend.train(batch, seed+101, max_steps=steps)
            if fit["optimizer_steps"] != steps:
                raise ValueError("Screen arm optimizer budget differs")
            scores = development_scores(backend, splits, verifier, folder / name)
            row.update(development_head_gains=[a-b for a,b in zip(scores, baseline)],
                       batch_sha256=digest([c.to_dict() for c in batch]), training=fit)
        records.append(row)
        write_json(folder / "progress.json", {"seed": seed, "records": records})
    write_json(folder / "completed.json", {"passed": True, "seed": seed, "records": records,
              "source_sha256": file_digest(__file__), "final_items_scored": False,
              "elapsed_seconds": perf_counter()-stamp})


def review(request):
    folder = Path(request["output"])
    rows = []
    worker_sha = file_digest(__file__)
    for seed in SEEDS:
        row = read(folder / str(seed) / "completed.json")
        if (not row["passed"] or row["seed"] != seed or row["source_sha256"] != worker_sha
                or row["final_items_scored"] or [r["recipe"] for r in row["records"]] != [r[0] for r in RECIPES]):
            raise ValueError("Screen requires all four development seeds under one source")
        rows.append(row["records"])
    summaries = []
    for index, (name, size, lr, steps) in enumerate(RECIPES):
        arms = [seed[index] for seed in rows]
        entry = {"name": name, "steps": steps, "batch": size, "learning_rate": lr,
                 "available": sum(row["available"] for row in arms)}
        if entry["available"] == len(SEEDS):
            gains = [row["development_head_gains"] for row in arms]
            entry.update(mean_gain=mean(mean(r) for r in gains), mean_retention=mean(r[-1] for r in gains))
        entry["eligible"] = entry.get("mean_gain", -1) >= .01 and entry.get("mean_retention", -1) >= -.005
        summaries.append(entry)
    selected = max((row for row in summaries if row["eligible"]), key=lambda row: row["mean_gain"], default=None)
    write_json(folder / "review.json", {"passed": True, "seeds": list(SEEDS), "recipes": summaries,
                                       "eligible_regime": selected, "final_items_scored": False})


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "run", "review"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    request, cfg, splits = inputs(args.request)
    if args.mode == "validate":
        write_json(Path(request["output"]) / "validated.json", {"passed": True,
            "request_sha256": file_digest(args.request), "source_sha256": file_digest(__file__),
            "seeds": list(SEEDS), "recipes": RECIPES})
        return
    validation = read(Path(request["output"]) / "validated.json")
    if not validation["passed"] or validation["request_sha256"] != file_digest(args.request) or validation["source_sha256"] != file_digest(__file__):
        raise ValueError("Allocated validation receipt for this screen required")
    if args.mode == "run":
        if args.seed is None:
            parser.error("--seed is required")
        run(request, cfg, splits, args.seed)
    else:
        review(request)


if __name__ == "__main__":
    main()
