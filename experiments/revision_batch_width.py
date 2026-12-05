"""Development-only Llama math screen with matched solution-token exposure."""

import argparse
from bisect import bisect_left
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from next_round_regimes import development_scores, read
from revision_llama_screen import SEEDS, inputs
from revision_matched_panel import backend_for
from third_eye.cluster import require_compute_allocation
from third_eye.data.schema import Correction, Example
from third_eye.evaluation.runner import verify_completions
from third_eye.experiments.regime_revision import unique_batch
from third_eye.io import digest, file_digest, write_json


WIDTHS = (8, 32)
STEPS = 8
LEARNING_RATE = 1e-5
TOKEN_TOLERANCE = 0.005
DEV_ROLES = ("target_dev", "ood_dev", "retention_dev")
DECLARATION = {
    "batch_sizes": list(WIDTHS),
    "optimizer_steps": STEPS,
    "learning_rate": LEARNING_RATE,
    "max_relative_solution_token_difference": TOKEN_TOLERANCE,
    "dev_seeds": list(SEEDS),
    "eligibility": {"mean_gain": 0.01, "mean_retention": -0.005},
}


def matched_subset(lengths):
    """Choose one of four from each length stratum to match the total exposure."""
    if len(lengths) != WIDTHS[1] or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("32 positive supervised token lengths required")
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    strata = [order[i:i+4] for i in range(0, len(order), 4)]
    left = [(sum(lengths[i] for i in items), items) for items in product(*strata[:4])]
    right = sorted((sum(lengths[i] for i in items), items) for items in product(*strata[4:]))
    sums = [amount for amount, _ in right]
    total = sum(lengths)
    best = []
    for subtotal, selected in left:
        match = bisect_left(sums, total / 4 - subtotal)
        for index in (match - 1, match):
            if 0 <= index < len(right):
                amount, tail = right[index]
                best.append((abs(4 * (subtotal + amount) - total), selected + tail))
    error, subset = min(best)
    if error / total > TOKEN_TOLERANCE:
        raise ValueError(f"The frozen pool cannot match solution-token exposure: {error / total:.3%}")
    return tuple(sorted(subset))


def inputs_bound(path):
    req = read(path)
    old_path = Path(req["screen_request"])
    if file_digest(old_path) != req["screen_request_sha256"]:
        raise ValueError("Original development screen request changed")
    old, cfg, splits = inputs(old_path)
    if (cfg.training.micro_batch_size, cfg.training.gradient_accumulation_steps) != (1, 8):
        raise ValueError("Expected exactly 64 unpadded training example presentations per arm")
    return req, Path(old["output"]), cfg, splits


def load_pool(path, train):
    valid = {item.id: item for item in train}
    pool = []
    for value in read(path)["verified"]:
        example = Example(**value["example"])
        if valid.get(example.id) != example:
            raise ValueError("Saved correction does not match the frozen training example")
        pool.append(Correction(example, value["completion"], value["attempt"]))
    if len(pool) < WIDTHS[1] or len({row.example.id for row in pool}) != len(pool):
        raise ValueError("Full unique correction pool required")
    return pool


def read_scores(folder, splits, adapter_hash):
    metadata = read(folder / "scores.json")
    lines = (folder / "items.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    expected = [(role, item.id) for role in DEV_ROLES for item in splits[role]]
    if metadata["adapter_hash"] != adapter_hash or [(r["role"], r["id"]) for r in rows] != expected:
        raise ValueError("Development scores are bound to a different checkpoint or item set")
    if any(type(row["passed"]) is not bool for row in rows):
        raise ValueError("Development item outcomes must be Boolean")
    scores = [mean(r["passed"] for r in rows if r["role"] == role) for role in DEV_ROLES]
    if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(scores, metadata["scores"], strict=True)):
        raise ValueError("Development aggregate and item outcomes differ")
    return scores


def validate(req, old, splits, path):
    sources = {}
    for seed in SEEDS:
        folder = old / str(seed)
        source = read(folder / "completed.json")
        if not source["passed"] or source["seed"] != seed or source["final_items_scored"]:
            raise ValueError("Original development screen receipt is incomplete")
        load_pool(folder / "harvest.json", splits["train"])
        parent = read(folder / "parent" / "scores.json")
        read_scores(folder / "parent", splits, parent["adapter_hash"])
        sources[str(seed)] = {name: file_digest(folder / name) for name in (
            "completed.json", "harvest.json", "parent/items.jsonl", "parent/scores.json")}
    write_json(Path(req["output"]) / "validated.json", {
        "passed": True, "request_sha256": file_digest(path), "source_sha256": file_digest(__file__),
        "declaration": DECLARATION, "archives": sources,
    })


def run(req, old, cfg, splits, seed, source_hashes):
    previous = old / str(seed)
    if any(file_digest(previous / name) != sha for name, sha in source_hashes.items()):
        raise ValueError("Saved development inputs changed after validation")
    backend, verifier, cfg = backend_for(cfg, splits, seed)
    start, checkpoint = backend.state_hash(), backend.snapshot()
    baseline = read_scores(previous / "parent", splits, start)
    wide = unique_batch(load_pool(previous / "harvest.json", splits["train"]), WIDTHS[1], seed+17)
    if wide is None:
        raise ValueError("Saved verified batch is incomplete")
    if not all(verify_completions(verifier, [c.example for c in wide], [c.completion for c in wide])):
        raise ValueError("A stored correction failed fresh verification")
    lengths = [
        sum(token != -100 for token in backend._encode(c.example.prompt, c.completion)["labels"][1:])
        for c in wide
    ]
    narrow = matched_subset(lengths)
    arms = ((WIDTHS[0], narrow), (WIDTHS[1], tuple(range(WIDTHS[1]))))
    root = Path(req["output"]) / str(seed)
    root.mkdir(parents=True, exist_ok=False)
    results = {}
    for width, indices in arms:
        backend.restore(checkpoint)
        if backend.state_hash() != start:
            raise ValueError("The paired arms require an identical starting checkpoint")
        backend.config = replace(cfg, training=replace(cfg.training, max_steps=STEPS, learning_rate=LEARNING_RATE))
        chosen = [wide[i] for i in indices]
        fit = backend.train(chosen, seed+101, max_steps=STEPS)
        if fit["optimizer_steps"] != STEPS or fit["examples"] != width:
            raise ValueError("Paired training exposure changed")
        scores = development_scores(backend, splits, verifier, root / str(width))
        results[str(width)] = {
            "gain": [a-b for a, b in zip(scores, baseline, strict=True)],
            "solution_tokens": (64 // width) * sum(lengths[i] for i in indices),
            "batch_sha256": digest([c.to_dict() for c in chosen]), "ids": [c.example.id for c in chosen],
            "fit": fit, "adapter_hash": backend.state_hash(),
            "score_sha256": file_digest(root / str(width) / "scores.json"),
            "items_sha256": file_digest(root / str(width) / "items.jsonl"),
        }
    write_json(root / "completed.json", {
        "passed": True, "seed": seed, "final_items_scored": False, "parent_adapter_hash": start,
        "baseline": baseline, "results": results,
    })


def review(req, splits):
    folder = Path(req["output"])
    records = []
    for seed in SEEDS:
        parent = folder / str(seed)
        row = read(parent / "completed.json")
        if not row["passed"] or row["seed"] != seed or row["final_items_scored"]:
            raise ValueError("Every frozen development seed must complete both arms")
        a, b = (row["results"][str(width)] for width in WIDTHS)
        if (abs(a["solution_tokens"] - b["solution_tokens"]) / b["solution_tokens"] > TOKEN_TOLERANCE
                or not set(a["ids"]) <= set(b["ids"])):
            raise ValueError("The arms differ in supervised exposure or nesting")
        for width, arm in zip(WIDTHS, (a, b), strict=True):
            scores = parent / str(width)
            if (len(set(arm["ids"])) != width
                    or file_digest(scores / "scores.json") != arm["score_sha256"]
                    or file_digest(scores / "items.jsonl") != arm["items_sha256"]):
                raise ValueError("A development score changed after completion")
            found = read_scores(scores, splits, arm["adapter_hash"])
            if any(not math.isclose(a-b, gain, abs_tol=1e-12)
                   for a, b, gain in zip(found, row["baseline"], arm["gain"], strict=True)):
                raise ValueError("Recorded development gains differ")
        records.append(row)
    recipes = []
    for width in WIDTHS:
        gains = [row["results"][str(width)]["gain"] for row in records]
        heads = dict(zip(DEV_ROLES, map(mean, zip(*gains, strict=True)), strict=True))
        total = mean(heads.values())
        retention = heads["retention_dev"]
        recipes.append({"name": f"width_{width}", "batch": width, "steps": STEPS,
                        "learning_rate": LEARNING_RATE, "mean_gain": total, "heads": heads,
                        "mean_retention": retention, "eligible": total >= .01 and retention >= -.005})
    wide = recipes[-1]
    write_json(folder / "review.json", {
        "passed": True, "final_items_scored": False, "seeds": list(SEEDS), "declaration": DECLARATION,
        "recipes": recipes, "eligible_regime": wide if wide["eligible"] else None,
        "wide_minus_narrow_gain": wide["mean_gain"]-recipes[0]["mean_gain"],
        "exposure": {str(row["seed"]): {key: arm["solution_tokens"] for key, arm in row["results"].items()}
                     for row in records},
    })


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "run", "review"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    req, old, cfg, splits = inputs_bound(args.request)
    if args.mode == "validate":
        validate(req, old, splits, args.request)
        return
    ready = read(Path(req["output"]) / "validated.json")
    if (not ready["passed"] or ready["source_sha256"] != file_digest(__file__)
            or ready["request_sha256"] != file_digest(args.request) or ready["declaration"] != DECLARATION):
        raise ValueError("Matching allocated validation required")
    if args.mode == "run":
        if args.seed is None:
            parser.error("--seed is required for run")
        run(req, old, cfg, splits, args.seed, ready["archives"][str(args.seed)])
    else:
        review(req, splits)


if __name__ == "__main__":
    main()
