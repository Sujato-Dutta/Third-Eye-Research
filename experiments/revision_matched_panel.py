"""Prospective matched continuations in a development-selected second model/task."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

import numpy as np

from next_round_regimes import development_scores, eligible_pool, read
from revision_response_components import COMPONENTS, response_parts
from revision_saved_audit import ROLES, closed_intervals
from third_eye.cluster import require_compute_allocation, require_gpu_allocation
from third_eye.config import Config
from third_eye.data.splits import load_manifest
from third_eye.evaluation.final import evaluate_final, load_final_manifest
from third_eye.evaluation.runner import verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.experiments.confirmation import read_scored_items
from third_eye.experiments.regime_revision import unique_batch
from third_eye.experiments.scale import compact_checkpoints
from third_eye.io import digest, file_digest, write_json
from third_eye.updates.corrections import collect_corrections


LLAMA_SEEDS = tuple(range(2026120200, 2026120212))
CODE_SEEDS = tuple(range(2026120300, 2026120312))
CODE_DEV = tuple(range(2026120312, 2026120316))
CODE_RECIPES = (("anchor", 8, 3e-5, 25), ("lower_rate", 8, 1e-5, 10),
                ("wider_batch", 16, 1e-5, 10), ("fewer_steps", 8, 1e-5, 5))
DRAW_OFFSETS = (10_000, 110_000)
ENDPOINTS = ("g1", "native_increment", "direct_gain", "native_g2", "native_minus_direct", "interaction")


def validate_inputs(path):
    request = read(path)
    fields = ("config", "manifest", "final", "model_sources")
    task = request["task"]
    if task == "code":
        fields += ("sandbox",)
    for key in fields:
        if file_digest(request[key]) != request[key+"_sha256"]:
            raise ValueError(f"Frozen replication input changed: {key}")
    cfg = Config.load(request["config"])
    model = {"math": "meta-llama/Llama-3.2-3B-Instruct", "code": "Qwen/Qwen3-4B"}[task]
    if (cfg.model.name != model or cfg.training.rank != 16 or cfg.training.alpha != 32
            or cfg.protocol.correction_attempts != 8 or cfg.protocol.max_new_tokens != 512
            or not cfg.protocol.deterministic_execution):
        raise ValueError("Frozen rank, model and verification budget required")
    os.environ["THIRD_EYE_MODEL_SOURCES"] = request["model_sources"]
    if task == "code":
        os.environ["THIRD_EYE_SANDBOX_CONFIG"] = request["sandbox"]
    _, dev = load_manifest(request["manifest"])
    _, final = load_final_manifest(request["final"], request["manifest"])
    counts = (1319, 500, 1024) if task == "math" else (128, 128, 256)
    if (len(dev["train"]) != {"math": 1024, "code": 306}[task]
            or tuple(len(final[role]) for role in ROLES) != counts
            or any(item.task != task for item in dev["train"])):
        raise ValueError("Frozen development or final inventory differs")
    return request, cfg, dev, final


def backend_for(cfg, dev, seed):
    require_gpu_allocation()
    from third_eye.training.hf_backend import HFBackend

    cfg = replace(cfg, protocol=replace(cfg.protocol, seed=seed, depth=1, probe_steps=0))
    backend = HFBackend(cfg)
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    if not all(verify_completions(verifier, dev["train"][:2], [ex.answer for ex in dev["train"][:2]])):
        raise ValueError("Pinned model/verifier fixture failed")
    return backend, verifier, cfg


def harvest(backend, dev, verifier, cfg, seed):
    pool, stats = collect_corrections(backend, dev["train"], verifier, cfg.protocol, seed)
    pool, rejected = eligible_pool(backend, pool)
    return pool, {"stats": stats, "length_rejections": rejected, "eligible": len(pool)}


def screen(request, cfg, dev, seed):
    if request["task"] != "code" or seed not in CODE_DEV:
        raise ValueError("Expected a fixed code development seed")
    root = Path(request["output"]) / "development" / str(seed)
    backend, verifier, cfg = backend_for(cfg, dev, seed)
    parent = backend.snapshot()
    parent_hash = backend.state_hash()
    baseline = development_scores(backend, dev, verifier, root / "parent")
    pool, stats = harvest(backend, dev, verifier, cfg, seed)
    records = []
    for name, size, lr, steps in CODE_RECIPES:
        selected = unique_batch(pool, size, seed+17)
        row = {"name": name, "batch": size, "learning_rate": lr, "steps": steps, "available": selected is not None}
        if selected:
            backend.restore(parent)
            if backend.state_hash() != parent_hash:
                raise ValueError("Development arm restored a different checkpoint")
            backend.config = replace(cfg, training=replace(cfg.training, learning_rate=lr, max_steps=steps))
            fit = backend.train(selected, seed+101, max_steps=steps)
            if fit["optimizer_steps"] != steps:
                raise ValueError("Development optimizer budget changed")
            scores = development_scores(backend, dev, verifier, root / name)
            row["gain"] = [a - b for a, b in zip(scores, baseline)]
        records.append(row)
    write_json(root / "completed.json", {"passed": True, "seed": seed, "records": records,
                                       "harvest": stats, "final_items_scored": False})


def screen_review(request):
    if request["task"] != "code":
        raise ValueError("Code recipe review only")
    root = Path(request["output"])
    rows = [read(root / "development" / str(seed) / "completed.json") for seed in CODE_DEV]
    if any(r["seed"] != seed or not r["passed"] or r["final_items_scored"] for seed, r in zip(CODE_DEV, rows)):
        raise ValueError("All four held-apart development seeds required")
    results = []
    for arms in zip(*(r["records"] for r in rows), strict=True):
        result = {k: arms[0][k] for k in ("name", "batch", "learning_rate", "steps")}
        result["available_seeds"] = sum(a["available"] for a in arms)
        if result["available_seeds"] == len(rows):
            gain = np.array([a["gain"] for a in arms])
            result.update(mean_gain=float(gain.mean()), mean_retention=float(gain[:, 2].mean()))
        result["eligible"] = result.get("mean_gain", -1) >= .01 and result.get("mean_retention", -1) >= -.005
        results.append(result)
    selected = max((r for r in results if r["eligible"]), key=lambda r: r["mean_gain"], default=None)
    write_json(root / "development_review.json", {"passed": True, "seeds": CODE_DEV, "recipes": results,
                                                "eligible_regime": selected, "final_items_scored": False})


def qualification(request):
    source = Path(request["screen_review"])
    screen = read(source)
    if (not screen["passed"] or screen["final_items_scored"] or len(screen["seeds"]) != 4):
        raise ValueError("Complete development-only screen is required")
    selected = screen["eligible_regime"]
    path = Path(request["output"]) / "qualification.json"
    result = {"passed": selected is not None, "recipe": selected, "review_sha256": file_digest(source)}
    if selected is not None and (not selected["eligible"] or selected["mean_gain"] < .01 or selected["mean_retention"] < -.005):
        raise ValueError("Development recipe fails the frozen eligibility criteria")
    write_json(path, result)
    return result


def run(request, cfg, dev, final, seed):
    require_gpu_allocation()
    root = Path(request["output"])
    rule = read(root / "qualification.json")
    if not rule["passed"] or rule["review_sha256"] != file_digest(request["screen_review"]):
        raise ValueError("Eligible development recipe required before confirmation")
    seeds = LLAMA_SEEDS if request["task"] == "math" else CODE_SEEDS
    if seed not in seeds:
        raise ValueError("Confirmation uses only the fresh declared seed cohort")
    chosen = rule["recipe"]
    cfg = replace(cfg, training=replace(cfg.training, max_steps=chosen["steps"], learning_rate=chosen["learning_rate"]),
                  protocol=replace(cfg.protocol, probe_steps=0, candidate_size=chosen["batch"]))
    backend, verifier, cfg = backend_for(cfg, dev, seed)
    folder = root / "parents" / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    states, snapshots = {}, {}

    def save(name):
        backend.save_checkpoint(folder / "checkpoints" / name, {"seed": seed, "name": name})
        snapshots[name] = backend.snapshot()
        states[name] = backend.state_hash()

    def update(batch, opt_seed):
        if batch and backend.train(batch, opt_seed, max_steps=chosen["steps"])["optimizer_steps"] != chosen["steps"]:
            raise ValueError("Matched optimizer budget changed")

    save("m0")
    pool, stats = harvest(backend, dev, verifier, cfg, seed)
    first = unique_batch(pool, chosen["batch"], seed+17)
    update(first, seed+101)
    save("m1")
    write_json(folder / "first_batch.json", {"stats": stats, "batch": [c.to_dict() for c in first or ()]})
    donor_records = []
    for draw, offset in enumerate(DRAW_OFFSETS):
        backend.restore(snapshots["m1"])
        pool, stats = harvest(backend, dev, verifier, cfg, seed+offset) if first else ([], {"initial_scarcity": True})
        batch = unique_batch(pool, chosen["batch"], seed+offset+19)
        payload = [c.to_dict() for c in batch or ()]
        record = {"stats": stats, "batch": payload, "batch_sha256": digest(payload), "optimizer_seed": seed+offset+31}
        path = folder / "donors" / f"{draw}.json"
        write_json(path, record)
        donor_records.append({"sha256": file_digest(path), "available": bool(batch)})
        for arm, start in (("native", "m1"), ("direct", "m0")):
            backend.restore(snapshots[start])
            if backend.state_hash() != states[start]:
                raise ValueError("Matched arm restored a different checkpoint")
            update(batch, seed+offset+31)
            save(f"d{draw}_{arm}")
            if not batch and backend.state_hash() != states[start]:
                raise ValueError("Scarce continuation changed the checkpoint")
    commitment = folder / "commitment.json"
    write_json(commitment, {"seed": seed, "states": states, "recipe": chosen, "donors": donor_records,
                            "first_available": bool(first), "qualification_sha256": file_digest(root / "qualification.json")})
    seal = file_digest(commitment)
    scores = {}
    for name, state in snapshots.items():
        backend.restore(state)
        score = folder / "scoring" / name
        evaluate_final(backend, final, verifier, score, cfg.protocol.max_new_tokens, 0,
                       {"seed": seed, "commitment_sha256": seal})
        if backend.state_hash() != states[name]:
            raise ValueError("Sealed adapter changed during scoring")
        scores[name] = {f: file_digest(score / f) for f in ("scores.json", "items.jsonl")}
    write_json(folder / "completed.json", {"passed": True, "seed": seed, "commitment_sha256": seal, "scores": scores})
    compact_checkpoints(folder)


def review(request, final):
    root = Path(request["output"])
    seeds = LLAMA_SEEDS if request["task"] == "math" else CODE_SEEDS
    rows, draws = {role: [] for role in ROLES}, []
    # The item decomposition uses three draws in the original study. Reuse its
    # accounting with the exact two-draw outcomes here, weighted equally.
    for seed in seeds:
        folder = root / "parents" / str(seed)
        lock = folder / "commitment.json"
        done, binding = read(folder / "completed.json"), read(lock)
        if not done["passed"] or done["seed"] != seed or done["commitment_sha256"] != file_digest(lock):
            raise ValueError("Complete paired seed required")
        if not (folder / "lossless_retention.json").is_file():
            raise ValueError("Checkpoint archive is incomplete")
        for draw, record in enumerate(binding["donors"]):
            if file_digest(folder / "donors" / f"{draw}.json") != record["sha256"]:
                raise ValueError("Donor batch commitment changed")
        score = {}
        for name, state in binding["states"].items():
            path = folder / "scoring" / name
            if any(file_digest(path / f) != h for f, h in done["scores"][name].items()):
                raise ValueError("Sealed final scores changed")
            score[name] = read_scored_items(path, final, state, done["commitment_sha256"])
        draws.append({"seed": seed, "first_available": binding["first_available"], "draws": binding["donors"]})
        for role in ROLES:
            p, q = (np.asarray(score[m][role], dtype=bool) for m in ("m0", "m1"))
            s = np.mean([score[f"d{d}_native"][role] for d in range(len(DRAW_OFFSETS))], axis=0)
            t = np.mean([score[f"d{d}_direct"][role] for d in range(len(DRAW_OFFSETS))], axis=0)
            gap, parts = response_parts(p, q, s, t)
            rows[role].append(np.stack((q.astype(float)-p, s-q, t-p, s-p, s-t, gap, *parts, p, q)))
    names = ENDPOINTS + COMPONENTS[1:]
    role_values = {role: np.stack(value) for role, value in rows.items()}
    endpoints = dict(zip(names, closed_intervals(role_values)))
    write_json(root / "review.json", {"passed": True, "parents": len(seeds), "draws_per_parent": len(DRAW_OFFSETS),
        "endpoints": endpoints, "co_primary_family": ["g1", "interaction"], "coverage": "ordinary joint 95% per endpoint",
        "by_role": {r: dict(zip(names, closed_intervals({r: x}))) for r, x in role_values.items()}, "availability": draws})


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "screen", "screen-review", "qualify", "run", "review"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    request, cfg, dev, final = validate_inputs(args.request)
    if args.mode == "validate":
        write_json(Path(request["output"]) / "validated.json", {"passed": True, "request_sha256": file_digest(args.request),
                   "source_sha256": file_digest(__file__)})
        return
    ready = read(Path(request["output"]) / "validated.json")
    if (not ready["passed"] or ready["request_sha256"] != file_digest(args.request)
            or ready["source_sha256"] != file_digest(__file__)):
        raise ValueError("Matching allocated validation required")
    if args.mode == "screen":
        screen(request, cfg, dev, args.seed)
    elif args.mode == "screen-review":
        screen_review(request)
    elif args.mode == "qualify":
        if not qualification(request)["passed"]:
            raise SystemExit("Completed development screen found no eligible first-step recipe")
    elif args.mode == "run":
        run(request, cfg, dev, final, args.seed)
    else:
        review(request, final)


if __name__ == "__main__":
    main()
