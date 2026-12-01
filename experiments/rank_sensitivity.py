"""Matched rank sensitivity for the five-backbone two-update study."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

from finish_confirmation import read, run_task
from forecasting_pilots import inspect_task
from third_eye.cluster import require_compute_allocation, require_gpu_allocation
from third_eye.config import Config
from third_eye.data.schema import Correction
from third_eye.data.splits import load_manifest
from third_eye.evaluation.final import load_final_manifest
from third_eye.evaluation.runner import verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.experiments import scale, smollm_confirmation as smol
from third_eye.experiments.confirmation import DECLARED, actions, checkpoints, read_scored_items
from third_eye.experiments.long_horizon import MODELS as LONG_MODELS
from third_eye.io import digest, file_digest, write_json
from third_eye.provenance import source_inventory


def short_cohort():
    identity = {model: (spec["official"], spec["revision"]) for model, spec in LONG_MODELS.items()}
    identity["smollm3-3b"] = (smol.DECLARATION["model"], smol.DECLARATION["revision"])
    seeds = dict(DECLARED["seed_grid"])
    for model, spec in scale.MODELS.items():
        seeds.update({f"{model}/{task}": grid for task, grid in spec["seeds"].items()})
    seeds.update({f"smollm3-3b/{task}": grid for task, grid in smol.DECLARATION["seeds"].items()})
    return {stream: {"model": identity[stream.split("/")[0]], "seeds": grid}
            for stream, grid in sorted(seeds.items())}


def rank_config(template, stream, seed, rank):
    parent = short_cohort()[stream]
    if (seed not in parent["seeds"] or rank not in (8, 32)
            or (template.model.name, template.model.revision) != parent["model"]
            or (template.training.rank, template.training.alpha, template.training.max_steps,
                template.protocol.candidates, template.protocol.candidate_size,
                template.protocol.correction_attempts) != (16, 32, 50, 3, 2, 8)):
        raise ValueError("Frozen two-update cohort or base configuration differs")
    return replace(template, training=replace(template.training, rank=rank, alpha=2*rank),
                   protocol=replace(template.protocol, seed=seed))


def prepare(request, path):
    root = Path(request["output"])
    if (root/"prepared.json").exists():
        raise FileExistsError("Prepared rank files are immutable")
    if set(request["streams"]) != set(short_cohort()):
        raise ValueError("The short study requires all five backbones and both tasks")
    tasks, files = [], {}
    for stream, spec in short_cohort().items():
        inputs = request["streams"][stream]
        for name, info in inputs.items():
            if file_digest(info["path"]) != info["sha256"]:
                raise ValueError(f"Original input differs for {stream}: {name}")
            files[info["path"]] = info["sha256"]
        template = Config.load(inputs["config"]["path"])
        task = stream.split("/")[1]
        manifest, selection = load_manifest(inputs["manifest"]["path"])
        final_manifest, final = load_final_manifest(inputs["final_manifest"]["path"], inputs["manifest"]["path"])
        if (len(selection["train"]) != {"code":306, "math":1024}[task]
                or any(example.task != task for example in selection["train"])
                or {k:len(v) for k,v in final.items()} != DECLARED["scoring_items"]):
            raise ValueError(f"Original task suite differs for {stream}")
        for key, meta in (("manifest", manifest), ("final_manifest", final_manifest)):
            for entry in meta["splits"].values():
                file = Path(inputs[key]["path"]).parent/entry["path"]
                files[str(file)] = entry["sha256"]
        for seed in spec["seeds"]:
            model = stream.split("/")[0]
            cfg = rank_config(template, stream, seed, request["rank"])
            config = root/"configs"/model/task/f"{seed}.json"
            write_json(config, cfg.to_dict())
            files[str(config)] = file_digest(config)
            tasks.append({"model": model, "task": task, "stream": stream, "seed": seed,
                "index": len(tasks), "config": str(config), "config_sha256": files[str(config)],
                "manifest": inputs["manifest"]["path"], "manifest_sha256": inputs["manifest"]["sha256"],
                "final_manifest": inputs["final_manifest"]["path"],
                "final_manifest_sha256": inputs["final_manifest"]["sha256"],
                "output": str(root/"parents"/model/task/str(seed))})
    if len(tasks) != 64:
        raise ValueError("Each rank must have the original 64 parents")
    write_json(root/"plan.json", {"tasks": tasks, "files": files, "rank": request["rank"],
        "source_tree_sha256": request["source_tree_sha256"], "request_sha256": file_digest(path)})
    write_json(root/"prepared.json", {"passed": True, "plan_sha256": file_digest(root/"plan.json")})


def checked(path, validate_plan):
    require_compute_allocation()
    request = read(path)
    if request["rank"] not in (8, 32) or request["source_tree_sha256"] != source_inventory()["source_tree_sha256"]:
        raise ValueError("Frozen two-update repeat source differs")
    for key in ("model_sources", "sandbox"):
        if file_digest(request[key]) != request[key+"_sha256"]:
            raise ValueError(f"Frozen input differs: {key}")
    os.environ["THIRD_EYE_MODEL_SOURCES"] = request["model_sources"]
    os.environ["THIRD_EYE_SANDBOX_CONFIG"] = request["sandbox"]
    if not validate_plan:
        return request, None
    root = Path(request["output"])
    plan = read(root/"plan.json")
    plan["plan_sha256"] = file_digest(root/"plan.json")
    if (plan["request_sha256"] != file_digest(path)
            or read(root/"prepared.json") != {"passed": True, "plan_sha256": plan["plan_sha256"]}
            or any(file_digest(p) != sha for p, sha in plan["files"].items())):
        raise ValueError("Matching immutable short cohort plan required")
    return request, plan


def preflight(request, plan, tasks):
    require_gpu_allocation()
    from third_eye.training.hf_backend import HFBackend

    task = tasks[0]
    cfg = Config.load(task["config"])
    _, selection = load_manifest(task["manifest"])
    fixtures = [Correction(example, example.answer, 1) for example in selection["train"][:2]]
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    if not all(verify_completions(verifier, [c.example for c in fixtures], [c.completion for c in fixtures])):
        raise ValueError("Training-only compatibility fixtures failed verification")
    backend = HFBackend(cfg)
    parent, snapshot = backend.state_hash(), backend.snapshot()
    fit = backend.train(fixtures, cfg.protocol.seed, max_steps=1)
    changed = backend.state_hash() != parent
    backend.restore(snapshot)
    if fit["optimizer_steps"] != 1 or not changed or backend.state_hash() != parent:
        raise ValueError("Real CUDA adapter update and rollback required")
    if len(backend.generate_many([c.example.prompt for c in fixtures], 16, [0, 0])) != 2:
        raise ValueError("Batched generation compatibility failed")
    output = Path(request["output"])/"compatibility"/task["stream"]
    output.mkdir(parents=True, exist_ok=False)
    ready = output/"completed.json"
    write_json(ready, {"passed": True, "plan_sha256": plan["plan_sha256"],
        "source_tree_sha256": request["source_tree_sha256"], "trainable": fit["trainable_parameters"]})
    if task["model"] in scale.MODELS:
        write_json(output/"authorized_scale.json", {
            "purpose": "frozen_empirical_scale_confirmation", "model": task["model"],
            "declaration_sha256": digest(scale.DECLARATION), "source_tree_sha256": request["source_tree_sha256"],
            "preflight": str(ready), "preflight_sha256": file_digest(ready),
            "tasks": [{"seed": t["seed"], "config_hash": Config.load(t["config"]).fingerprint,
                       "manifest_sha256": t["manifest_sha256"]} for t in tasks],
        })


def decision_rule(model):
    if model in scale.MODELS:
        return scale.actions
    return smol.actions if model == "smollm3-3b" else actions


def run(request, plan, task):
    root = Path(request["output"])/"compatibility"/task["stream"]
    ready = read(root/"completed.json")
    if not ready["passed"] or ready["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("Matching allocated GPU compatibility required")
    authorization = root/"authorized_scale.json" if task["model"] in scale.MODELS else None
    run_task(request, plan, task, decision_rule(task["model"]), authorization)
    scale.compact_checkpoints(task["output"])


def review(request, plan, tasks):
    states = []
    for task in tasks:
        folder = Path(task["output"])
        done, decision = read(folder/"completed.json"), read(folder/"commitment.json")
        if (not done["passed"] or done["plan_sha256"] != plan["plan_sha256"]
                or done["commitment_sha256"] != file_digest(folder/"commitment.json")
                or decision["actions"] != decision_rule(task["model"])(task["stream"], decision["development_h1_heads"])
                or not read(folder/"lossless_retention.json")["passed"]):
            raise ValueError("Complete immutable rank-sensitivity parent required")
        rows, _ = inspect_task({**task, "output": str(folder/"collection")},
                               DECLARED["continuation_seed_offsets"], request["source_tree_sha256"])
        _, final = load_final_manifest(task["final_manifest"], task["manifest"])
        artifacts = {}
        for name, _, adapter in checkpoints(rows):
            dest = folder/"scoring"/name
            for key, filename in (("scores_sha256", "scores.json"), ("items_sha256", "items.jsonl")):
                if file_digest(dest/filename) != done["scores"][name][key]:
                    raise ValueError("Frozen item outcomes changed")
            artifacts[name] = read_scored_items(dest, final, adapter, done["commitment_sha256"])
        state = {"artifacts": artifacts, "actions": decision["actions"]}
        states.append({"seed": task["seed"], "metrics": {role: smol.matrix(state, role).tolist() for role in final}})
    write_json(Path(request["output"])/"reviews"/(tasks[0]["stream"]+".json"),
        {"passed": True, "rank": request["rank"], "names": list(smol.NAMES), "states": states,
         "plan_sha256": plan["plan_sha256"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "run", "review"))
    parser.add_argument("--request", required=True)
    parser.add_argument("--stream", choices=short_cohort())
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    request, plan = checked(args.request, args.mode != "prepare")
    if args.mode == "prepare":
        prepare(request, args.request)
        return
    tasks = [task for task in plan["tasks"] if task["stream"] == args.stream]
    if not tasks:
        parser.error("--stream is required")
    if args.mode == "run":
        if args.index is None or not 0 <= args.index < len(tasks):
            parser.error("Index outside the original seed grid")
        run(request, plan, tasks[args.index])
    else:
        {"preflight": preflight, "review": review}[args.mode](request, plan, tasks)


if __name__ == "__main__":
    main()
