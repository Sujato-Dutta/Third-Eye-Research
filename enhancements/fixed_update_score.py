"""Score archived frozen-update compositions on the complete final suite."""

import argparse
import json
from pathlib import Path
import time

from e1 import archive_replay
from fixed_update import COHORT, EXTENSION, PILOT, ROLES
from pilot import assert_prior, initialize_arms, load_states, prepare
from revision_saved_audit import read
from third_eye.cluster import require_gpu_allocation
from third_eye.evaluation.final import evaluate_final
from third_eye.evaluation.runner import generate_greedy, verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.io import digest, file_digest, publish_jsonl_batch, write_json
from third_eye.provenance import execution_environment, source_inventory, versions
from third_eye.training.hf_backend import HFBackend


def evaluate_incrementally(backend, final, verifier, output, metadata):
    """Commit each original inference batch atomically and reuse it on retry."""
    protocol = backend.config.protocol
    before = backend.state_hash()
    software = versions()
    execution = execution_environment()
    binding = digest({
        "metadata": metadata,
        "active_adapter_hash": before,
        "config": backend.config.fingerprint,
        "input_rendering": backend.input_rendering,
        "software": software,
        "gpu": execution["gpu"],
        "runtime": execution["deterministic_runtime"],
        "symbolic_workers": execution["THIRD_EYE_SYMBOLIC_WORKERS"],
        "ids": {role: [ex.id for ex in items] for role, items in final.items()},
    })
    all_rows, scores = [], {}
    for role, examples in final.items():
        rows = []
        for start in range(0, len(examples), protocol.generation_batch_size):
            items = examples[start:start + protocol.generation_batch_size]
            path = output / "batches" / role / f"{start:04}.json"
            if path.is_file():
                saved = read(path)
                batch = saved["rows"]
                if (saved["binding"] != binding or saved["rows_sha256"] != digest(batch)
                        or [row["id"] for row in batch] != [ex.id for ex in items]
                        or any(row["role"] != role or type(row["passed"]) is not bool for row in batch)):
                    raise ValueError(f"Saved batch does not match the frozen evaluation: {path}")
            else:
                answers = generate_greedy(backend, items, protocol.max_new_tokens, [0] * len(items))
                passed = verify_completions(verifier, items, answers)
                batch = [{"id": ex.id, "role": role, "passed": bool(verdict),
                          "completion": answer, "benchmark": ex.metadata.get("benchmark")}
                         for ex, answer, verdict in zip(items, answers, passed, strict=True)]
                write_json(path, {"binding": binding, "rows": batch, "rows_sha256": digest(batch)})
            rows.extend(batch)
        all_rows.extend(rows)
        scores[role] = sum(row["passed"] for row in rows) / len(rows)
        print(f"Completed {role}: {len(rows)} item verdicts", flush=True)
    if backend.state_hash() != before:
        raise RuntimeError("Final evaluation mutated model parameters")
    output_rows = output / "items.jsonl"
    if output_rows.exists():
        with output_rows.open(encoding="utf-8") as stream:
            if [json.loads(line) for line in stream] != all_rows:
                raise ValueError("Assembled verdicts differ from the saved batch files")
    else:
        publish_jsonl_batch(output_rows, all_rows)
    write_json(output / "scores.json", {
        "schema_version": 1, "scores": scores,
        "counts": {k: len(v) for k, v in final.items()}, "adapter_hash": before,
        "evaluation": "greedy pass@1 with conditional multiple-choice scoring"
        if protocol.multiple_choice_scoring == "conditional_likelihood" else "greedy pass@1",
        "software_versions": software, "execution": execution,
        "evaluation_seed": 0, "batch_binding_sha256": binding,
        **source_inventory(), **metadata,
    })


def run(args):
    require_gpu_allocation()
    if args.seed not in (PILOT if args.mode == "pilot" else EXTENSION):
        raise ValueError("The seed is outside the declared stage")
    if args.mode == "extension":
        screen = read(args.pilot_review)
        if screen["seeds"] != list(PILOT) or screen["passed"] is not True:
            raise ValueError("The full panel requires the passing pilot receipt")
    if (args.output / "outcome.json").exists() or (args.output.exists() and not args.resume):
        raise FileExistsError(args.output)
    start = time.monotonic()
    parents = args.base / "positive/parents"
    endpoints = None
    if args.seed == 2026110900:
        parents = args.base / "revision_20261122/migration"
        endpoints = args.base / "revision_20261122/token_loss_20261130/endpoints" / str(args.seed)
    args.parents = parents
    parent, splits, _, final, cached, seal, direct, donor, cfg = prepare(args, COHORT)
    if cfg.model.dtype != "bfloat16" or cfg.protocol.generation_batch_size != 32:
        raise ValueError("Expected the BF16 batch-32 scoring protocol from the archive")
    backend = HFBackend(cfg)
    states = dict(load_states(backend, parent, seal, endpoints))
    backend.config = cfg
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    replay = archive_replay(backend, states, final, cached, verifier, parent)
    initialize_arms(backend, states, splits)
    backend.restore(states["d0_direct"])
    if backend.state_hash() != direct["adapter_hash"]:
        raise ValueError("The transplanted direct update differs from the archive")
    assert_prior(backend.model, states["m1"])
    args.output.mkdir(parents=True, exist_ok=args.resume)
    replay_record = {
        "seed": args.seed, "batch_size": cfg.protocol.generation_batch_size,
        "max_new_tokens": cfg.protocol.max_new_tokens, "roles": replay,
    }
    replay_path = args.output / "replay.json"
    if replay_path.is_file() and read(replay_path) != replay_record:
        raise ValueError("Archived replay differs from the saved recovery receipt")
    if not replay_path.exists():
        write_json(replay_path, replay_record)
    destination = args.output / "scoring"
    metadata = {
        "seed": args.seed, "checkpoint": "d0_transplant", "draw": 0,
        "parent_commitment_sha256": file_digest(parent / "commitment.json"),
        "frozen_prior_adapter_hash": seal["states"]["m1"]["adapter_hash"],
        "direct_adapter_hash": direct["adapter_hash"], "donor_batch_sha256": donor["batch_sha256"],
    }
    if args.resume:
        evaluate_incrementally(backend, final, verifier, destination, metadata)
    else:
        evaluate_final(backend, final, verifier, destination, cfg.protocol.max_new_tokens, 0, metadata)
    assert_prior(backend.model, states["m1"])
    rows = {role: [] for role in ROLES}
    with (destination / "items.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            rows[entry["role"]].append(entry)
    roles = {}
    for role in ROLES:
        ids = [ex.id for ex in final[role]]
        if [row["id"] for row in rows[role]] != ids:
            raise ValueError(f"Transplant evaluation changed the full {role} item order")
        roles[role] = {
            "ids_sha256": digest(ids),
            **{name: cached[role][index].tolist() for index, name in enumerate(("m0", "m1", "s", "d"))},
            "t": [bool(row["passed"]) for row in rows[role]],
        }
    write_json(args.output / "outcome.json", {
        "seed": args.seed, "draw": 0, "replay_passed": True, "roles": roles,
        "replay_sha256": file_digest(args.output / "replay.json"),
        "scoring_sha256": file_digest(destination / "items.jsonl"),
        "elapsed_seconds": time.monotonic() - start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "extension"))
    parser.add_argument("--seed", type=int, choices=COHORT, required=True)
    for field in ("base", "request", "confirmation", "registry", "audit-receipt", "output", "pilot-review"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--archives", nargs=2, type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Commit and reuse complete original inference batches")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
