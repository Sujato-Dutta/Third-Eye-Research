"""Rerun inherited and fresh continuation together in the archived precision."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from pilot import PILOT_SEEDS, assert_prior, initialize_arms, load_states, prepare
from third_eye.cluster import require_compute_allocation, require_gpu_allocation
from third_eye.evaluation.runner import generate_greedy, verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.io import digest, file_digest, write_json
from third_eye.provenance import versions
from third_eye.training.hf_backend import HFBackend


ROLES = ("target_test", "ood_test")
MIN_TARGET_MEAN_PP = 3.0
MIN_POSITIVE_SEEDS = 3
MIN_TARGET_LOO_PP = 1.5
MIN_OOD_MEAN_PP = -1.5


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_items(parent, final, cached, old_f):
    native_path = parent / "scoring/d0_native/items.jsonl"
    native_texts = {}
    with native_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["role"], row["id"])
            if key in native_texts:
                raise ValueError(f"Duplicate archived prediction for {key}")
            native_texts[key] = row
    items, reference = {}, {}
    for role in ROLES:
        m0, m1, s, d = cached[role][:4]
        eligible = np.flatnonzero(~m0 & ~m1)
        items[role] = [final[role][index] for index in eligible]
        reference[role] = []
        for item, old, index in zip(items[role], old_f["roles"][role], eligible, strict=True):
            native = native_texts[role, item.id]
            if (old["id"] != item.id or old["m0"] or old["m1"] or old["s"] != bool(s[index])
                    or old["d"] != bool(d[index]) or native["passed"] != bool(s[index])):
                raise ValueError(f"Archived prediction and shared-error identity differ for {role}/{item.id}")
            reference[role].append({"id": item.id, "archived_s": bool(s[index]),
                                    "archived_f": old["f"], "archived_s_text_sha256": digest(native["completion"])})
    return items, reference


def evaluate(backend, items, verifier):
    outputs = {}
    for role, examples in items.items():
        texts = generate_greedy(backend, examples, backend.config.protocol.max_new_tokens, [0] * len(examples))
        outcomes = verify_completions(verifier, examples, texts)
        outputs[role] = [(bool(verdict), digest(text)) for verdict, text in zip(outcomes, texts, strict=True)]
    return outputs


def train_and_evaluate(backend, items, verifier, batch, match):
    training = backend.train(batch, match["optimizer_seed"], max_steps=match["steps"])
    if training["optimizer_steps"] != match["steps"] or training["seed"] != match["optimizer_seed"]:
        raise ValueError("Continuation did not reproduce the optimizer schedule")
    end = backend.state_hash()
    outcomes = evaluate(backend, items, verifier)
    if backend.state_hash() != end:
        raise ValueError("Scoring mutated the adapter")
    return training, end, outcomes


def run(args):
    require_gpu_allocation()
    started = time.monotonic()
    if args.output.exists():
        raise FileExistsError(args.output)
    parent, splits, batches, final, cached, seal, match, donor, cfg = prepare(args)
    if cfg.model.dtype != "bfloat16" or cfg.training.learning_rate != match["learning_rate"]:
        raise ValueError("Expected the archived BF16 precision and learning rate")
    original = read(args.original / "f" / str(args.seed) / "result.json")
    commitment = file_digest(parent / "commitment.json")
    prior_hash = seal["states"]["m1"]["adapter_hash"]
    donor_hash = digest([row.to_dict() for row in batches[0]])
    if (original["seed"] != args.seed or original["draw"] != 0
            or original["mode"] != "f" or original["archived_commitment_sha256"] != commitment
            or original["prior_adapter_hash"] != prior_hash or original["donor_batch_sha256"] != donor_hash
            or donor_hash != donor["batch_sha256"]):
        raise ValueError("Fresh pilot and rerun do not reference the same inputs")
    items, reference = archive_items(parent, final, cached, original)
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    if not all(verify_completions(verifier, [row.example for row in batches[0]],
                                  [row.completion for row in batches[0]])):
        raise ValueError("Archived donor failed reverification")
    backend = HFBackend(cfg)
    states = dict(load_states(backend, parent, seal))
    backend.config = cfg
    backend.restore(states["m1"])
    if backend.state_hash() != prior_hash:
        raise ValueError("Inherited start does not reproduce the archive")
    training_s, hash_s, results_s = train_and_evaluate(backend, items, verifier, batches[0], match)
    print(f"{args.seed} inherited arm scored", flush=True)

    initialize_arms(backend, states, splits)
    fresh = backend.snapshot()
    if (fresh.keys() != states["m0"].keys()
            or any(value.dtype != states["m0"][key].dtype or not torch.equal(value, states["m0"][key])
                   for key, value in fresh.items())
            or backend.state_hash() != match["start_hash"]):
        raise ValueError("Fresh initialization differs from the committed direct start")
    training_f, hash_f, results_f = train_and_evaluate(backend, items, verifier, batches[0], match)
    assert_prior(backend.model, states["m1"])
    roles = {}
    for role in ROLES:
        roles[role] = [
            {**old, "s": s, "f": f, "s_text_sha256": s_text, "f_text_sha256": f_text}
            for old, (s, s_text), (f, f_text) in zip(
                reference[role], results_s[role], results_f[role], strict=True
            )
        ]
    write_json(args.output, {
        "seed": args.seed, "draw": 0, "precision": cfg.model.dtype,
        "software_versions": versions(), "elapsed_seconds": time.monotonic() - started,
        "archive_commitment_sha256": commitment, "donor_batch_sha256": donor_hash,
        "configuration_sha256": cfg.fingerprint, "prior_adapter_hash": prior_hash,
        "fresh_initialization_matches_direct": True, "fresh_start_hash": match["start_hash"],
        "training": {"s": training_s, "f": training_f},
        "end_adapter_hashes": {"s": hash_s, "f": hash_f},
        "archive_end_adapter_hashes": {
            "s": seal["states"]["d0_native"]["adapter_hash"], "f": original["active_adapter_hash"],
        },
        "roles": roles,
    })
    print(f"{args.seed} matched rerun completed", flush=True)


def review(root, e1):
    records = [read(root / str(seed) / "result.json") for seed in PILOT_SEEDS]
    if any(record["seed"] != seed or record["draw"] != 0 or record["precision"] != "bfloat16"
           or not record["fresh_initialization_matches_direct"]
           or record["software_versions"] != records[0]["software_versions"]
           for seed, record in zip(PILOT_SEEDS, records, strict=True)):
        raise ValueError("Mismatched rerun provenance")
    original = read(e1)
    if not original["passed"]:
        raise ValueError("Expected a passing eight-seed E1 receipt")
    results = {}
    for role in ROLES:
        rows = []
        archived = {row["seed"]: row for row in original["roles"][role]["seeds"]}
        for record in records:
            seed = record["seed"]
            cases = record["roles"][role]
            if len(cases) != archived[seed]["eligible_items"] or len({row["id"] for row in cases}) != len(cases):
                raise ValueError(f"Unexpected shared-error set for {seed}/{role}")
            rates = {arm: 100 * float(np.mean([row[arm] for row in cases]))
                     for arm in ("s", "f", "archived_s", "archived_f")}
            if any(abs(rates[f"archived_{arm}"] - archived[seed][arm]) > 1e-9 for arm in ("s", "f")):
                raise ValueError(f"Archived rates do not match E1 for {seed}/{role}")
            rows.append({"seed": seed, "eligible_items": len(cases), **rates,
                         "s_minus_f_pp": rates["s"] - rates["f"],
                         "archive_s_minus_f_pp": rates["archived_s"] - rates["archived_f"],
                         "archive_agreement": {
                             "s_verdict_matches": sum(r["s"] == r["archived_s"] for r in cases),
                             "f_verdict_matches": sum(r["f"] == r["archived_f"] for r in cases),
                             "s_exact_text_matches": sum(r["s_text_sha256"] == r["archived_s_text_sha256"]
                                                         for r in cases),
                         },
                         "endpoint_matches": {arm: record["end_adapter_hashes"][arm]
                                              == record["archive_end_adapter_hashes"][arm] for arm in ("s", "f")}})
        effects = np.array([row["s_minus_f_pp"] for row in rows])
        results[role] = {
            "seeds": rows, "mean_s_minus_f_pp": float(effects.mean()),
            "mean_archived_s_minus_f_pp": float(np.mean([row["archive_s_minus_f_pp"] for row in rows])),
            "positive_seeds": int(np.sum(effects > 0)),
            "leave_one_out_pp": ((effects.sum() - effects) / (len(effects) - 1)).tolist(),
        }
    target = results["target_test"]
    checks = {
        "target_mean": target["mean_s_minus_f_pp"] >= MIN_TARGET_MEAN_PP,
        "positive_seeds": target["positive_seeds"] >= MIN_POSITIVE_SEEDS,
        "target_leave_one_out": min(target["leave_one_out_pp"]) > MIN_TARGET_LOO_PP,
        "ood_no_reversal": results["ood_test"]["mean_s_minus_f_pp"] >= MIN_OOD_MEAN_PP,
    }
    return {"passed": all(checks.values()), "checks": checks, "roles": results,
            "e1_review_sha256": file_digest(e1), "precision": "bfloat16",
            "note": "Archived S text used full-suite batch composition. Archived F stores verifier verdicts only."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    worker = modes.add_parser("run")
    worker.add_argument("--seed", type=int, choices=PILOT_SEEDS, required=True)
    for field in ("request", "confirmation", "parents", "registry", "audit-receipt", "original", "output"):
        worker.add_argument("--" + field, type=Path, required=True)
    worker.add_argument("--archives", nargs=2, type=Path, required=True)
    auditor = modes.add_parser("review")
    for field in ("results", "e1-review", "output"):
        auditor.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run":
        run(args)
    else:
        require_compute_allocation()
        write_json(args.output, review(args.results, args.e1_review))


if __name__ == "__main__":
    main()
