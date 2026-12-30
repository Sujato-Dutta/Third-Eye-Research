"""Compare frozen sums of independently fitted first updates."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from fixed_update import COHORT, ROLES, read, summarize
from third_eye.io import digest, file_digest, write_json


PAIRS = ((2026110900, 2026110913), (2026110914, 2026110915),
         (2026110916, 2026110917), (2026110918, 2026110919))


def run(args):
    from pilot import assert_prior, check_zero_update, install_prior, load_states, prepare
    from third_eye.cluster import require_gpu_allocation
    from third_eye.evaluation.final import evaluate_final
    from third_eye.evaluation.runner import generate_greedy, verify_completions
    from third_eye.evaluation.verifiers import VerifierRegistry
    from third_eye.training.hf_backend import HFBackend

    require_gpu_allocation()
    screen = read(args.fixed_review)
    if screen["seeds"] != list(COHORT) or screen["passed"] is not True:
        raise ValueError("Independent composition requires a passing full fixed-update review")
    if args.output.exists():
        raise FileExistsError(args.output)
    pair = PAIRS[args.pair]
    inputs = []
    for seed in pair:
        args.seed = seed
        args.parents = args.base / "positive/parents"
        endpoints = None
        if seed == 2026110900:
            args.parents = args.base / "revision_20261122/migration"
            endpoints = args.base / "revision_20261122/token_loss_20261130/endpoints" / str(seed)
        parent, _, _, final, cached, seal, _, _, cfg = prepare(args, COHORT)
        initial = read(parent / "initial_pool.json")
        first = seal["states"]["m1"]
        batch = initial["batch"]
        if (len(batch) != 8 or digest(batch) != first["batch_sha256"]
                or first["start_hash"] != seal["states"]["m0"]["adapter_hash"]):
            raise ValueError(f"First update does not match the parent-harvest commitment for {seed}")
        inputs.append((parent, endpoints, final, cached, seal, cfg, batch))
    a, b = inputs
    configs = [deepcopy(x[5].to_dict()) for x in inputs]
    for config in configs:
        config["protocol"].pop("seed")
    if configs[0] != configs[1] or a[5].model.dtype != "bfloat16":
        raise ValueError("Both first updates require the same pinned BF16 configuration")
    first_a, first_b = (x[4]["states"]["m1"] for x in inputs)
    if first_a["optimizer_seed"] == first_b["optimizer_seed"] or first_a["batch_sha256"] == first_b["batch_sha256"]:
        raise ValueError("First updates need independent optimizer seeds and distinct donor batches")
    batch_ids = [{row["example"]["id"] for row in x[6]} for x in inputs]
    if any(len(ids) != 8 for ids in batch_ids):
        raise ValueError("Expected distinct verified items within each batch")
    final = a[2]
    for role in ROLES:
        if ([item.id for item in final[role]] != [item.id for item in b[2][role]]
                or not np.array_equal(a[3][role][0], b[3][role][0])):
            raise ValueError(f"The independently fitted branches lack a paired {role} parent")
    backend = HFBackend(a[5])
    snapshots = [dict(load_states(backend, x[0], x[4], x[1])) for x in inputs]
    backend.config = a[5]
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    for state, inputs_for_seed in zip(snapshots, inputs, strict=True):
        check_zero_update(state["m0"])
        for i, name in enumerate(("m0", "m1")):
            backend.restore(state[name])
            for role in ROLES:
                items = final[role][:backend.config.protocol.generation_batch_size]
                predictions = generate_greedy(backend, items, backend.config.protocol.max_new_tokens, [0] * len(items))
                verdicts = verify_completions(verifier, items, predictions)
                if not np.array_equal(verdicts, inputs_for_seed[3][role][i, :len(items)]):
                    raise ValueError(f"Numerical replay failed for {name}/{role}")
    args.output.mkdir(parents=True, exist_ok=False)
    outcomes = {role: {
        "ids_sha256": digest([item.id for item in final[role]]),
        "m0": a[3][role][0].tolist(), "a": a[3][role][1].tolist(), "b": b[3][role][1].tolist(),
    } for role in ROLES}
    for name, first, second in (("ab", 0, 1), ("ba", 1, 0)):
        backend.restore(snapshots[second]["m1"])
        prior = snapshots[first]["m1"]
        install_prior(backend.model, prior)
        destination = args.output / name
        evaluate_final(backend, final, verifier, destination, backend.config.protocol.max_new_tokens, 0, {
            "pair": list(pair), "composition": name,
            "frozen_prior_adapter_hash": inputs[first][4]["states"]["m1"]["adapter_hash"],
        })
        assert_prior(backend.model, prior)
        with (destination / "items.jsonl").open(encoding="utf-8") as stream:
            rows = {role: [] for role in ROLES}
            for line in stream:
                row = json.loads(line)
                rows[row["role"]].append(row)
        for role in ROLES:
            if [row["id"] for row in rows[role]] != [item.id for item in final[role]]:
                raise ValueError(f"Composition changed item order for {name}/{role}")
            outcomes[role][name] = [bool(row["passed"]) for row in rows[role]]
        backend.model.delete_adapter("frozen_prior")
        backend.model.set_adapter("default")
    write_json(args.output / "outcome.json", {
        "pair": list(pair), "roles": outcomes, "shared_batch_examples": sorted(batch_ids[0] & batch_ids[1]),
        "first_batch_hashes": [first_a["batch_sha256"], first_b["batch_sha256"]],
        "optimizer_seeds": [first_a["optimizer_seed"], first_b["optimizer_seed"]],
        "fixed_review_sha256": file_digest(args.fixed_review),
    })


def review(root, fixed_receipt, draws=5000):
    rows = [read(root / str(i) / "outcome.json") for i in range(len(PAIRS))]
    if any(row["pair"] != list(pair) or row["fixed_review_sha256"] != file_digest(fixed_receipt)
           for row, pair in zip(rows, PAIRS, strict=True)):
        raise ValueError("Independent-pair provenance differs")
    rng = np.random.default_rng(20261228)
    weights = rng.multinomial(len(PAIRS), np.full(len(PAIRS), 1 / len(PAIRS)), draws)
    roles, utility = {}, {}
    for role in ROLES:
        records = [row["roles"][role] for row in rows]
        if any(x["ids_sha256"] != records[0]["ids_sha256"] for x in records):
            raise ValueError("Independent pairs use different evaluation items")
        m0, a, b, ab, ba = [np.array([r[arm] for r in records], dtype=bool)
                           for arm in ("m0", "a", "b", "ab", "ba")]
        m0_i, a_i, b_i, ab_i, ba_i = [x.astype(int) for x in (m0, a, b, ab, ba)]
        eligible_ab, eligible_ba = ~m0 & ~a, ~m0 & ~b
        direction_ab, direction_ba = ab_i - b_i, ba_i - a_i
        all_items = np.ones_like(m0)
        metrics = {
            "interaction_ab": (direction_ab - a_i + m0_i, all_items),
            "interaction_ba": (direction_ba - b_i + m0_i, all_items),
            "repair_advantage_ab": (direction_ab * eligible_ab, eligible_ab),
            "repair_advantage_ba": (direction_ba * eligible_ba, eligible_ba),
            "order_disagreement": (ab != ba, all_items),
        }
        estimates, samples = summarize(metrics, weights, rng)
        roles[role] = estimates
        for i, name in enumerate(("interaction_ab", "interaction_ba")):
            utility.setdefault(name, []).append(samples[:, i])
    return {
        "pairs": [row["pair"] for row in rows],
        "training_example_overlap": [row["shared_batch_examples"] for row in rows],
        "roles": roles,
        "equal_role_interaction": {
            name: {"estimate_pp": float(np.mean([entry[name]["estimate_pp"] for entry in roles.values()])),
                   "paired_ci95_pp": (100 * np.quantile(np.mean(values, axis=0), [.025, .975])).tolist()}
            for name, values in utility.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "review"))
    parser.add_argument("--fixed-review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair", type=int, choices=range(len(PAIRS)))
    parser.add_argument("--results", type=Path)
    for field in ("base", "request", "confirmation", "registry", "audit-receipt"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--archives", nargs=2, type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        required = (args.base, args.request, args.confirmation, args.registry, args.audit_receipt, args.archives)
        if args.pair is None or not all(required):
            parser.error("Run requires a pair and all archived input bindings")
        run(args)
    else:
        if args.results is None:
            parser.error("Review requires the paired result root")
        write_json(args.output, review(args.results, args.fixed_review))


if __name__ == "__main__":
    main()
