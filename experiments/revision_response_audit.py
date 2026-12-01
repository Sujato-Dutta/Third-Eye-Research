"""Decompose the matched continuation effect using sealed binary outcomes."""

import argparse
from pathlib import Path

import numpy as np

from revision_saved_audit import DRAW_COUNT, ROLES, STATES, paired_data, read
from third_eye.cluster import require_compute_allocation
from third_eye.experiments.positive_regime import DECLARATION
from third_eye.io import file_digest, write_json


STRATA = ("both_wrong", "both_correct", "first_update_fixed", "first_update_broke")


def outcomes(paths, prior):
    if sorted(file_digest(path) for path in paths) != sorted(prior["input_artifacts"]):
        raise ValueError("Use the two verified outcome bundles from the completed audit")
    import json

    parents = {}
    signature = None
    for path in paths:
        with np.load(path, allow_pickle=False) as bundle:
            metadata = json.loads(str(bundle["metadata"]))
            current = (metadata["item_hashes"], metadata["input_hashes"])
            if ((signature is not None and current != signature)
                    or current[1] != prior["input_hashes"]
                    or metadata["development_final_disjoint"] is not True):
                raise ValueError("Final item identities differ")
            signature = current
            for index, seed in enumerate(metadata["seeds"]):
                if seed in parents:
                    raise ValueError("Duplicate archived seed")
                parents[seed] = {role: bundle[role][index] for role in ROLES}
    if sorted(parents) != DECLARATION["seeds"]:
        raise ValueError("All 20 archived seeds are required")
    result = {role: np.stack([parents[seed][role] for seed in sorted(parents)]) for role in ROLES}
    for role, values in result.items():
        if values.shape[1:] != (len(STATES), DECLARATION["evaluation_items"][role]):
            raise ValueError(f"Unexpected outcome dimensions for {role}")
    return result, signature[0]


def audit_matrices(values):
    m0, m1, arms = paired_data(values)
    native, direct = arms[:, :, 0].mean(axis=1), arms[:, :, 1].mean(axis=1)
    gap = (native - m1) - (direct - m0)
    masks = (~m0 & ~m1, m0 & m1, ~m0 & m1, m0 & ~m1)
    parts = {name: gap * mask for name, mask in zip(STRATA, masks)}
    if arms.shape[1] != DRAW_COUNT or not np.allclose(sum(parts.values()), gap, atol=1e-12, rtol=0):
        raise ValueError("Baseline correctness strata must add up to the paired response gap")
    direct_fixes = direct * ~m0
    numerators = {
        "shared_wrong_native_fix_rate": native * masks[0],
        "shared_wrong_direct_fix_rate": direct * masks[0],
        "shared_wrong_fix_rate_gap": (native - direct) * masks[0],
        "shared_correct_native_break_rate": (1 - native) * masks[1],
        "shared_correct_direct_break_rate": (1 - direct) * masks[1],
        "shared_correct_break_rate_gap": (direct - native) * masks[1],
        "first_update_fixes_undone_rate": (1 - native) * masks[2],
        "overlap_among_direct_fixes": direct_fixes * m1,
        "first_update_recovery_rate": masks[2],
    }
    denominators = dict(zip(numerators, [masks[0]] * 3 + [masks[1]] * 3 + [masks[2], direct_fixes, ~m0]))
    return parts, numerators, denominators, direct_fixes, m1


def interval(point, samples):
    valid = samples[np.isfinite(samples)]
    if not np.isfinite(point) or not len(valid):
        return {"mean_pp": None, "ci95_pp": None, "valid_bootstrap_draws": len(valid)}
    return {"mean_pp": float(100 * point), "ci95_pp": (100 * np.quantile(valid, [.025, .975])).tolist(),
            "valid_bootstrap_draws": len(valid)}


def role_audit(values, seed_weights, rng):
    parts, num, den, direct_fixes, m1 = audit_matrices(values)
    names = tuple(num)
    keys = ("total", *STRATA)
    stacked = np.stack([sum(parts.values()), *parts.values(), *num.values(), *den.values()], axis=1)
    estimates = stacked.mean(axis=(0, 2))
    n_items = values.shape[2]
    boots = np.empty((len(seed_weights), stacked.shape[1]))
    # Reuse the item resample for every checkpoint and seed in this role.
    for start in range(0, len(boots), 64):
        stop = min(start + 64, len(boots))
        item_weights = rng.multinomial(n_items, np.full(n_items, 1/n_items), size=stop-start) / n_items
        averaged = np.einsum("bn,nki->bki", seed_weights[start:stop], stacked, optimize=True)
        boots[start:stop] = np.einsum("bi,bki->bk", item_weights, averaged, optimize=True)
    k = len(keys)
    size = len(names)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = estimates[k:k+size] / estimates[k+size:]
        rate_boots = boots[:, k:k+size] / boots[:, k+size:]
        overlap = direct_fixes.sum()
        counts = direct_fixes @ m1.T
        n = len(values)
        identity = np.arange(n)
        expected = (counts.sum() - counts.trace()) / ((n-1) * overlap)
        shuffles = []
        while len(shuffles) < len(boots):
            order = rng.permutation(n)
            if np.all(order != identity):
                shuffles.append(counts[identity, order].sum() / overlap)
        null = {"mean_pct": float(100 * expected),
                "reference_range95_pct": (100 * np.quantile(shuffles, [.025, .975])).tolist(),
                "draws": len(shuffles), "scheme": "permute first-update seeds without fixed points, preserve item IDs"}
    report = {"stratum_contributions": {key: interval(estimates[i], boots[:, i]) for i, key in enumerate(keys)},
              "conditional_rates": {name: interval(rates[i], rate_boots[:, i]) for i, name in enumerate(names)},
              "mean_eligible_items_per_seed_draw": {name: float(estimates[k+size+i] * n_items)
                                                     for i, name in enumerate(names)},
              "shuffled_overlap": null}
    return report, estimates[:k], boots[:, :k]


def summarize(values, reps=5000):
    n = len(values[ROLES[0]])
    if n < 2 or any(len(values[role]) != n for role in ROLES):
        raise ValueError("Balanced paired inputs required")
    rng = np.random.default_rng(20261130)
    seed_weights = rng.multinomial(n, np.full(n, 1/n), size=reps) / n
    results = {role: role_audit(values[role], seed_weights, rng) for role in ROLES}
    overall = np.mean([result[1] for result in results.values()], axis=0)
    boots = np.mean([result[2] for result in results.values()], axis=0)
    return {"parents": n, "draws_per_parent": DRAW_COUNT, "bootstrap_replicates": reps,
            "roles": {role: result[0] for role, result in results.items()},
            "equal_role_contributions": {key: interval(overall[i], boots[:, i])
                                         for i, key in enumerate(("total", *STRATA))}}


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs=2, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    prior = read(args.prior)
    if not prior["passed"]:
        raise ValueError("Verified input audit required")
    values, item_hashes = outcomes(args.inputs, prior)
    result = summarize(values)
    for role, report in result["roles"].items():
        actual = report["conditional_rates"]["overlap_among_direct_fixes"]["mean_pp"]
        if not np.isclose(actual, 100 * prior["item_flips"][role]["already_fixed_share"], atol=1e-9):
            raise ValueError("Existing overlap result failed reproduction")
    write_json(args.output, {"passed": True, "item_hashes": item_hashes, "source_sha256": file_digest(__file__),
                            "input_artifacts": prior["input_artifacts"], **result})


if __name__ == "__main__":
    main()
