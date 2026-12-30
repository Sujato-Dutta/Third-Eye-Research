"""Decompose sequential versus transplant utility using standardized E3B verdicts."""

import argparse
from pathlib import Path

import numpy as np

from fixed_update import (
    COHORT, MATH_ROLES, ROLES, conditional_rates, difficulty_panel, full_panel,
    load_full_records, overlap_metrics, read, summarize,
)
from third_eye.io import file_digest, write_json


COMPONENTS = (
    "sequential_minus_transplant", "additional_repairs", "avoided_regressions",
    "additional_shared_error_repairs", "additional_parent_recoveries",
    "avoided_regressions_original_retained", "avoided_regressions_first_update_acquired",
)
ORIGINAL = "original_retained_s_minus_t"
ACQUIRED = "first_update_acquired_s_minus_t"
PREFERENCE = "acquired_minus_original_retention_advantage"


def repair_and_retention(m0, m1, s, t):
    all_items = np.ones_like(m0)
    delta = s.astype(int) - t.astype(int)
    strata = {
        "shared_error": ~m0 & ~m1,
        "parent_error_after_first_update": m0 & ~m1,
        "original_retained": m0 & m1,
        "first_update_acquired": ~m0 & m1,
    }
    contributions = {
        "sequential_minus_transplant": all_items,
        "additional_repairs": ~m1,
        "avoided_regressions": m1,
        "additional_shared_error_repairs": strata["shared_error"],
        "additional_parent_recoveries": strata["parent_error_after_first_update"],
        "avoided_regressions_original_retained": strata["original_retained"],
        "avoided_regressions_first_update_acquired": strata["first_update_acquired"],
    }
    metrics = {name: (delta * mask, all_items) for name, mask in contributions.items()}
    for name, mask in {**strata, "all_original_solutions": m0}.items():
        metrics[f"{name}_s"] = (s & mask, mask)
        metrics[f"{name}_t"] = (t & mask, mask)
        metrics[f"{name}_s_minus_t"] = (delta * mask, mask)
    gross = {name: {"s_only": (s & ~t & mask).sum(axis=1),
                    "t_only": (t & ~s & mask).sum(axis=1)}
             for name, mask in strata.items()}
    return metrics, gross


def rates(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator > 0) * 100


def point_and_stability(metrics):
    point, seeds, omitted = {}, {}, {}
    for name, (numerator, denominator) in metrics.items():
        num, den = numerator.sum(axis=1), denominator.sum(axis=1)
        point[name] = float(rates(num.sum(), den.sum()))
        seeds[name] = rates(num, den)
        omitted[name] = rates(num.sum() - num, den.sum() - den)
    for estimate in (point, seeds, omitted):
        estimate[PREFERENCE] = estimate[ACQUIRED] - estimate[ORIGINAL]
    return point, seeds, omitted


def interval(values):
    valid = values[np.isfinite(values)]
    return np.quantile(valid, [.025, .975]).tolist() if len(valid) else None


def numbers_by_seed(values, seeds):
    return {str(seed): float(value) if np.isfinite(value) else None
            for seed, value in zip(seeds, values, strict=True)}


def describe(point, boot, per_seed, omitted, seeds):
    return {
        "estimate_pp": float(point) if np.isfinite(point) else None,
        "paired_ci95_pp": interval(boot),
        "valid_bootstrap_reps": int(np.isfinite(boot).sum()),
        "per_seed_pp": numbers_by_seed(per_seed, seeds),
        "leave_one_seed_out_pp": numbers_by_seed(omitted, seeds),
    }


def overlap_stability(eligible, d, s, t, seeds):
    mask = eligible & ~d
    counts = np.stack((mask, s & mask, t & mask, s & t & mask))
    n, a, b, both = counts.sum(axis=2)
    omitted = []
    for index in range(len(seeds)):
        leave_one = counts.sum(axis=1) - counts[:, index]
        estimates, _ = conditional_rates(*leave_one, np.ones(mask.shape[1]))
        omitted.append(estimates["excess_rate_difference"] * 100)
    return {
        "by_seed": {str(seed): {"eligible_direct_errors": int(n[i]),
                                "sequential_repairs": int(a[i]), "transplant_repairs": int(b[i]),
                                "joint_repairs": int(both[i])}
                    for i, seed in enumerate(seeds)},
        "overlap_rate_by_seed_pp": numbers_by_seed(rates(both, a), seeds),
        "leave_one_seed_out_overlap_pp": numbers_by_seed(rates(both.sum() - both, a.sum() - a), seeds),
        "leave_one_seed_out_difficulty_adjusted_gap_pp": numbers_by_seed(omitted, seeds),
    }


def review(roots, registered_review, seeds=COHORT, draws=10000):
    registered = read(registered_review)
    if registered["seeds"] != list(seeds) or registered["draw"] != 0:
        raise ValueError("Wrong cohort or draw for the registered review")
    records, bindings = load_full_records(roots, seeds)
    rng = np.random.default_rng(20261229)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), draws)
    roles, standardized_overlap, role_statistics = {}, {}, []
    for role in ROLES:
        panel = full_panel(records, role)
        m0, m1, s, d, t = (panel[name] for name in ("m0", "m1", "s", "d", "t"))
        metrics, gross = repair_and_retention(m0, m1, s, t)
        estimates, sampled = summarize(metrics, weights, rng)
        point, per_seed, omitted = point_and_stability(metrics)
        boot = {name: 100 * sampled[:, i] for i, name in enumerate(metrics)}
        boot[PREFERENCE] = boot[ACQUIRED] - boot[ORIGINAL]
        summaries = {name: {**describe(point[name], boot[name], per_seed[name], omitted[name], seeds),
                            **{k: estimates[name][k] for k in ("numerator", "denominator")}}
                     for name in metrics}
        summaries[PREFERENCE] = describe(point[PREFERENCE], boot[PREFERENCE],
                                          per_seed[PREFERENCE], omitted[PREFERENCE], seeds)
        if not np.isclose(point["sequential_minus_transplant"],
                          registered["roles"][role]["sequential_minus_fixed"]["estimate_pp"],
                          rtol=0, atol=1e-9):
            raise ValueError(f"S−T disagrees with the registered review for {role}")
        roles[role] = {
            "metrics": summaries, "discordant_items_by_stratum_and_seed": {
                str(seed): {name: {direction: int(counts[i]) for direction, counts in stratum.items()}
                            for name, stratum in gross.items()}
                for i, seed in enumerate(seeds)
            },
        }
        role_statistics.append((point, boot, per_seed, omitted))
        if role in MATH_ROLES:
            eligible = ~m0 & ~m1
            overlap, _ = summarize(overlap_metrics(d, s, t, eligible), weights, rng)
            standardized_overlap[role] = {
                "eligible_seed_item_pairs": int(eligible.sum()),
                "repairs": {arm: int((value & eligible).sum()) for arm, value in (("d", d), ("s", s), ("t", t))},
                "overlap": overlap,
                "difficulty_control": difficulty_panel(eligible, d, s, t, weights, rng),
                "seed_stability": overlap_stability(eligible, d, s, t, seeds),
            }
    equal_role = {}
    for name in (*COMPONENTS, ORIGINAL, ACQUIRED, PREFERENCE):
        averages = [np.mean(values, axis=0) for values in
                    zip(*(tuple(stat[name] for stat in role) for role in role_statistics), strict=True)]
        equal_role[name] = describe(*averages, seeds)
    return {
        "seeds": list(seeds), "draw": 0, "registered_review_sha256": file_digest(registered_review),
        "inputs_sha256": bindings, "bootstrap_reps": draws,
        "roles": roles, "equal_role": equal_role, "standardized_overlap": standardized_overlap,
        "method": {
            "contributions": "Whole-benchmark percentage points. S−T on M1 errors plus S−T on M1 correct items.",
            "preferential_retention": "Paired conditional S−T on newly acquired M1 solutions minus paired "
                                     "conditional S−T on solutions correct at both M0 and M1.",
            "intervals": "Paired percentile bootstrap over seed rows and shared benchmark item columns. "
                         "Use one seed resample across roles and the same item resample for both arms.",
            "standardized_overlap": "Use full-suite T verdicts restricted to shared M0/M1 errors. "
                                    "Shuffle T labels within the same item over eligible seeds where D fails.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--registered-review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, review(args.inputs, args.registered_review))


if __name__ == "__main__":
    main()
