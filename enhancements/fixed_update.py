"""Analyze frozen update composition on sealed Third Eye outcomes."""

import argparse
from collections import Counter
import json
from math import comb, prod
from pathlib import Path

import numpy as np

from third_eye.io import file_digest, write_json


PILOT = (2026110913, 2026110914, 2026110915, 2026110916)
EXTENSION = (2026110917, 2026110918, 2026110919, 2026110900)
COHORT = PILOT + EXTENSION
MATH_ROLES = ("target_test", "ood_test")
ROLES = (*MATH_ROLES, "retention_test")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def overlap_metrics(d, s, t, eligible):
    uncorrected = eligible & ~d
    corrected = eligible & d
    return {
        "both_repair": (uncorrected & s & t, uncorrected),
        "sequential_only": (uncorrected & s & ~t, uncorrected),
        "transplant_only": (uncorrected & ~s & t, uncorrected),
        "neither_repairs": (uncorrected & ~s & ~t, uncorrected),
        "transplant_reproduces_sequential_additional_repairs": (uncorrected & s & t, uncorrected & s),
        "transplant_repairs_when_direct_and_sequential_fail": (uncorrected & ~s & t, uncorrected & ~s),
        "direct_correct_sequential_only": (corrected & s & ~t, corrected),
        "direct_correct_transplant_only": (corrected & ~s & t, corrected),
        "disagreement_when_direct_correct": (corrected & (s != t), corrected),
    }


def summarize(metrics, seed_weights, rng):
    """Resample whole item profiles across seeds and keep arms paired."""
    n_items = next(iter(metrics.values()))[0].shape[1]
    size = min(len(seed_weights), 64)
    num = np.stack([x for x, _ in metrics.values()]).astype(float)
    den = np.stack([x for _, x in metrics.values()]).astype(float)
    draws = []
    for start in range(0, len(seed_weights), size):
        seeds = seed_weights[start:start + size]
        items = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=len(seeds))
        a = np.einsum("bs,msi,bi->bm", seeds, num, items, optimize=True)
        b = np.einsum("bs,msi,bi->bm", seeds, den, items, optimize=True)
        draws.append(np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0))
    draws = np.concatenate(draws)
    summaries = {}
    for index, name in enumerate(metrics):
        numerator, denominator = float(num[index].sum()), int(den[index].sum())
        valid = draws[:, index][np.isfinite(draws[:, index])]
        per_seed_den = den[index].sum(axis=1)
        per_seed = np.divide(num[index].sum(axis=1), per_seed_den,
                             out=np.full(len(per_seed_den), np.nan), where=per_seed_den > 0)
        summaries[name] = {
            "numerator": numerator, "denominator": denominator,
            "estimate_pp": 100 * numerator / denominator if denominator else None,
            "paired_ci95_pp": (100 * np.quantile(valid, [.025, .975])).tolist() if len(valid) else None,
            "valid_bootstrap_reps": len(valid),
            "equal_seed_estimate_pp": float(100 * np.nanmean(per_seed)) if (per_seed_den > 0).any() else None,
        }
    return summaries, draws


def load_shared_records(root, references):
    records = {}
    for seed in COHORT:
        t = read(root / f"{seed}.json")
        f = read(references / f"{seed}.json")
        if (t["seed"] != seed or f["seed"] != seed or t["mode"] != "t" or f["mode"] != "f"
                or t["draw"] != 0 or f["draw"] != 0 or any(t[k] != f[k] for k in (
                    "archived_commitment_sha256", "donor_batch_sha256", "prior_adapter_hash"
                ))):
            raise ValueError(f"Unexpected provenance for {seed}")
        records[seed] = t
        for role in MATH_ROLES:
            for a, b in zip(t["roles"][role], f["roles"][role], strict=True):
                if a["m0"] or a["m1"] or any(a[k] != b[k] for k in ("id", "m0", "m1", "s", "d")):
                    raise ValueError(f"Mismatched shared errors for {seed}/{role}")
    return records


def shared_panel(records, role):
    identities = sorted({row["id"] for value in records.values() for row in value["roles"][role]})
    index = {name: i for i, name in enumerate(identities)}
    eligible, d, s, t = np.zeros((4, len(records), len(index)), dtype=bool)
    for lane, entry in enumerate(records.values()):
        for row in entry["roles"][role]:
            column = index[row["id"]]
            if eligible[lane, column]:
                raise ValueError(f"Repeated item {row['id']}")
            eligible[lane, column] = True
            d[lane, column], s[lane, column], t[lane, column] = (row[k] for k in ("d", "s", "t"))
    return eligible, d, s, t


def shared_review(root, references, draws=5000):
    records = load_shared_records(root, references)
    rng = np.random.default_rng(20261228)
    weights = rng.multinomial(len(COHORT), np.full(len(COHORT), 1 / len(COHORT)), draws)
    results = {}
    for role in MATH_ROLES:
        eligible, d, s, t = shared_panel(records, role)
        metrics = overlap_metrics(d, s, t, eligible)
        estimates, _ = summarize(metrics, weights, rng)
        results[role] = {
            "eligible_seed_item_pairs": int(eligible.sum()),
            "repairs": {arm: int(mat.sum()) for arm, mat in (("d", d), ("s", s), ("t", t))},
            "overlap": estimates,
        }
    return {"seeds": list(COHORT), "draw": 0, "roles": results,
            "inputs_sha256": {str(seed): file_digest(root / f"{seed}.json") for seed in COHORT}}


def exact_overlap_null(n, s, t, observed):
    """Count binary label assignments by total overlap under item-stratified shuffling."""
    counts = {0: 1}
    informative = []
    permutable = []
    assignments = []
    for index, (n_i, s_i, t_i) in enumerate(zip(n, s, t, strict=True)):
        if n_i == 0:
            continue
        support = range(max(0, s_i + t_i - n_i), min(s_i, t_i) + 1)
        item_counts = {k: comb(s_i, k) * comb(n_i - s_i, t_i - k) for k in support}
        assignments.append(comb(n_i, t_i))
        if 0 < t_i < n_i:
            permutable.append(index)
        if len(item_counts) > 1:
            informative.append(index)
        combined = Counter()
        for before, before_count in counts.items():
            for overlap, count in item_counts.items():
                combined[before + overlap] += before_count * count
        counts = combined
    total = prod(assignments)
    if sum(counts.values()) != total or observed not in counts:
        raise ValueError("Invalid overlap permutation support")
    integral = 0
    quantiles = []
    for overlap, count in sorted(counts.items()):
        integral += count
        while len(quantiles) < 2 and integral * 40 >= (1, 39)[len(quantiles)] * total:
            quantiles.append(overlap)
    return {
        "one_sided_exact_p": sum(count for overlap, count in counts.items() if overlap >= observed) / total,
        "central_95pct_overlap_pairs": quantiles,
        "possible_overlap_pairs": [min(counts), max(counts)],
        "distinct_transplant_label_assignments": str(total),
        "items_by_eligible_seed_count": dict(sorted(Counter(int(x) for x in n if x).items())),
        "items_with_permutable_transplant_labels": len(permutable),
        "items_with_variable_overlap": len(informative),
        "eligible_pairs_on_variable_overlap_items": int(n[informative].sum()),
        "sequential_repairs_on_variable_overlap_items": int(s[informative].sum()),
    }


def conditional_rates(n, s, t, both, item_weights):
    """Calculate pooled raw rates and excess over the expected within-item overlap."""
    overlap_null_by_item = np.divide(s * t, n, out=np.zeros_like(n, dtype=float), where=n > 0)
    success_n = (item_weights * s).sum(axis=-1)
    failure_n = (item_weights * (n - s)).sum(axis=-1)
    combined_t = (item_weights * t).sum(axis=-1)
    overlap = (item_weights * both).sum(axis=-1)
    expected_overlap = (item_weights * overlap_null_by_item).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        success_rate = overlap / success_n
        failure_rate = (combined_t - overlap) / failure_n
        null_success_rate = expected_overlap / success_n
        null_failure_rate = (combined_t - expected_overlap) / failure_n
        difference = success_rate - failure_rate
        null_difference = null_success_rate - null_failure_rate
    return {
        "transplant_rate_when_sequential_succeeds": success_rate,
        "transplant_rate_when_sequential_fails": failure_rate,
        "observed_rate_difference": difference,
        "expected_rate_when_sequential_succeeds": null_success_rate,
        "expected_rate_when_sequential_fails": null_failure_rate,
        "expected_rate_difference": null_difference,
        "excess_rate_difference": difference - null_difference,
        "excess_rate_when_sequential_succeeds": success_rate - null_success_rate,
    }, expected_overlap


def difficulty_panel(eligible, d, s, t, seed_weights, rng):
    mask = eligible & ~d
    panel = np.stack((mask, s & mask, t & mask, s & t & mask))
    panel = panel[:, :, mask.any(axis=0)]
    n, success, transplant, both = panel.sum(axis=1)
    n_items = len(n)
    point, expected = conditional_rates(n, success, transplant, both, np.ones(n_items))
    item_weights = np.empty((len(seed_weights), 0))
    if n_items:
        item_weights = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=len(seed_weights))
    # Both arms and the eligibility mask travel together in every seed and item resample.
    boot_totals = np.einsum("bs,msi->mbi", seed_weights, panel, optimize=True)
    boots, _ = conditional_rates(*boot_totals, item_weights)
    valid_draws = {name: values[np.isfinite(values)] for name, values in boots.items()}
    return {
        "eligible_direct_error_pairs": int(n.sum()),
        "distinct_items": n_items,
        "observed_overlap_pairs": int(both.sum()),
        "expected_overlap_pairs": float(expected),
        "sequential_success_pairs": int(success.sum()),
        "sequential_failure_pairs": int((n - success).sum()),
        "transplant_repairs_when_sequential_fails": int((transplant - both).sum()),
        "rates_and_differences": {
            name: {
                "estimate_pp": float(100 * value) if np.isfinite(value) else None,
                "paired_ci95_pp": (100 * np.quantile(valid_draws[name], [.025, .975])).tolist()
                if len(valid_draws[name]) else None,
                "valid_bootstrap_reps": len(valid_draws[name]),
            }
            for name, value in point.items()
        },
        "permutation": exact_overlap_null(n, success, transplant, int(both.sum())),
    }


def difficulty_review(root, references, draws=10000):
    records = load_shared_records(root, references)
    rng = np.random.default_rng(20261228)
    seed_weights = rng.multinomial(len(records), np.full(len(records), 1 / len(records)), draws)
    results = {role: difficulty_panel(*shared_panel(records, role), seed_weights, rng)
               for role in MATH_ROLES}
    return {
        "seeds": list(COHORT), "draw": 0, "roles": results,
        "inputs_sha256": {str(seed): file_digest(root / f"{seed}.json") for seed in COHORT},
        "reference_inputs_sha256": {str(seed): file_digest(references / f"{seed}.json") for seed in COHORT},
        "null": "Exchange transplant verdicts across eligible seed slots within the same problem. "
                "Retain the eligible mask, sequential verdicts and each problem's transplant success total. "
                "Exact upper-tail probability for total observed overlap.",
        "intervals": "Percentile bootstrap resampling paired seed rows and problem columns. "
                     "Recalculate item margins in each draw.",
    }


def full_metrics(m0, m1, s, d, t):
    a, b, c, e, f = [x.astype(int) for x in (m0, m1, s, d, t)]
    all_items = np.ones_like(m0)
    eligible = ~m0 & ~m1
    seq = c - b - e + a
    fixed = f - b - e + a
    residual = c - f
    if not np.array_equal(seq, fixed + residual):
        raise ValueError("The paired response-gap identity failed")
    return {
        "sequential_increment": (c - b, all_items),
        "fixed_increment": (f - b, all_items),
        "direct_increment": (e - a, all_items),
        "sequential_gap": (seq, all_items),
        "fixed_gap": (fixed, all_items),
        "sequential_minus_fixed": (residual, all_items),
        "sequential_repair_advantage": ((c - e) * eligible, eligible),
        "fixed_repair_advantage": ((f - e) * eligible, eligible),
        "sequential_minus_fixed_repair": (residual * eligible, eligible),
        "sequential_breaks": (~s & m1, m1),
        "fixed_breaks": (~t & m1, m1),
        "direct_breaks": (~d & m0, m0),
        **overlap_metrics(d, s, t, eligible),
    }


def load_full_records(roots, seeds):
    roots = list(roots)
    records = []
    bindings = {}
    for seed in seeds:
        paths = [root / str(seed) / "outcome.json" for root in roots]
        existing = [path for path in paths if path.is_file()]
        if len(existing) != 1:
            raise ValueError(f"Expected one full-suite outcome for {seed}")
        row = read(existing[0])
        if row["seed"] != seed or row["draw"] != 0 or not row["replay_passed"]:
            raise ValueError(f"Invalid full-suite provenance for {seed}")
        records.append(row)
        bindings[str(seed)] = file_digest(existing[0])
    return records, bindings


def full_panel(records, role):
    first = records[0]["roles"][role]
    arrays = {}
    for arm in ("m0", "m1", "s", "d", "t"):
        if any(rec["roles"][role]["ids_sha256"] != first["ids_sha256"]
               or len(rec["roles"][role][arm]) != len(first[arm])
               or any(type(v) is not bool for v in rec["roles"][role][arm]) for rec in records):
            raise ValueError(f"Unpaired items for {role}/{arm}")
        arrays[arm] = np.array([rec["roles"][role][arm] for rec in records], dtype=bool)
    return arrays


def full_review(roots, seeds, draws=5000):
    records, _ = load_full_records(roots, seeds)
    rng = np.random.default_rng(20261228)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), draws)
    results, equal_boot, equal_seeds = {}, {}, {}
    for role in ROLES:
        metrics = full_metrics(**full_panel(records, role))
        estimates, boot = summarize(metrics, weights, rng)
        results[role] = estimates
        for name, (num, den) in metrics.items():
            if name in ("sequential_increment", "fixed_increment", "direct_increment",
                        "sequential_gap", "fixed_gap", "sequential_minus_fixed"):
                equal_seeds.setdefault(name, []).append(100 * (num.sum(axis=1) / den.sum(axis=1)))
                equal_boot.setdefault(name, []).append(100 * boot[:, list(metrics).index(name)])
    utility = {}
    for name, role_seeds in equal_seeds.items():
        per_seed = np.mean(role_seeds, axis=0)
        utility[name] = {
            "estimate_pp": float(np.mean(per_seed)), "per_seed_pp": per_seed.tolist(),
            "paired_ci95_pp": np.quantile(np.mean(equal_boot[name], axis=0), [.025, .975]).tolist(),
        }
    gap = utility["fixed_gap"]
    checks = {
        "negative_equal_role_fixed_gap": gap["estimate_pp"] < 0,
        "negative_fixed_gap_at_least_three_seeds": sum(x < 0 for x in gap["per_seed_pp"]) >= 3,
        "positive_fixed_repair_advantage_both_math_roles": all(
            results[role]["fixed_repair_advantage"]["estimate_pp"] > 0 for role in MATH_ROLES
        ),
        "standardized_replay_passed": True,
    }
    return {"seeds": list(seeds), "draw": 0, "roles": results, "equal_role": utility,
            "exploratory_screen": checks, "passed": bool(all(checks.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("shared", "difficulty", "pilot", "full"))
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode in ("shared", "difficulty"):
        if len(args.inputs) != 1 or args.references is None:
            parser.error("Shared-error review needs one inputs directory and archived references")
        review = shared_review if args.mode == "shared" else difficulty_review
        result = review(args.inputs[0], args.references)
    else:
        result = full_review(args.inputs, PILOT if args.mode == "pilot" else COHORT)
    write_json(args.output, result)
    if args.mode == "pilot" and not result["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
