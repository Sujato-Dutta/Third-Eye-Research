"""Plan the confirmation sample using paired seed and item resampling."""

import argparse
import json
from pathlib import Path

import numpy as np

from third_eye.io import file_digest, write_json


OFFICIAL_ITEMS = 1319
DESIGNS = ((24, 1319), (32, 1319), (16, 2500), (20, 3500), (24, 4500))
FRONTIER = ((16, 7500), (20, 7500), (24, 6000), (24, 7500), (28, 6500), (32, 6000), (32, 7500))
EFFECTS_PP = (2.5, 3.0, 3.79)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived_panel(root, review):
    rows = read(review)["roles"]["target_test"]["seeds"]
    files = [root / f"{row['seed']}.json" for row in rows]
    items = [read(path)["roles"]["target_test"] for path in files]
    identities = sorted({item["id"] for group in items for item in group})
    index = {name: i for i, name in enumerate(identities)}
    values = np.zeros((len(rows), len(index)))
    mask = np.zeros_like(values)
    for seed, (row, group) in enumerate(zip(rows, items, strict=True)):
        if (len(group) != row["eligible_items"] or len({item["id"] for item in group}) != len(group)
                or any(item["m0"] or item["m1"] for item in group)):
            raise ValueError(f"Inconsistent E1 shared-error cohort for {row['seed']}")
        for item in group:
            column = index[item["id"]]
            values[seed, column] = 100 * (int(item["s"]) - int(item["f"]))
            mask[seed, column] = 1
        archive_gain = values[seed].sum() / mask[seed].sum()
        if not np.isclose(archive_gain, row["s"] - row["f"], rtol=0, atol=1e-9):
            raise ValueError(f"E1 result differs from the review for {row['seed']}")
    return values, mask, files


def plan(values, mask, n, pool_size, reps, rng, eligible_yield=1.0):
    seed_rates = values.sum(axis=1) / mask.sum(axis=1)
    s, i = values.shape
    effective_pool = OFFICIAL_ITEMS + (pool_size - OFFICIAL_ITEMS) * eligible_yield
    projected_items = round(i * effective_pool / OFFICIAL_ITEMS)
    seed_weights = rng.multinomial(n, np.full(s, 1 / s), size=reps)
    item_weights = rng.multinomial(projected_items, np.full(i, 1 / i), size=reps)
    denominators = item_weights @ mask.T
    if (denominators == 0).any():
        raise ValueError("An item resample has no eligible items")
    rates = (item_weights @ values.T) / denominators
    centered = np.sum(seed_weights * rates, axis=1) / n - seed_rates.mean()
    interval = np.quantile(centered, [.025, .975])
    return {"seeds": n, "evaluation_pool": pool_size,
            "new_item_relative_eligible_yield": eligible_yield,
            "projected_eligible_union_draws": projected_items,
            "mean_projected_shared_errors_per_seed": float(mask.sum(axis=1).mean() * projected_items / i),
            "centered_95pct_error_interval_pp": interval.tolist(),
            "projected_95pct_half_width_pp": float((interval[1] - interval[0]) / 2),
            "approximate_power_vs_zero": {str(effect): float(np.mean(effect + centered + interval[0] > 0))
                                           for effect in EFFECTS_PP},
            "approximate_power_full_primary_endpoint": {
                str(effect): float(np.mean((effect + centered + interval[0] > 0)
                                          & (effect + centered >= 2.5)))
                for effect in EFFECTS_PP
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "e1-review", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    values, mask, files = archived_panel(args.archive, args.e1_review)
    rng = np.random.default_rng(20261227)
    seed_rates = values.sum(axis=1) / mask.sum(axis=1)
    write_json(args.output, {
        "e1_review_sha256": file_digest(args.e1_review),
        "input_sha256": {path.stem: file_digest(path) for path in files},
        "source_seed_count": len(values), "distinct_eligible_items": values.shape[1],
        "pilot_seed_sd_pp": float(seed_rates.std(ddof=1)),
        "method": "Equal seed weights. Resample seeds and whole item columns independently, "
                  "retaining the same eligibility and paired decisions across seeds within each column. "
                  "Scale item draws by the projected eligible yield. Add the centered errors to fixed effects.",
        "planning_only": True,
        "official_gsm8k_items": OFFICIAL_ITEMS,
        "cohorts": [plan(values, mask, seeds, items, 20000, rng) for seeds, items in DESIGNS],
        "lower_yield_sensitivity": [plan(values, mask, seeds, items, 20000, rng, eligible_yield=0.5)
                                    for seeds, items in DESIGNS if items > OFFICIAL_ITEMS],
        "frontier_sensitivity": [plan(values, mask, seeds, items, 20000, rng, eligible_yield=yield_ratio)
                                 for seeds, items in FRONTIER for yield_ratio in (1.0, 0.5)],
    })


if __name__ == "__main__":
    main()
