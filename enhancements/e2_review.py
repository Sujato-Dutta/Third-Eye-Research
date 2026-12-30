"""Summarize the matched rank-16 coordinate-change screen."""

import argparse
import json
from pathlib import Path

import numpy as np

from pilot import PILOT_SEEDS
from reparameterization import VARIANTS
from third_eye.io import file_digest, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(values):
    rotation_means = values[:, :2].mean(axis=0)
    mean = float(rotation_means.mean())
    direction = np.sign(mean)
    signed_noise = float(np.abs(values[:, 2]).mean())
    rotation_spread = float(np.abs(values[:, 0] - values[:, 1]).mean())
    joint_seed_count = int(np.sum(np.all(values[:, :2] * direction > 0, axis=1)))
    return {
        "mean_rotation_pp": mean, "rotation_draw_means_pp": rotation_means.tolist(),
        "mean_absolute_rotation_draw_difference_pp": rotation_spread,
        "mean_absolute_signed_control_difference_pp": signed_noise,
        "joint_direction_seed_count": joint_seed_count,
        "checks": {
            "both_rotation_means_exceed_1_5_pp": bool(np.all(rotation_means * direction > 1.5)),
            "both_rotations_agree_on_three_seeds": joint_seed_count >= 3,
            "exceeds_signed_control": abs(mean) > signed_noise,
            "exceeds_rotation_draw_variation": abs(mean) > rotation_spread,
        },
    }


def review(root, e1_review):
    e1_hash = file_digest(e1_review)
    if read(e1_review).get("passed") is not True:
        raise ValueError("Passing E1 review required")
    arms = ("inherited", *VARIANTS)
    outcomes = {"target_test": [], "ood_test": []}
    dtypes = set()
    for seed in PILOT_SEEDS:
        directory = root / str(seed)
        preflight_path = directory / "preflight.json"
        preflight = read(preflight_path)
        if not preflight["passed"]:
            raise ValueError(f"Failed prediction preflight for {seed}")
        dtypes.add(preflight["compute_dtype"])
        records = {arm: read(directory / f"{arm}.json") for arm in arms}
        checksum = file_digest(preflight_path)
        for arm, row in records.items():
            if (row["arm"] != arm or row["seed"] != seed or row["draw"] != 0
                    or row["e1_review_sha256"] != e1_hash or row["preflight_sha256"] != checksum
                    or any(row[key] != preflight[key] for key in (
                        "donor_batch_sha256", "optimizer_seed", "optimizer", "steps", "learning_rate",
                        "compute_dtype",
                    ))
                    or row["training"]["optimizer_steps"] != preflight["steps"]
                    or row["training"]["seed"] != preflight["optimizer_seed"]):
                raise ValueError(f"Inconsistent result provenance for {seed}/{arm}")
        for role, result in outcomes.items():
            inherited = records["inherited"]["roles"][role]
            ids = [item["id"] for item in inherited]
            if not ids or len(set(ids)) != len(ids) or any(item["m0"] or item["m1"] for item in inherited):
                raise ValueError(f"Invalid shared-error set for {seed}/{role}")
            rates = {}
            for arm, row in records.items():
                items = row["roles"][role]
                for left, right in zip(inherited, items, strict=True):
                    if any(left[key] != right[key] for key in ("id", "m0", "m1", "s", "d")):
                        raise ValueError(f"Changed paired item for {seed}/{role}/{arm}")
                rates[arm] = 100 * float(np.mean([item[arm] for item in items]))
            result.append({
                "seed": seed, "eligible_items": len(ids), "rates_pp": rates,
                "rotation_minus_inherited_pp": {arm: rates[arm] - rates["inherited"] for arm in VARIANTS},
                "rerun_minus_archived_inherited_pp": rates["inherited"] - 100 * float(np.mean(
                    [item["s"] for item in inherited]
                )),
            })
    if len(dtypes) != 1:
        raise ValueError("Compute precision differs across seeds")
    roles = {}
    for role, rows in outcomes.items():
        values = np.array([[row["rotation_minus_inherited_pp"][arm] for arm in VARIANTS] for row in rows])
        roles[role] = {"seeds": rows, **summarize(values)}
    return {
        "scope": "retrospective four-seed coordinate-change screen, draw zero, shared errors only",
        "passed": all(roles["target_test"]["checks"].values()), "roles": roles,
        "e1_review_sha256": e1_hash, "compute_dtype": dtypes.pop(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("results", "e1-review", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, review(args.results, args.e1_review))


if __name__ == "__main__":
    main()
