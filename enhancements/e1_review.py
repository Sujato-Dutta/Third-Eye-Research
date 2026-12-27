"""Apply the frozen eight-seed inheritance screen."""

import argparse
from pathlib import Path

from pilot_review import report
from revision_saved_audit import read
from third_eye.io import file_digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "extension", "cohort", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    cohort = read(args.cohort)
    seeds = tuple(cohort["extension_seeds"])
    if len(set(seeds)) != 4 or cohort["draw"] != 0:
        raise ValueError("Expected four additional seeds on draw zero")
    for seed in seeds:
        replay = args.extension / "replay" / f"{seed}.json"
        receipt = read(replay)
        checksum = file_digest(replay)
        if (receipt["seed"] != seed or not receipt["verified"]
                or receipt["binding"]["cohort_sha256"] != file_digest(args.cohort)):
            raise ValueError(f"Missing original-function checks for seed {seed}")
        for arm in ("t", "f"):
            result = read(args.extension / arm / str(seed) / "result.json")
            if result["replay_sha256"] != checksum:
                raise ValueError(f"Archived predictions not verified for {arm}/{seed}")
    merged = report(args.original, True, (args.extension, seeds))
    target = merged["roles"]["target_test"]["effects"]["s_minus_f"]
    ood = merged["roles"]["ood_test"]["effects"]["s_minus_f"]
    checks = {
        "target_mean": target["mean_pp"] >= cohort["target_min_mean_pp"],
        "positive_seeds": target["positive_seed_count"] >= cohort["target_min_positive_seeds"],
        "target_leave_one_out": min(target["leave_one_out_pp"]) > cohort["target_loo_strict_lower_pp"],
        "ood_no_reversal": ood["mean_pp"] >= cohort["ood_min_mean_pp"],
    }
    write_json(args.output, {**merged, "checks": checks, "passed": all(checks.values()),
                            "cohort_sha256": file_digest(args.cohort)})


if __name__ == "__main__":
    main()
