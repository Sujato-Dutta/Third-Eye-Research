"""Reconcile full-suite and shared-error transplant evaluation on identical items."""

import argparse
import json
from pathlib import Path

from fixed_update import MATH_ROLES, PILOT, load_shared_records, read
from third_eye.io import digest, file_digest, write_json


def reconcile(shared, references, roots, final_path, seeds):
    records = load_shared_records(shared, references)
    manifest = read(final_path)
    positions = {}
    for role in MATH_ROLES:
        entry = manifest["splits"][role]
        path = final_path.parent / entry["path"]
        if file_digest(path) != entry["sha256"]:
            raise ValueError(f"Final manifest checksum mismatch for {role}")
        with path.open(encoding="utf-8") as stream:
            ids = [json.loads(line)["id"] for line in stream]
        if len(ids) != entry["count"] or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid final item IDs for {role}")
        positions[role] = ids

    roles = {role: {"seeds": []} for role in MATH_ROLES}
    bindings = {}
    for seed in seeds:
        candidates = [root / str(seed) / "outcome.json" for root in roots]
        available = [path for path in candidates if path.is_file()]
        if len(available) != 1:
            raise ValueError(f"Expected one full-suite outcome for {seed}")
        path = available[0]
        full = read(path)
        if full["seed"] != seed or full["draw"] != 0 or full["replay_passed"] is not True:
            raise ValueError(f"Inconsistent full-suite provenance for {seed}")
        bindings[str(seed)] = {"shared_error_sha256": file_digest(shared / f"{seed}.json"),
                               "full_suite_sha256": file_digest(path)}
        for role, ids in positions.items():
            archive = records[seed]["roles"][role]
            panel = full["roles"][role]
            if (panel["ids_sha256"] != digest(ids)
                    or any(len(panel[key]) != len(ids) for key in ("m0", "m1", "d", "s", "t"))):
                raise ValueError(f"Full-suite item order or length differs for {seed}/{role}")
            eligible = [i for i in range(len(ids)) if not panel["m0"][i] and not panel["m1"][i]]
            if [ids[i] for i in eligible] != [row["id"] for row in archive]:
                raise ValueError(f"Shared-error eligibility changed for {seed}/{role}")
            gained, lost = [], []
            for i, row in zip(eligible, archive, strict=True):
                if any(panel[key][i] != row[key] for key in ("m0", "m1", "d", "s")):
                    raise ValueError(f"Archived paired verdict changed on {seed}/{ids[i]}")
                if panel["t"][i] and not row["t"]:
                    gained.append(ids[i])
                elif row["t"] and not panel["t"][i]:
                    lost.append(ids[i])
            direct = sum(panel["d"][i] for i in eligible)
            old = sum(row["t"] for row in archive)
            new = sum(panel["t"][i] for i in eligible)
            roles[role]["seeds"].append({
                "seed": seed, "eligible_items": len(eligible), "direct_repairs": direct,
                "shared_batch_transplant_repairs": old, "full_batch_transplant_repairs": new,
                "full_batch_only_repairs": gained, "shared_batch_only_repairs": lost,
                "shared_batch_advantage_pp": 100 * (old - direct) / len(eligible),
                "full_batch_advantage_pp": 100 * (new - direct) / len(eligible),
            })
    for summary in roles.values():
        rows = summary["seeds"]
        n = sum(row["eligible_items"] for row in rows)
        direct = sum(row["direct_repairs"] for row in rows)
        summary["eligible_seed_item_pairs"] = n
        summary["verdict_flips"] = sum(len(row["full_batch_only_repairs"]) + len(row["shared_batch_only_repairs"])
                                       for row in rows)
        for mode in ("shared_batch", "full_batch"):
            summary[f"{mode}_pooled_advantage_pp"] = (
                100 * (sum(row[f"{mode}_transplant_repairs"] for row in rows) - direct) / n
            )
            summary[f"{mode}_equal_seed_advantage_pp"] = (
                sum(row[f"{mode}_advantage_pp"] for row in rows) / len(rows)
            )
    return {"seeds": list(seeds), "draw": 0, "eligibility_and_baseline_verdicts_match": True,
            "inputs_sha256": bindings, "final_manifest_sha256": file_digest(final_path), "roles": roles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("shared", "references", "final", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--three-seed-audit", action="store_true")
    args = parser.parse_args()
    seeds = PILOT[:3] if args.three_seed_audit else PILOT
    write_json(args.output, reconcile(args.shared, args.references, args.roots, args.final, seeds))


if __name__ == "__main__":
    main()
