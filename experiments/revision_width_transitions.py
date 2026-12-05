"""Explain the development-only batch-width comparison on aligned items."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision_batch_width import DEV_ROLES, SEEDS, WIDTHS, inputs_bound, read_scores
from revision_saved_audit import closed_intervals, read
from third_eye.cluster import require_compute_allocation
from third_eye.io import file_digest, write_json


NAMES = ("repair_8", "break_8", "net_8", "repair_32", "break_32", "net_32",
         "additional_repairs", "avoided_breaks", "net_32_minus_8")


def components(base, narrow, wide):
    """Separate gains and losses on the same starting items."""
    p, a, b = (np.asarray(x, dtype=bool) for x in (base, narrow, wide))
    if p.shape != a.shape or p.shape != b.shape:
        raise ValueError("All checkpoints must score exactly the same items")
    repair_a, break_a = (~p & a).astype(int), (p & ~a).astype(int)
    repair_b, break_b = (~p & b).astype(int), (p & ~b).astype(int)
    net = b.astype(int) - a
    if not np.array_equal(repair_b - repair_a + break_a - break_b, net):
        raise ValueError("Width effects must exactly match the sum of transitions")
    return np.stack((repair_a, break_a, repair_a-break_a, repair_b, break_b, repair_b-break_b,
                     repair_b-repair_a, break_a-break_b, net))


def verdicts(folder):
    values = {role: [] for role in DEV_ROLES}
    for row in (folder / "items.jsonl").read_text(encoding="utf-8").splitlines():
        if row:
            item = json.loads(row)
            values[item["role"]].append(item["passed"])
    return values


def audit(path):
    request, old, _, splits = inputs_bound(path)
    root = Path(request["output"])
    validation = read(root / "validated.json")
    reviewed = read(root / "review.json")
    if (not validation["passed"] or validation["request_sha256"] != file_digest(path)
            or not reviewed["passed"] or reviewed["final_items_scored"] or reviewed["seeds"] != list(SEEDS)):
        raise ValueError("Passed review of the four declared development seeds is required")
    data = {role: [] for role in DEV_ROLES}
    for seed in SEEDS:
        archived = old / str(seed)
        if any(file_digest(archived / name) != sha
               for name, sha in validation["archives"][str(seed)].items()):
            raise ValueError("Baseline items no longer match the validated archive")
        folder = root / str(seed)
        done = read(folder / "completed.json")
        if not done["passed"] or done["seed"] != seed or done["final_items_scored"]:
            raise ValueError("Invalid development receipt")
        read_scores(archived / "parent", splits, done["parent_adapter_hash"])
        baseline = verdicts(archived / "parent")
        arms = []
        for width in WIDTHS:
            arm = done["results"][str(width)]
            scores = folder / str(width)
            if (file_digest(scores / "items.jsonl") != arm["items_sha256"]
                    or file_digest(scores / "scores.json") != arm["score_sha256"]):
                raise ValueError("Development outcomes changed after the pilot")
            read_scores(scores, splits, arm["adapter_hash"])
            arms.append(verdicts(scores))
        for role in DEV_ROLES:
            data[role].append(components(baseline[role], arms[0][role], arms[1][role]))
    data = {role: np.stack(rows) for role, rows in data.items()}
    write_json(root / "item_transition_review.json", {
        "passed": True, "seeds": list(SEEDS), "review_sha256": file_digest(root / "review.json"),
        "intervals": "ordinary paired seed-and-item bootstrap; exploratory development analysis",
        "metrics": dict(zip(NAMES, closed_intervals(data), strict=True)),
        "by_role": {role: dict(zip(NAMES, closed_intervals({role: values}), strict=True))
                    for role, values in data.items()},
    })


if __name__ == "__main__":
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    audit(parser.parse_args().request)
