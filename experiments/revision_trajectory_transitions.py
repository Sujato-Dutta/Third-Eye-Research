"""Attribute native trajectory score changes to item repairs and regressions."""

import argparse
from pathlib import Path

import numpy as np

from revision_saved_audit import closed_intervals, read
from third_eye.cluster import require_compute_allocation
from third_eye.experiments.long_horizon import ENDPOINTS, MODELS, ROLES
from third_eye.io import file_digest, write_json


HORIZONS = (3, 5)
MEASURES = ("net_from_parent", "repaired_from_parent", "broken_from_parent",
            "net_after_first", "new_repairs", "new_breaks",
            "undone_first_fixes", "restored_first_regressions")


def transitions(first, final):
    """Recover identified transitions from paired differences against the base."""
    if any(not np.isin(v, (-1, 0, 1)).all() for v in (first, final)) or np.any(abs(final-first) > 1):
        raise ValueError("Differences must arise from three aligned binary checkpoints")
    new_repairs = (first == 0) & (final == 1)
    new_breaks = (first == 0) & (final == -1)
    undone = (first == 1) & (final == 0)
    restored = (first == -1) & (final == 0)
    parts = np.stack((final, (final == 1), -(final == -1).astype(int), final-first,
                      new_repairs, -new_breaks.astype(int), -undone.astype(int), restored), axis=1)
    if not np.array_equal(parts[:, 1:3].sum(axis=1), final) or not np.array_equal(parts[:, 4:].sum(axis=1), final-first):
        raise ValueError("The item transitions do not sum to both score changes")
    return parts


def summarize(data):
    if set(data) != set(ROLES) or any(x.ndim != 3 or x.shape[0] != 4 or x.shape[1] < len(ENDPOINTS)
                                      or x.shape[2] == 0 for x in data.values()):
        raise ValueError("Expected four complete seeds on the same three evaluation roles")
    results = {}
    for offset, horizon in enumerate(HORIZONS, start=1):
        effects = {role: transitions(values[:, 0], values[:, offset]) for role, values in data.items()}
        aggregate = dict(zip(MEASURES, closed_intervals(effects), strict=True))
        by_role = {}
        for role, values in effects.items():
            first_fixes = int(np.count_nonzero(data[role][:, 0] == 1))
            undone = int(-values[:, 6].sum())
            by_role[role] = {
                "effects": dict(zip(MEASURES, closed_intervals({role: values}), strict=True)),
                "first_update_fixes": first_fixes, "first_update_fixes_undone": undone,
                "fraction_undone": undone / first_fixes if first_fixes else None,
                "final_items_per_seed": values.shape[-1],
            }
        results[str(horizon)] = {"equal_role": aggregate, "by_role": by_role}
    return results


def from_archived_qwen():
    from cross_cluster_review import collect
    import ls6_runtime as runtime

    model = "qwen3-8b"
    runner, request = runtime.imports("horizon")
    staged = runtime.CONTROL / "dgx_review/horizon"
    record = read(staged / "receipt.json")
    source_hash = file_digest(staged / "contrasts.npz")
    request_hash = file_digest(Path(request["output"]) / "request.json")
    remote = record["parents"]
    if (not record["passed"] or record["kind"] != "horizon"
            or record["request_sha256"] != request_hash or record["contrasts_sha256"] != source_hash
            or record["source_tree_sha256"] != request["source_tree_sha256"]
            or [p["index"] for p in remote] != [0, 1]):
        raise ValueError("Archived cross-cluster receipt does not match the original mathematics trajectory")
    staging = read(runtime.CONTROL / "results_verified.json")
    expected = {f"horizon-{model}-{index}" for index in (2, 3)}
    if not staging["passed"] or not expected.issubset(
        {row["key"] for row in staging["results"] if row["status"] == "verified_for_import"}
    ):
        raise ValueError("Verified local archive receipts required")
    local, parents = collect(runner, request, "horizon", (2, 3), verified_archives=(2, 3))
    receipts = remote + parents
    if [p["seed"] for p in receipts] != list(MODELS[model]["seeds"]):
        raise ValueError("Original paired seed cohort differs")
    with np.load(staged / "contrasts.npz", allow_pickle=False) as archived:
        data = {role: np.concatenate((archived[role], local[role])) for role in ROLES}
    return model, data, receipts, request_hash


def from_trajectories(request_path, model):
    from long_horizon_trajectories import checked, inspect

    req = checked(request_path)
    root = Path(req["output"])
    data = {role: [] for role in ROLES}
    parents = []
    for index, seed in enumerate(MODELS[model]["seeds"]):
        folder = root / "parents" / model / str(seed)
        if not read(folder / "lossless_retention.json")["passed"]:
            raise ValueError("Every parent must have a checkpoint retention receipt")
        effects = inspect(req, model, index)
        parents.append({"seed": seed, "completed_sha256": file_digest(folder / "completed.json")})
        for role in ROLES:
            data[role].append(effects[role])
    return model, {role: np.stack(values) for role, values in data.items()}, parents, file_digest(request_path)


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the existing analysis")
    if (args.request is None) != (args.model is None):
        parser.error("--request and --model must be supplied together")
    result = from_archived_qwen() if args.request is None else from_trajectories(args.request, args.model)
    model, contrasts, parents, request_hash = result
    write_json(args.output, {
        "passed": True, "model": model, "parents": parents, "request_sha256": request_hash,
        "source_sha256": file_digest(__file__), "interval": "ordinary paired seed-and-item bootstrap",
        "horizons": summarize(contrasts),
    })


if __name__ == "__main__":
    main()
