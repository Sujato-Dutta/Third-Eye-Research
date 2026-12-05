"""Audit repairs, breaks and the half-rate contrast in archived math runs."""

import argparse
from pathlib import Path

import numpy as np

from revision_saved_audit import closed_intervals, read
from third_eye.cluster import require_compute_allocation
from third_eye.experiments.long_horizon import DECLARATION, MODELS, ROLES
from third_eye.io import file_digest, write_json


STATES = ("m0", "m1", "native_t3", "native_t5", "mitigated_t3", "mitigated_t5")
BACKBONES = ("qwen3-4b", "llama-3.2-3b-instruct", "llama3.1-8b")
METRICS = ("repair_pp", "break_pp", "net_pp", "turnover_pp", "undone_first_step_fixes_pp")
POLICY = ("additional_repairs_pp", "avoided_breaks_pp", "half_rate_gain_pp")


def components(base, first, current):
    repairs = (~base & current).astype(int)
    breaks = (base & ~current).astype(int)
    undone = (~base & first & ~current).astype(int)
    return np.stack((repairs, breaks, repairs-breaks, repairs+breaks, undone), axis=1)


def half_rate_effect(native, half):
    repairs = half[:, 0] - native[:, 0]
    breaks = native[:, 1] - half[:, 1]
    effect = half[:, 2] - native[:, 2]
    if not np.array_equal(repairs+breaks, effect):
        raise ValueError("Paired policy effect must equal additional repairs and avoided breaks")
    return np.stack((repairs, breaks, effect), axis=1)


def estimates(arrays, metrics):
    return {
        "equal_role": dict(zip(metrics, closed_intervals(arrays), strict=True)),
        "by_role": {role: dict(zip(metrics, closed_intervals({role: v}), strict=True))
                    for role, v in arrays.items()},
    }


def summarize(data):
    baseline = {role: 100 * float(value[:, 0].mean()) for role, value in data.items()}

    def audit(index):
        return {role: components(value[:, 0], value[:, 1], value[:, index]) for role, value in data.items()}

    results = {"1": {"native": estimates(audit(1), METRICS)}}
    for h, native_index in ((3, 2), (5, 3)):
        native, half = audit(native_index), audit(native_index+2)
        effects = {role: half_rate_effect(native[role], half[role]) for role in ROLES}
        results[str(h)] = {
            "native": estimates(native, METRICS), "half_rate": estimates(half, METRICS),
            "half_rate_minus_native": estimates(effects, POLICY),
        }
    return {"baseline_accuracy_percent": baseline, "horizons": results}


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--source-receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the completed audit")
    receipt = read(args.source_receipt)
    if (not receipt["passed"] or tuple(receipt["states"]) != STATES
            or receipt["payload_sha256"] != file_digest(args.inputs)
            or set(receipt["parents"]) != set(BACKBONES) or set(receipt["item_sha256"]) != set(ROLES)):
        raise ValueError("A checksum-verified archive export is required")
    results = {}
    with np.load(args.inputs, allow_pickle=False) as package:
        if set(package.files) != {f"{model}/{role}" for model in BACKBONES for role in ROLES}:
            raise ValueError("Archive contents differ from the declared backbone and role set")
        for model in BACKBONES:
            parents = receipt["parents"][model]
            if [row["seed"] for row in parents] != list(MODELS[model]["seeds"]):
                raise ValueError("The original four seeds must be preserved")
            data = {role: package[f"{model}/{role}"] for role in ROLES}
            for role, array in data.items():
                if array.dtype != np.bool_ or array.shape != (4, len(STATES), DECLARATION["evaluation_items"][role]):
                    raise ValueError("Binary outcomes must align on all declared seed, checkpoint, and item axes")
            results[model] = {"parents": parents, **summarize(data)}
    write_json(args.output, {
        "passed": True, "task": "math", "rank": 16, "source_receipt_sha256": file_digest(args.source_receipt),
        "source_sha256": file_digest(__file__), "intervals": "ordinary paired seed-and-item bootstrap",
        "models": results,
    })


if __name__ == "__main__":
    main()
