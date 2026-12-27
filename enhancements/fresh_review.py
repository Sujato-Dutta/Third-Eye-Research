"""Joint seed-and-item analysis of separately generated matched-arm outcomes."""

import argparse
from pathlib import Path

import numpy as np

from fresh import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS
from revision_saved_audit import read
from third_eye.io import file_digest, write_json


CONTRASTS = {"s_minus_d": ("s", "d"), "t_minus_d": ("t", "d"),
             "s_minus_t": ("s", "t"), "f_minus_t": ("f", "t"),
             "s_minus_f": ("s", "f")}
ENDPOINTS = ("shared_error_repair", "break_on_prior_correct", "accuracy")
EQUIVALENCE_PP = 1.0


def convert(record, width, role, ids):
    arms = {name: record[name][role] for name in ("m0", "m1")}
    arms.update({name: record["widths"][str(width)][name][role]
                 for name in ("d", "s", "t", "f")})
    if any([row["id"] for row in rows] != ids or any(type(row["passed"]) is not bool for row in rows)
           for rows in arms.values()):
        raise ValueError("Outcome IDs are missing, reordered or differ across arms")
    out = {name: np.asarray([row["passed"] for row in rows], dtype=bool) for name, rows in arms.items()}
    missed = ~out["m0"] & ~out["m1"]
    correct = out["m1"]
    metrics = {name: np.stack((v & missed, ~v & correct, v)).astype(float) for name, v in out.items()}
    numerator = np.stack([metrics[a] - metrics[b] for a, b in CONTRASTS.values()])
    return numerator, np.stack((missed, correct, np.ones(len(ids), dtype=bool)))


def analyze(records, width, role, draws, rng, weights, reference_width=None):
    ids = [row["id"] for row in records[0]["m0"][role]]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Expected a nonempty set of unique item IDs")
    scores, counts = zip(*(convert(row, width, role, ids) for row in records), strict=True)
    scores, counts = np.stack(scores), np.stack(counts)
    if reference_width is not None:
        ref_scores, ref_counts = zip(*(convert(row, reference_width, role, ids) for row in records), strict=True)
        if not np.array_equal(counts, np.stack(ref_counts)):
            raise ValueError("Width comparison uses different baseline correctness masks")
        scores -= np.stack(ref_scores)
    denominator = counts.sum(axis=(0, 2))
    point = np.divide(scores.sum(axis=(0, 3)), denominator,
                      out=np.full(scores.shape[1:3], np.nan), where=denominator > 0)
    boots = []
    for start in range(0, draws, 64):
        end = min(draws, start + 64)
        item_weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=end-start)
        num = np.einsum("bs,scmi,bi->bcm", weights[start:end], scores, item_weights, optimize=True)
        den = np.einsum("bs,smi,bi->bm", weights[start:end], counts, item_weights, optimize=True)
        boots.append(np.divide(num, den[:, None, :], out=np.full(num.shape, np.nan), where=den[:, None, :] > 0))
    samples = 100*np.concatenate(boots)
    fields = {}
    for i, name in enumerate(CONTRASTS):
        fields[name] = {}
        for j, endpoint in enumerate(ENDPOINTS):
            valid = samples[:, i, j]
            valid = valid[np.isfinite(valid)]
            # Five comparisons within role, width and readout.
            ci = np.quantile(valid, [.005, .995]).tolist() if len(valid) else None
            fields[name][endpoint] = {
                "mean_pp": float(100 * point[i, j]) if np.isfinite(point[i, j]) else None,
                "joint_simultaneous_ci95_pp": ci,
                "within_1pp_margin": bool(ci and ci[0] > -EQUIVALENCE_PP and ci[1] < EQUIVALENCE_PP),
                "eligible_seed_item_pairs": int(denominator[j]),
            }
    return fields


def review(root, seeds, draws=5000):
    records = []
    pending = []
    terminal = {}
    for seed in seeds:
        folder = root / str(seed)
        if (folder / "terminal.json").exists():
            terminal[seed] = read(folder / "terminal.json")["reason"]
        elif not (folder / "result.json").exists():
            pending.append(seed)
        else:
            result = read(folder / "result.json")
            if result["seed"] != seed or file_digest(folder / "commitment.json") != result["commitment_sha256"]:
                raise ValueError(f"Outcome commitment differs for seed {seed}")
            records.append(result)
    result = {"declared_seeds": seeds, "pending": pending, "terminal": terminal}
    if pending or terminal:
        result["complete_for_matched_inference"] = False
        return result
    widths = tuple(records[0]["widths"])
    if any(tuple(row["widths"]) != widths for row in records):
        raise ValueError("Different widths across seeds")
    roles = tuple(records[0]["m0"])
    rng = np.random.default_rng(20261224)
    n = len(records)
    weights = rng.multinomial(n, np.full(n, 1/n), size=draws)
    result["complete_for_matched_inference"] = True
    result["bootstrap_reps"] = draws
    result["results"] = {width: {role: analyze(records, width, role, draws, rng, weights)
                                for role in roles} for width in widths}
    if set(widths) == {"8", "32"}:
        result["wide_minus_narrow"] = {
            role: analyze(records, "32", role, draws, rng, weights, reference_width="8") for role in roles}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["development", "confirmation"], required=True)
    parser.add_argument("--seed-count", type=int, choices=(4, 8, 12, 16, 20), required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grid = DEVELOPMENT_SEEDS if args.phase == "development" else CONFIRMATION_SEEDS
    if args.seed_count > len(grid) or (args.phase == "confirmation" and args.seed_count < 12):
        parser.error("Select an eligible fixed seed count for this phase")
    write_json(args.output, review(args.results, grid[:args.seed_count]))


if __name__ == "__main__":
    main()

