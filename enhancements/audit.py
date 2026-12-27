"""Paired diagnostic estimates from sealed, item-aligned continuation outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision_response_components import response_parts
from revision_saved_audit import ROLES, STATES, paired_data, read
from third_eye.experiments.positive_regime import DECLARATION
from third_eye.io import file_digest, write_json


def load_archives(paths, receipt, allow_partial=False):
    expected = set(receipt["input_artifacts"])
    seeds = {}
    identities = None
    seen = set()
    for path in paths:
        sha = file_digest(path)
        if sha not in expected or sha in seen:
            raise ValueError("Unknown or repeated outcome archive")
        seen.add(sha)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            if (meta["input_hashes"] != receipt["input_hashes"]
                    or meta["development_final_disjoint"] is not True
                    or identities not in (None, meta["item_hashes"])):
                raise ValueError("Archive manifests or held-out item identities differ")
            identities = meta["item_hashes"]
            for role in ROLES:
                shape = (len(meta["seeds"]), len(STATES), DECLARATION["evaluation_items"][role])
                if data[role].shape != shape or data[role].dtype != np.bool_:
                    raise ValueError(f"Invalid outcome array for {role}")
            for i, seed in enumerate(meta["seeds"]):
                if seed in seeds or seed not in DECLARATION["seeds"]:
                    raise ValueError(f"Unknown or duplicate seed {seed}")
                seeds[seed] = {role: data[role][i] for role in ROLES}
    if not allow_partial and (seen != expected or sorted(seeds) != DECLARATION["seeds"]):
        raise ValueError("The audit requires all 20 frozen seeds")
    return sorted(seeds), {r: np.stack([seeds[s][r] for s in sorted(seeds)]) for r in ROLES}


def metrics(values):
    m0, m1, arms = paired_data(values)
    native, direct = arms[:, :, 0].astype(float), arms[:, :, 1].astype(float)
    old, new = m0[:, None, :], m1[:, None, :]
    total, _ = response_parts(old, new, native, direct)
    wrong = np.broadcast_to(~old & ~new, total.shape)
    changed = total * (old != new)
    return np.stack((total, changed, total - changed, native * wrong, direct * wrong, wrong), axis=2)


def summarize(matrix, draws):
    """Use a pooled shared-error denominator, retaining the same item pairs."""
    def pp(x):
        return round(float(100 * x), 8)

    point = matrix.mean(axis=(0, 3))
    denominator = point[:, 5]
    diffs = np.divide(point[:, 3] - point[:, 4], denominator,
                      out=np.full(len(point), np.nan), where=denominator > 0)
    raw = draws[..., 5]
    paired = np.divide(draws[..., 3] - draws[..., 4], raw,
                       out=np.full(raw.shape, np.nan), where=raw > 0)
    return [{
        "draw": index if index < len(point) - 1 else "mean",
        "response_gap_pp": pp(val[0]),
        "changed_correctness_pp": pp(val[1]),
        "unchanged_correctness_pp": pp(val[2]),
        "shared_error_advantage_pp": pp(diffs[index]) if denominator[index] else None,
        "shared_error_ci95_pp": [pp(x) for x in np.quantile(paired[:, index][np.isfinite(paired[:, index])], [.025, .975])]
        if np.isfinite(paired[:, index]).any() else None,
        "valid_bootstrap_reps": int(np.isfinite(paired[:, index]).sum()),
    } for index, val in enumerate(point)]


def audit(seed_ids, outcomes, reps=5000, rng_seed=20261224):
    rng = np.random.default_rng(rng_seed)
    seed_count = len(seed_ids)
    seed_weights = rng.multinomial(seed_count, np.full(seed_count, 1/seed_count), size=reps) / seed_count
    per_role = {}
    joint = []
    for role, values in outcomes.items():
        m = metrics(values)
        m = np.concatenate((m, m.mean(axis=1, keepdims=True)), axis=1)
        item_count = values.shape[-1]
        boots = np.empty((reps, m.shape[1], m.shape[2]))
        for start in range(0, reps, 64):
            end = min(reps, start + 64)
            items = rng.multinomial(item_count, np.full(item_count, 1/item_count), size=end-start) / item_count
            seed_means = np.einsum("bs,sdmi->bdmi", seed_weights[start:end], m, optimize=True)
            boots[start:end] = np.einsum("bi,bdmi->bdm", items, seed_means)
        joint.append((m.mean(axis=(0, 3)), boots))
        denom_by_seed = m[:, -1, 5].sum(axis=1).astype(int)
        net = (m[:, -1, 3] - m[:, -1, 4]).sum(axis=1)
        denominator = int(denom_by_seed.sum())
        rate = net.sum() / denominator if denominator else None
        leave_one_out = [
            {"seed": seed, "eligible_items": int(denom_by_seed[i]),
             "shared_error_advantage_without_seed_pp": float(
                 100 * (net.sum() - net[i]) / (denominator - denom_by_seed[i]))
             if denominator > denom_by_seed[i] else None}
            for i, seed in enumerate(seed_ids)]
        # Proxy power uses S-D from the archived study because S-T and F-T
        # have no observed pilot variance. This is planning sensitivity only.
        def power(target_n):
            weights = rng.multinomial(target_n, np.full(seed_count, 1/seed_count), size=reps)
            stage = np.empty(reps)
            for start in range(0, reps, 64):
                end = min(reps, start + 64)
                item_weights = rng.multinomial(item_count, np.full(item_count, 1/item_count), size=end-start)
                num = np.einsum("bs,si,bi->b", weights[start:end], m[:, -1, 3] - m[:, -1, 4],
                                item_weights, optimize=True)
                den = np.einsum("bs,si,bi->b", weights[start:end], m[:, -1, 5],
                                item_weights, optimize=True)
                stage[start:end] = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
            residual = 100 * (stage[np.isfinite(stage)] - rate)
            if not len(residual):
                return None
            half_width = float(np.quantile(np.abs(residual), .95))
            return {"seed_count": target_n, "proxy_ci_half_width_pp": half_width,
                    "minimum_effect_80pct_power_pp": float(half_width - np.quantile(residual, .2)),
                    "power_at_1_5_pp": float(np.mean(np.abs(residual + 1.5) > half_width))}
        per_role[role] = {"eligible_seed_item_pairs": denominator,
                          "unique_eligible_items": int(np.any(m[:, -1, 5], axis=0).sum()),
                          "per_draw": summarize(m, boots), "leave_one_seed_out": leave_one_out,
                          "proxy_power": [power(n) for n in (12, 16, 20)] if rate is not None else []}
    point = np.mean([x[0] for x in joint], axis=0)[-1]
    bootstrap = np.mean([x[1] for x in joint], axis=0)[:, -1]
    equal_role = {name: {"mean_pp": float(100 * value),
                        "ci95_pp": (100 * np.quantile(bootstrap[:, i], [.025, .975])).tolist()}
                  for i, (name, value) in enumerate(zip(
                      ("response_gap", "changed_correctness", "unchanged_correctness"), point[:3]))}
    return {"seeds": seed_ids, "reps": reps, "complete_frozen_cohort": seed_ids == DECLARATION["seeds"],
            "roles": per_role, "equal_role": equal_role,
            "power_scope": "Uses archived S-D variance as a proxy. Re-estimate with the relevant pilot contrast."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    seeds, data = load_archives(args.archives, read(args.receipt), args.allow_partial)
    report = audit(seeds, data)
    write_json(args.output, report)


if __name__ == "__main__":
    main()

