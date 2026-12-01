"""Measure paired LoRA weight increments from sealed adapter archives."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from safetensors.torch import load

from revision_response_audit import outcomes
from revision_saved_audit import DRAW_COUNT, ROLES, paired_data, read
from revision_token_loss import input_binding, within_seed_correlation
from third_eye.cluster import require_compute_allocation
from third_eye.experiments.positive_regime import DECLARATION
from third_eye.experiments.regime_revision import effective_distance, factor_pairs
from third_eye.io import file_digest, write_json


def factors(path):
    state = read(path / "state.json")
    name = "adapter_model.safetensors"
    raw = path / name
    if raw.is_file():
        content = raw.read_bytes()
    else:
        with gzip.open(raw.with_suffix(".safetensors.gz"), "rb") as source:
            content = source.read()
    if hashlib.sha256(content).hexdigest() != state["weights"][name]:
        raise ValueError(f"Archived adapter bytes differ at {path}")
    weights = {key: value.float().numpy() for key, value in load(content).items()}
    training = state["config"]["training"]
    return factor_pairs(weights), training["alpha"] / training["rank"]


def distance(first, last):
    return effective_distance(first[0], last[0], first[1], last[1])["frobenius_norm"]


def alignment(first, second, net):
    if first == 0 or second == 0:
        return None
    return float(np.clip((net**2 - first**2 - second**2) / (2 * first * second), -1, 1))


def geometry(args):
    result = []
    for seed in DECLARATION["seeds"]:
        _, seal, paths = input_binding(args, seed)
        parent, first = (factors(paths[name]) for name in ("m0", "m1"))
        first_norm = distance(parent, first)
        draws = []
        for draw in range(DRAW_COUNT):
            native, direct = (factors(paths[f"d{draw}_{arm}"]) for arm in ("native", "direct"))
            native_norm, direct_norm = distance(first, native), distance(parent, direct)
            draws.append({
                "native_norm": native_norm,
                "direct_norm": direct_norm,
                "native_alignment_with_first": alignment(first_norm, native_norm, distance(parent, native)),
            })
        result.append({"seed": seed, "first_norm": first_norm, "draws": draws,
                       "adapter_hashes": {name: seal["states"][name]["adapter_hash"] for name in paths}})
    return result


def summarize(rows, matrices):
    gains = []
    for role in ROLES:
        m0, m1, arms = paired_data(matrices[role])
        gains.append(((arms[:, :, 0].astype(float) - m1[:, None]) -
                      (arms[:, :, 1].astype(float) - m0[:, None])).mean(axis=2))
    target = np.mean(gains, axis=0)
    n = len(rows)
    weights = np.random.default_rng(20261130).multinomial(n, np.full(n, 1/n), size=5000) / n
    metrics = {
        "native_minus_direct_norm": np.array([
            [d["native_norm"] - d["direct_norm"] for d in row["draws"]] for row in rows]),
        "native_alignment_with_first": np.array([
            [d["native_alignment_with_first"] for d in row["draws"]] for row in rows], dtype=float),
    }
    results = {}
    for label, values in metrics.items():
        if not np.isfinite(values).all():
            results[label] = {"available": False, "finite_cells": int(np.isfinite(values).sum())}
            continue
        point = within_seed_correlation(values, target, np.full(n, 1/n))
        samples = within_seed_correlation(values, target, weights)
        finite = samples[np.isfinite(samples)]
        results[label] = {"available": bool(np.isfinite(point)), "valid_bootstrap_draws": len(finite),
                          "pearson_r": float(point) if np.isfinite(point) else None,
                          "ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else None}
    return results


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "request", "registry", "confirmation", "endpoints", "output", "prior"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Result receipt already exists")
    rows = geometry(args)
    matrices, identities = outcomes(args.inputs, read(args.prior))
    write_json(args.output, {"passed": True, "parents": len(rows), "draws_per_parent": DRAW_COUNT,
                            "item_hashes": identities, "geometry": rows,
                            "exploratory_within_seed": summarize(rows, matrices),
                            "source_sha256": file_digest(__file__)})


if __name__ == "__main__":
    main()
