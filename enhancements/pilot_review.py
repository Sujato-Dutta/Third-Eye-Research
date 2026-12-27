"""Summarize four archived pilot seeds on fixed shared-error items."""

import argparse
from pathlib import Path

import numpy as np

from pilot import PILOT_SEEDS
from revision_saved_audit import read
from third_eye.io import write_json


def load(root, arm, seeds=PILOT_SEEDS):
    result = {seed: read(root / arm / str(seed) / "result.json") for seed in seeds}
    for seed, record in result.items():
        if (record["seed"] != seed or record["draw"] != 0 or record["mode"] != arm
                or record["scope"] != "retrospective archived pilot"):
            raise ValueError(f"Unexpected pilot result for {arm}/{seed}")
    return result


def report(root, include_fresh=False, extension=None):
    t = load(root, "t")
    f = load(root, "f") if include_fresh else {}
    if extension is not None:
        extension_root, extension_seeds = extension
        if set(extension_seeds) & set(PILOT_SEEDS) or not include_fresh:
            raise ValueError("Expected four additional seeds and both arms")
        t.update(load(extension_root, "t", extension_seeds))
        f.update(load(extension_root, "f", extension_seeds))
    seeds = tuple(t)
    result = {}
    for role in ("target_test", "ood_test"):
        rows = []
        for seed in seeds:
            data = t[seed]["roles"][role]
            if not data or len({d["id"] for d in data}) != len(data):
                raise ValueError("Expected nonempty unique shared-error items")
            if any(d["m0"] or d["m1"] for d in data):
                raise ValueError("A pilot item was solved by an original checkpoint")
            arms = ("d", "s", "t")
            if include_fresh:
                for key in ("archived_commitment_sha256", "donor_batch_sha256", "prior_adapter_hash"):
                    if t[seed][key] != f[seed][key]:
                        raise ValueError(f"Mismatched pilot provenance: {key}")
                for a, b in zip(data, f[seed]["roles"][role], strict=True):
                    if any(a[k] != b[k] for k in ("id", "m0", "m1", "d", "s")):
                        raise ValueError("Pilot arms have different outcome pairs")
                    a["f"] = b["f"]
                arms += ("f",)
            rows.append({"seed": seed, "eligible_items": len(data),
                         **{arm: 100 * float(np.mean([item[arm] for item in data])) for arm in arms}})
        contrasts = {"s_minus_d": ("s", "d"), "t_minus_d": ("t", "d"), "s_minus_t": ("s", "t")}
        if include_fresh:
            contrasts.update({"f_minus_t": ("f", "t"), "s_minus_f": ("s", "f")})
        effects = {}
        for contrast, (a, b) in contrasts.items():
            estimates = np.asarray([row[a] - row[b] for row in rows])
            mean = float(estimates.mean())
            effects[contrast] = {"mean_pp": mean, "seed_effects_pp": estimates.tolist(),
                                 "agreeing_seed_count": int(np.sum(estimates * mean > 0))}
            if extension is not None:
                effects[contrast]["positive_seed_count"] = int(np.sum(estimates > 0))
                effects[contrast]["leave_one_out_pp"] = (
                    (estimates.sum() - estimates) / (len(estimates) - 1)
                ).tolist()
        result[role] = {"seeds": rows, "effects": effects}
    if extension is not None:
        return {"scope": "retrospective eight-seed screen, draw zero, shared errors only",
                "roles": result}
    target = result["target_test"]["effects"]
    training = target["s_minus_t"]
    observed = target["s_minus_d"]["mean_pp"]
    composition = target["t_minus_d"]["mean_pp"] / observed if observed > 0 else None
    signal = abs(training["mean_pp"]) >= 1.5 and training["agreeing_seed_count"] >= 3
    composition_signal = (composition is not None and composition >= .75
                          and target["t_minus_d"]["agreeing_seed_count"] >= 3)
    return {"scope": "retrospective four-seed pilot, draw zero, shared errors only",
            "roles": result, "composition_share_target": composition,
            "s_minus_t_screen": signal, "composition_screen": composition_signal,
            "next": "review pilot for fresh matched-arm runs" if signal or composition_signal
                    else "review seed spread before deciding whether to add four pilot seeds",
            "elapsed_seconds": {"t": [t[s]["elapsed_seconds"] for s in PILOT_SEEDS],
                                "f": [f[s]["elapsed_seconds"] for s in PILOT_SEEDS] if f else []}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-fresh", action="store_true")
    args = parser.parse_args()
    write_json(args.output, report(args.results, args.include_fresh))


if __name__ == "__main__":
    main()

