"""Estimate additive response-gap components and export saved reporting data."""

import argparse
from pathlib import Path

import numpy as np

from revision_response_audit import outcomes
from revision_saved_audit import ROLES, closed_intervals, paired_data, read
from third_eye.cluster import require_compute_allocation
from third_eye.io import file_digest, write_json


COMPONENTS = ("total", "overlapping_repairs", "first_step_fixes_undone",
              "native_repairs_of_first_step_regressions", "direct_breaks_on_first_step_regressions",
              "shared_wrong", "shared_correct", "parent_accuracy", "first_update_accuracy")


def components(values):
    m0, m1, draws = paired_data(values)
    native, direct = draws[:, :, 0].mean(axis=1), draws[:, :, 1].mean(axis=1)
    total, parts = response_parts(m0, m1, native, direct)
    return np.stack((total, *parts, m0, m1), axis=1)


def response_parts(m0, m1, native, direct):
    """Decompose a matched increment gap item by item."""
    fixed, broken = ~m0 & m1, m0 & ~m1
    parts = (
        -direct * fixed,
        (native - 1) * fixed,
        native * broken,
        (1 - direct) * broken,
        (native - direct) * (~m0 & ~m1),
        (native - direct) * (m0 & m1),
    )
    total = (native - m1) - (direct - m0)
    if not np.allclose(total, sum(parts), atol=1e-12, rtol=0):
        raise ValueError("Correctness components must exactly recover the increment gap")
    return total, parts


def format_rows(report):
    rows = []
    for stream, roles in sorted(report["streams"].items()):
        for role, metrics in sorted(roles.items()):
            row = {"stream": stream, "role": role}
            row.update(metrics)
            rows.append(row)
    return rows


def main():
    require_compute_allocation()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs=2, required=True)
    for name in ("prior", "audit", "formats", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prior, audit, formats = (read(path) for path in (args.prior, args.audit, args.formats))
    matrices, items = outcomes(args.inputs, prior)
    if not audit["passed"] or items != audit["item_hashes"]:
        raise ValueError("The completed item audit must bind the same outcome identities")
    values = {role: components(matrices[role]) for role in ROLES}
    aggregate = dict(zip(COMPONENTS, closed_intervals(values)))
    if not np.isclose(aggregate["total"]["mean_pp"], audit["equal_role_contributions"]["total"]["mean_pp"], atol=1e-10):
        raise ValueError("The analyzed gap differs from the completed item audit")
    by_role = {role: dict(zip(COMPONENTS, closed_intervals({role: value}))) for role, value in values.items()}
    write_json(args.output, {"passed": True, "parents": len(matrices[ROLES[0]]),
                            "components": aggregate, "by_role": by_role,
                            "saved_output_format_rows": format_rows(formats),
                            "format_scope": formats["scope"],
                            "input_sha256": {key: file_digest(getattr(args, key)) for key in ("prior", "audit", "formats")}})


if __name__ == "__main__":
    main()
