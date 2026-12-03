#!/usr/bin/env python
"""Aggregate dense-equivalent MAC counts for the VLM and Expert into pie-chart CSVs.

Source of truth
---------------
``compute.csv`` written by ``experiments/.../scripts/compute.py`` (shape-based
forward hook).  Its ``macs`` column is already role-deduplicated: one row per
``(module_id, phase, flow_step)``.  Do **not** use ``workload.csv`` for MACs --
there the same MAC value is repeated once per ``tensor_role`` row, so summing it
quadruples the number.

Scope of one row group
----------------------
* ``vlm``    : 16 layers x (q, k, v, o, gate, up, down, qk, pv) = 144 modules,
               executed once per ``sample_actions()`` (phase=prefill, flow_step=-1).
* ``expert`` : the same 144 modules, executed 10 times per ``sample_actions()``
               (phase=denoise, flow_step=0..9).

Both totals are therefore "per ``sample_actions()`` call", which makes the two
pie charts directly comparable.

Outputs (written next to this script's ``data/`` directory)
----------------------------------------------------------
``vlm_operator_macs.csv``    / ``expert_operator_macs.csv``    9 slices
``vlm_block_macs.csv``       / ``expert_block_macs.csv``       3 slices

Every CSV carries both the raw integer ``macs`` and ``gmac`` (= macs / 1e9, the
value the pie plots) so the scaling is auditable rather than implicit.

Usage
-----
    python plots/vlm_expert_mac_pie/scripts/aggregate_macs.py
    python plots/vlm_expert_mac_pie/scripts/aggregate_macs.py --compute <path>
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

PLOT_DIR = Path(__file__).resolve().parents[1]
REPO = PLOT_DIR.parents[1]
DATA_DIR = PLOT_DIR / "data"

# Candidate compute.csv locations, newest-last.  The first existing path wins.
CANDIDATES = [
    REPO / "outputs/2026-09-25_phaseK_mixed-full-libero/smoke/compute.csv",
    REPO / "outputs/2026-09-25_phaseK_mixed-full-libero/libero_goal/quant/compute.csv",
    REPO / "outputs/2026-09-25_phaseK_mixed-full-libero/libero_spatial/quant/compute.csv",
]

# Operator order inside each pie: attention projections -> MLP -> attention MatMul.
OPERATORS = ["q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj",
             "qk", "pv"]

# Three-block roll-up.  Every operator must appear exactly once.
BLOCKS = {
    "attn_proj": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "attn_matmul": ("qk", "pv"),
}
BLOCK_ORDER = ["attn_proj", "mlp", "attn_matmul"]


def pick_compute(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            sys.exit(f"error: --compute {path} does not exist")
        return path
    for candidate in CANDIDATES:
        if candidate.is_file():
            return candidate
    sys.exit("error: no compute.csv found; pass --compute <path>")


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        sys.exit(f"error: {path} is empty")
    missing = {"component", "module_id", "macs"} - set(rows[0])
    if missing:
        sys.exit(f"error: {path} lacks columns {sorted(missing)}")
    return rows


def operator_of(module_id: str) -> str:
    """``vlm.layers.3.mlp.gate_proj`` -> ``gate_proj``; ``vlm.layer.0.qk`` -> ``qk``."""
    return module_id.rsplit(".", 1)[-1]


def aggregate(rows: list[dict], component: str) -> tuple[Counter, int]:
    """Sum macs per operator for one component; also return the raw row count."""
    per_op: Counter[str] = Counter()
    used = 0
    for row in rows:
        if row["component"] != component:
            continue
        op = operator_of(row["module_id"])
        if op not in OPERATORS:
            sys.exit(f"error: unexpected operator {op!r} in {row['module_id']}")
        per_op[op] += int(row["macs"])
        used += 1
    if not per_op:
        sys.exit(f"error: component {component!r} has no rows in compute.csv")
    missing = set(OPERATORS) - set(per_op)
    if missing:
        sys.exit(f"error: component {component!r} missing operators {sorted(missing)}")
    return per_op, used


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    data_dir = path.parent
    data_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", default=None,
                        help="explicit path to compute.csv (default: auto-discover)")
    args = parser.parse_args()

    compute = pick_compute(args.compute)
    rows = read_rows(compute)
    print(f"source : {compute.relative_to(REPO)}")
    print(f"rows   : {len(rows)}")

    payload = {}
    for component in ("vlm", "expert"):
        per_op, used = aggregate(rows, component)
        total = sum(per_op.values())
        if total <= 0:
            sys.exit(f"error: {component} total MACs is not positive")
        print(f"\n{component}: {used} rows, total = {total:,} MACs "
              f"({total / 1e9:.4f} GMAC per sample_actions)")

        op_rows = []
        for op in OPERATORS:
            macs = per_op[op]
            op_rows.append({
                "operator": op,
                "macs": macs,
                "gmac": f"{macs / 1e9:.6f}",
                "share": f"{macs / total:.8f}",
            })
        write_csv(DATA_DIR / f"{component}_operator_macs.csv",
                  ["operator", "macs", "gmac", "share"], op_rows)

        block_rows = []
        for block in BLOCK_ORDER:
            macs = sum(per_op[op] for op in BLOCKS[block])
            block_rows.append({
                "block": block,
                "macs": macs,
                "gmac": f"{macs / 1e9:.6f}",
                "share": f"{macs / total:.8f}",
            })
        write_csv(DATA_DIR / f"{component}_block_macs.csv",
                  ["block", "macs", "gmac", "share"], block_rows)

        for label, source in (("operator", op_rows), ("block", block_rows)):
            print(f"  [{label}] " + "  ".join(
                f"{r.get('operator') or r.get('block')}={100 * float(r['share']):.2f}%"
                for r in source))

    print(f"\nwrote CSVs to {DATA_DIR.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
