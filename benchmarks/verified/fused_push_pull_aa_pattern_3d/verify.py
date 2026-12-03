#!/usr/bin/env python3
"""Machine referee over ``result.json`` (exit 0 = pass). Locked constants only.

Deliberately independent of ``run.py``'s own ``verdict()``: this file owns the
thresholds (``LOCKED``) and recomputes every pass/fail from the raw numbers, so
a bug (or a fudge) in the writer cannot green the referee.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
GATE = 0.15   # owner precision standard: > 15% unacceptable
TARGET = 0.03  # self-imposed
LOCKED = {
    "gate": GATE,
    "target": TARGET,
    "mass_drift_max": 1e-12,
    "equivalence_max": 1e-13,   # bit-level: same operator, different loop order
    "control_min": GATE,        # controls must FAIL the gate
    "rate_excess_finest_max": 0.03,
    "dispersion_c_spread_max": 1.3,
    "grids_min": 2,
    "arms": ("ab", "fused_push_pull"),
}


def check(result: dict) -> tuple[list[str], list[dict]]:
    bad: list[str] = []
    table: list[dict] = []
    if result.get("gate") != GATE:
        bad.append(f"gate constant drifted: {result.get('gate')}")
    grids = result["grids"]
    if len(grids) < LOCKED["grids_min"]:
        bad.append(f"need >= {LOCKED['grids_min']} resolutions, got {len(grids)}")
    for g in grids:
        n = g["grid"]
        for arm in LOCKED["arms"]:
            rec = g["arms"][arm]
            ok_gate = rec["u_rel_l2"] < GATE
            ok_tgt = rec["u_rel_l2"] < TARGET
            table.append({"grid": n, "arm": arm, "u_rel_l2": rec["u_rel_l2"],
                          "gate<15%": ok_gate, "target<3%": ok_tgt})
            if not ok_gate:
                bad.append(f"n{n} {arm}: u_rel_l2={rec['u_rel_l2']:.4e} > gate {GATE}")
        for arm in LOCKED["arms"]:
            if g["arms"][arm]["mass_drift_rel"] >= LOCKED["mass_drift_max"]:
                bad.append(f"n{n} {arm}: mass drift {g['arms'][arm]['mass_drift_rel']:.2e}")
        eq = g["equivalence"]["max_abs_fused_minus_pull_collide"]
        table.append({"grid": n, "arm": "equivalence", "u_rel_l2": eq,
                      "gate<15%": eq < LOCKED["equivalence_max"], "target<3%": True})
        if eq >= LOCKED["equivalence_max"]:
            bad.append(f"n{n}: fused != collide(stream(f)) (max|df|={eq:.2e})")
        for name, val in g["controls"].items():
            if not val > LOCKED["control_min"]:
                bad.append(f"n{n} control {name}: {val:.4e} did not fail the gate")
    ex = [g["arms"]["fused_push_pull"]["rate_excess_rel"] for g in grids]
    cvals = [g["arms"]["fused_push_pull"]["dispersion_c"] for g in grids]
    if not all(a > b for a, b in zip(ex, ex[1:])):
        bad.append(f"decay-rate excess not monotone in n: {['%.4f' % e for e in ex]}")
    if ex[-1] > LOCKED["rate_excess_finest_max"]:
        bad.append(f"finest-grid rate excess {ex[-1]:.4f} > {LOCKED['rate_excess_finest_max']}")
    if max(cvals) / min(cvals) > LOCKED["dispersion_c_spread_max"]:
        bad.append(f"dispersion coefficient spread {['%.3f' % c for c in cvals]} not constant")
    return bad, table


def main(path: str | None = None) -> int:
    p = pathlib.Path(path) if path else HERE / "result.json"
    result = json.loads(p.read_text())
    bad, table = check(result)
    print(f"{'grid':>4} {'arm':<12} {'u_rel_l2':>11} {'gate':>6} {'target':>7}")
    for row in table:
        print(f"{row['grid']:>4} {row['arm']:<12} {row['u_rel_l2']:>11.4e} "
              f"{str(row['gate<15%']):>6} {str(row['target<3%']):>7}")
    if bad:
        print("\nREFEREE: FAIL")
        for b in bad:
            print(" -", b)
        return 1
    print(f"\nREFEREE: PASS ({len(table)} rows, gates locked at {GATE:.0%}/{TARGET:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
