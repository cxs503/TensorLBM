#!/usr/bin/env python3
"""X363 -- SUBOFF soft-geometry wetted-area (WSA) resolution dependence.

Verification-debt lane (scenario=suboff, serves pending-card: SUBOFF main-anchor
C_T deviation; moves the SP1 error-budget R08 stair-geometry row with an
absolute WSA(L) column).

X330 measured the soft/hard *ratio* of the 6-connectivity interface cell count
and showed it is resolution-dependent, but never reported the *absolute* soft
geometry WSA against the analytic bare-hull wetted area S_analytic =
5.991554684 m^2 (SP0 frozen convention, ``suboff_analytic_wetted_area``).
The main-anchor M1 denominator convention (WSA vs analytic S) is exactly the
quantity disputed by X55/X150/X274/X361, so an absolute WSA(L) table is the
missing column.

This tool is container-only (0 solver steps, 0 remote jobs).  For each
resolution L in {20, 30, 40, 60} it:

1. Builds the production soft geometry (``SuboffAdGeometry``, epsilon=0.5 lu,
   the production default) on the ``SuboffGrid.big(L)`` grid.
2. Counts the 6-connectivity interface cells (solid/band cells with >=1 fluid
   neighbour) -- the same definition X330 used, so the numbers are directly
   comparable.
3. Converts to physical WSA: ``WSA_voxel_m2 = N_if * (L_phys / L)^2`` with
   ``L_phys = 4.356 m`` (the SUBOFF hull length).
4. Computes the analytic reference ``S_analytic_m2`` from
   ``suboff_analytic_wetted_area(L) * (L_phys / L)^2`` (resolution-independent
   to quadrature error; the tool asserts the cross-L spread is < 0.1%).
5. Reports the deviation ``(WSA_voxel - S_analytic) / S_analytic * 100`` and
   the smallest L whose WSA enters the +/-1% band (or states it does not).

The hard-mask WSA is also reported for each L (same 6-connectivity definition)
so the soft/hard absolute gap is visible, not just the ratio.

Output: ``docs/suboff_accuracy/X363_wsa_resdep.json`` (zero hand-copy; every
number is recomputed here from in-repo sources).

Usage::

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x363_wsa_resdep.py --build
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x363_wsa_resdep.py --check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry  # noqa: E402
from tensorlbm.suboff_cad import suboff_analytic_wetted_area  # noqa: E402

SCHEMA = "suboff-x363-wsa-resdep/v1"
LANE = "X363"
REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "docs" / "suboff_accuracy" / "X363_wsa_resdep.json"

# Frozen reference (SP0 convention; in-repo machine source).
L_PHYS_M = 4.356  # SUBOFF hull length, m
S_ANALYTIC_M2 = 5.991554684  # SP0 frozen analytic bare-hull WSA, m^2
EPSILON_LU = 0.5  # production soft-geometry SDF temperature, lattice units
L_LIST = (20, 30, 40, 60)
BAND_PCT = 1.0  # +/-1% convergence band


def _iface_count(solid: torch.Tensor) -> int:
    """6-connectivity interface cell count: solid/band cells (solid>0.5) with
    >=1 fluid neighbour (sum of 6- neighbour fluid weights > 0).  Identical to
    the X330 definition so the numbers are directly comparable."""
    fluid = 1.0 - solid
    n = torch.zeros_like(fluid)
    for sh in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        n = n + torch.roll(fluid, shifts=sh, dims=(0, 1, 2))
    return int(((solid > 0.5) & (n > 0.0)).sum().item())


def _one_L(L: int) -> dict:
    cfg = SuboffAdConfig(
        L=float(L),
        n_steps=1,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=EPSILON_LU,
        probe_start=0,
        init="rest",
        solver="eager",
        weight_mode="sdf",
        checkpoint=False,
        wall_method="free-slip",
        device="cpu",
        dtype="float64",
    )
    grid = cfg.grid
    geom = SuboffAdGeometry(grid, None, epsilon=EPSILON_LU, device="cpu", dtype=torch.float64)
    with torch.no_grad():
        w = geom.fluid_weight(grid.nz, grid.ny, grid.nx, dtype=torch.float64).detach()
        hard = geom.hard_mask().to(dtype=torch.float64)
        solid_soft = 1.0 - w
        n_if_soft = _iface_count(solid_soft)
        n_if_hard = _iface_count(hard)
        v_soft = float(solid_soft.sum().item())
        v_hard = float(hard.sum().item())
        band = int(((w > 0.0) & (w < 1.0)).sum().item())
    dx_m = L_PHYS_M / float(L)  # physical cell size, m per lattice unit
    wsa_soft_m2 = n_if_soft * dx_m * dx_m
    wsa_hard_m2 = n_if_hard * dx_m * dx_m
    s_analytic_lu2 = suboff_analytic_wetted_area(float(L))
    s_analytic_m2 = s_analytic_lu2 * dx_m * dx_m
    dev_soft_pct = (wsa_soft_m2 - S_ANALYTIC_M2) / S_ANALYTIC_M2 * 100.0
    dev_hard_pct = (wsa_hard_m2 - S_ANALYTIC_M2) / S_ANALYTIC_M2 * 100.0
    return {
        "L": int(L),
        "nx": int(grid.nx),
        "ny": int(grid.ny),
        "nz": int(grid.nz),
        "cells_total": int(grid.nx * grid.ny * grid.nz),
        "epsilon_lu": EPSILON_LU,
        "dx_m": dx_m,
        "n_if_soft": n_if_soft,
        "n_if_hard": n_if_hard,
        "band_cells_soft": band,
        "v_soft_cells": v_soft,
        "v_hard_cells": v_hard,
        "wsa_soft_m2": wsa_soft_m2,
        "wsa_hard_m2": wsa_hard_m2,
        "s_analytic_m2_from_quadrature": s_analytic_m2,
        "dev_soft_pct_vs_S_analytic": dev_soft_pct,
        "dev_hard_pct_vs_S_analytic": dev_hard_pct,
        "in_band_soft": abs(dev_soft_pct) <= BAND_PCT,
        "in_band_hard": abs(dev_hard_pct) <= BAND_PCT,
    }


def build(receipt: Path = OUT_JSON) -> dict:
    rows = [_one_L(L) for L in L_LIST]
    # Cross-L consistency of the analytic reference (quadrature error check).
    s_vals = [r["s_analytic_m2_from_quadrature"] for r in rows]
    s_spread_pct = (max(s_vals) - min(s_vals)) / S_ANALYTIC_M2 * 100.0
    # Smallest L whose soft WSA enters the +/-1% band (or None).
    in_band_Ls = [r["L"] for r in rows if r["in_band_soft"]]
    min_L_in_band = min(in_band_Ls) if in_band_Ls else None
    out = {
        "schema": SCHEMA,
        "lane": LANE,
        "task_key": "theme-suboff-0101-2344-54",
        "scenario": "suboff",
        "serves": "pending-card (SUBOFF main-anchor C_T deviation; SP1 R08 stair-geometry row WSA column)",
        "reference": {
            "S_analytic_m2": S_ANALYTIC_M2,
            "source": "SP0 frozen convention; in-repo machine source suboff_analytic_wetted_area",
            "L_phys_m": L_PHYS_M,
            "epsilon_lu": EPSILON_LU,
            "band_pct": BAND_PCT,
            "area_convention": (
                "6-connectivity interface cell count (solid/band cells with >=1 fluid "
                "neighbour) x dx^2; identical definition to X330 for direct comparability. "
                "First-order voxel surface-area proxy; overestimates curved surfaces."
            ),
        },
        "rows": rows,
        "s_analytic_cross_L_spread_pct": s_spread_pct,
        "min_L_soft_in_band": min_L_in_band,
        "note": (
            "Container-only, 0 solver steps, 0 remote jobs.  Every number recomputed "
            "from in-repo sources (suboff_ad / suboff_cad).  The soft WSA is expected to "
            "overestimate S_analytic (staircasing) with the overestimate shrinking as L "
            "grows; the hard-mask WSA is reported for the absolute soft/hard gap."
        ),
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def check(receipt: Path = OUT_JSON) -> int:
    if not receipt.exists():
        print(f"FAIL: {receipt} missing; run --build first")
        return 1
    with receipt.open() as f:
        d = json.load(f)
    errs = []
    if d.get("schema") != SCHEMA:
        errs.append("schema mismatch")
    rows = d.get("rows", [])
    if len(rows) != len(L_LIST):
        errs.append(f"expected {len(L_LIST)} rows, got {len(rows)}")
    for r in rows:
        if r["L"] not in L_LIST:
            errs.append(f"unexpected L={r['L']}")
        # Re-derive the deviation from the stored N_if and dx_m (zero hand-copy).
        dx = r["dx_m"]
        wsa = r["n_if_soft"] * dx * dx
        if abs(wsa - r["wsa_soft_m2"]) > 1e-9:
            errs.append(f"L={r['L']}: wsa_soft_m2 inconsistent with n_if_soft*dx^2")
        dev = (wsa - S_ANALYTIC_M2) / S_ANALYTIC_M2 * 100.0
        if abs(dev - r["dev_soft_pct_vs_S_analytic"]) > 1e-6:
            errs.append(f"L={r['L']}: dev_soft_pct inconsistent")
        # Analytic reference must be resolution-independent to < 0.1%.
        if abs(r["s_analytic_m2_from_quadrature"] - S_ANALYTIC_M2) / S_ANALYTIC_M2 > 1e-3:
            errs.append(f"L={r['L']}: s_analytic_m2 drifts from frozen S by >0.1%")
    if d.get("s_analytic_cross_L_spread_pct", 99.0) > 0.1:
        errs.append("s_analytic cross-L spread > 0.1%")
    if errs:
        print("FAIL:")
        for e in errs:
            print("  -", e)
        return 1
    print(f"PASS: {len(rows)} rows, all deviations self-consistent; "
          f"min_L_soft_in_band={d.get('min_L_soft_in_band')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--receipt", type=Path, default=OUT_JSON,
                    help="Write or verify this JSON receipt (default: published X363 path).")
    args = ap.parse_args()
    if args.build:
        d = build(args.receipt)
        for r in d["rows"]:
            print(f"L={r['L']:3d}  N_if_soft={r['n_if_soft']:6d}  "
                  f"WSA_soft={r['wsa_soft_m2']:.5f} m2  dev={r['dev_soft_pct_vs_S_analytic']:+.3f}%  "
                  f"WSA_hard={r['wsa_hard_m2']:.5f} m2  dev_hard={r['dev_hard_pct_vs_S_analytic']:+.3f}%  "
                  f"in_band_soft={r['in_band_soft']}")
        print(f"s_analytic cross-L spread = {d['s_analytic_cross_L_spread_pct']:.4f}%")
        print(f"min_L_soft_in_band = {d['min_L_soft_in_band']}")
        print(f"wrote {args.receipt}")
        return 0
    if args.check:
        return check(args.receipt)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
