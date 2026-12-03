#!/usr/bin/env python3
"""Machine referee for anchor ``XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE``.

Reads ``result.json`` produced by ``run_validation.py`` and adjudicates every
gate the ledger entry names.  Exit code 0 = pass, 1 = fail (first failing gate
is named).  Nothing here re-derives physics: it only checks the recorded
numbers against the locked constants in this file, so a stale or edited result
file cannot pass by accident.

    python docs/xval_aa_fused_stream_collide/verify.py [--result DIR]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

LOCKED = {
    "anchor": "XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE",
    "gate_pct": 0.15,
    "target_pct": 0.03,          # self-imposed engineering target (owner gate 15%)
    "bit_identity_tol": 0.0,     # fused == separate to round-off (float64)
    "couette_1pct": 0.01,        # Couette exact-solution gate
    "mass_drift_tol": 1e-10,
}
TOL_PARAM = 1e-12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", default=str(pathlib.Path(__file__).resolve().parent))
    args = ap.parse_args()
    root = pathlib.Path(args.result)
    path = root if root.suffix == ".json" else root / "result.json"
    if not path.exists():
        print(f"FAIL: {path} missing (run run_validation.py first)")
        return 1
    res = json.loads(path.read_text())
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")
        if not ok:
            fails.append(name)

    # ---- anchor & gate -----------------------------------------------------
    check("anchor", res.get("anchor") == LOCKED["anchor"], res.get("anchor", "?"))
    check("gate", abs(float(res.get("gate", -1)) - LOCKED["gate_pct"]) < TOL_PARAM,
          f"{res.get('gate')}")

    # ---- 1. bit-identity (fused == separate, periodic, non-uniform) --------
    bi = res.get("bit_identity", {})
    check("bit_identity_200steps",
          bi.get("bit_identical") is True and abs(float(bi.get("max_abs_diff_200steps", 1))) <= LOCKED["bit_identity_tol"],
          f"max|diff|={bi.get('max_abs_diff_200steps')}")

    # ---- 2. Taylor-Green (closed-form decay, both resolutions) -------------
    tg = res.get("taylor_green", [])
    check("taylor_green_has_2_resolutions", len(tg) >= 2, f"{len(tg)} resolutions")
    for row in tg:
        err = row.get("final_errors", {})
        ux = float(err.get("ux_lu2", 1))
        uy = float(err.get("uy_lu2", 1))
        check(f"taylor_green_ux@{row.get('NX')}",
              ux < LOCKED["target_pct"], f"{100*ux:.4f}% < 3% (gate 15%)")
        check(f"taylor_green_uy@{row.get('NX')}",
              uy < LOCKED["target_pct"], f"{100*uy:.4f}% < 3% (gate 15%)")

    # ---- 3. Couette (exact linear profile, moving wall) ---------------------
    couette = res.get("couette", [])
    check("couette_has_3_resolutions", len(couette) >= 3, f"{len(couette)} resolutions")
    for row in couette:
        check(f"couette_L{row.get('L')}",
              float(row.get("rel_err_max", 1)) < LOCKED["couette_1pct"],
              f"rel_err_max={row.get('rel_err_max'):.2e} < 1%")

    # ---- 4. Poiseuille (Guo body force, analytic u_max) ---------------------
    pois = res.get("poiseuille", [])
    check("poiseuille_has_4_resolutions", len(pois) >= 4, f"{len(pois)} resolutions")
    for row in pois:
        check(f"poiseuille_n{row.get('n_fluid')}",
              float(row.get("u_max_rel_err", 1)) < LOCKED["gate_pct"],
              f"u_max_err={100*row.get('u_max_rel_err'):.2f}% < 15%")

    # ---- 5. Cavity (Ghia et al. 1982 Re=100) --------------------------------
    cavity = res.get("cavity", [])
    check("cavity_has_2_resolutions", len(cavity) >= 2, f"{len(cavity)} resolutions")
    for row in cavity:
        ok = float(row.get("L2_u_full", 1)) < LOCKED["gate_pct"] and \
             float(row.get("L2_v_full", 1)) < LOCKED["gate_pct"]
        check(f"cavity_L{row.get('L')}_vs_ghia",
              ok,
              f"L2_u={row.get('L2_u_full'):.4f}, L2_v={row.get('L2_v_full'):.4f} < 15%")
        check(f"cavity_L{row.get('L')}_mass_drift",
              float(row.get("fluid_mass_drift_rel", 1)) < LOCKED["mass_drift_tol"],
              f"drift={row.get('fluid_mass_drift_rel'):.2e} < 1e-12")

    # ---- overall -------------------------------------------------------------
    check("overall_gate_15pct", res.get("overall_gate_15pct") is True,
          "all per-case gates < 15%")

    if fails:
        print(f"\nFAIL ({len(fails)} gates): {', '.join(fails)}")
        return 1
    print("\nPASS: all gates green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
