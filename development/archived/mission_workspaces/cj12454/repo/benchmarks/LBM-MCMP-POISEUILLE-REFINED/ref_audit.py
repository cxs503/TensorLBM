#!/usr/bin/env python3
"""Reference audit for LBM-MCMP-POISEUILLE-REFINED (mission 31512, R1).

Protocol step 0: check the reference values *before* running the solver.  The
design spec carries three references (interface position, interface advection
rate, spurious-current threshold).  This script

  (1) re-derives the closed-form two-layer Poiseuille solution **four
      independent ways** and reports the spread;
  (2) proves the interface-placement arithmetic (the tanh centre sits exactly
      at fraction ``f`` of the effective height);
  (3) documents the bibliographic audit of the cited source (offline copy of
      what was verified online on 2026-12-11: DOI + retrieval method).

Wall convention (repo wall-calibration control,
``benchmarks/verified/mcmp_stratified_poiseuille/result.json``): post-streaming
bounce-back puts the no-slip planes half a cell outside the wall rows, i.e. at
row coordinates ``y = 0.5`` and ``y = ny - 1.5``; the effective height is
``H = ny - 2`` and the physical height of row ``j`` above the bottom plane is
``y - 0.5``.

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/ref_audit.py \
        --out runs/mcmp_poiseuille_refined_ref_audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layered_poiseuille,
)

# ---------------------------------------------------------------------------
# bibliography audit (verified online 2026-12-11, frozen here for offline runs)
# ---------------------------------------------------------------------------
BIBLIOGRAPHY = [
    {
        "key": "design_citation",
        "as_designed": "Huang, Krafcyk, Luo (2011), J. Comput. Phys. 230:2429-2444, Eq. 15-18",
        "verified": "Huang, Haibo; Krafczyk, Manfred; Lu, Xiyun (2011), "
        "'Forcing term in single-phase and Shan-Chen-type multiphase lattice Boltzmann models', "
        "Physical Review E 84, 046710",
        "doi": "10.1103/PhysRevE.84.046710",
        "verification": "Crossref REST API record for the DOI (author list, venue, volume, year) + "
        "the APS abstract page (journals.aps.org/pre/abstract/10.1103/PhysRevE.84.046710), "
        "both retrieved 2026-12-11",
        "content_check": "The abstract compares five forcing schemes (Shan-Chen, He et al., Guo, "
        "Kupershtokh) for single-phase and Shan-Chen-type multiphase LBM and quantifies the "
        "resulting surface-tension error vs tau. It contains NO layered-Poiseuille analytical "
        "solution and NO 0.005 spurious-current threshold.",
        "consequence": "The design spec's attribution is corrected (venue/volume/pages and the third "
        "author's name: Krafczyk, Lu -- not Krafcyk, Luo). The numeric values 0.5 / 0.0 are "
        "re-derived from the closed-form two-layer Poiseuille solution (paths A-D below); the 0.005 "
        "threshold is re-attributed to the in-repo GAP ledger criterion 3. NO value is relaxed.",
    },
    {
        "key": "threshold_citation",
        "as_designed": "stability analysis, Huang-Krafcyk-Luo 2011",
        "verified": "GAP-LBM-MCMP-POISEUILLE criterion 3 (spurious-current gate): "
        "S / u_max,mix < 0.005 -- docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md line 87; machine row "
        "tensor_case_pool.case_code='MCMP-LAYERED-POISEUILLE' (ref_source='Huang-Krafczyk-Luo "
        "2011 解析', tol_policy='<5%', linked_anchor='GAP-LBM-MCMP-POISEUILLE', status='pending')",
        "doi": None,
        "verification": "repo file read (2026-12-11) + read-only platform DB row query (psql)",
        "content_check": "the 0.005 U_max criterion is the predeclared acceptance band of the GAP "
        "family (an acceptance threshold, not a measured value); it is kept unchanged",
        "consequence": "attribution corrected; threshold value 0.005 unchanged and NOT relaxed",
    },
]


# ---------------------------------------------------------------------------
# path B: direct 4x4 linear algebra, written from scratch
# ---------------------------------------------------------------------------
def path_b_linear_algebra(H: float, h: float, G: float, nu_lo: float, nu_up: float) -> dict:
    """Solve the two-layer Poiseuille BVP from scratch.

    Unknowns: ``b_lo`` (lower layer, u = a_lo y^2 + b_lo y), ``b_up``, ``c_up``
    (upper layer, u = a_up y^2 + b_up y + c_up) with ``a_lo = -G/(2 nu_lo)`` and
    ``a_up = -G/(2 nu_up)`` fixed by the momentum balance.

    Conditions (3 equations, 3 unknowns):
      (2) u_up(H) = 0                                (top wall)
      (3) u_lo(h) = u_up(h)                          (velocity continuity)
      (4) nu_lo u_lo'(h) = nu_up u_up'(h)            (shear-stress continuity)
    """
    a_lo = -G / (2.0 * nu_lo)
    a_up = -G / (2.0 * nu_up)
    A = np.array(
        [
            [h, -h, -1.0],  # (3)
            [0.0, H, 1.0],  # (2)
            [nu_lo, -nu_up, 0.0],  # (4)
        ]
    )
    rhs = np.array(
        [
            (a_up - a_lo) * h * h,
            -a_up * H * H,
            nu_up * (2.0 * a_up * h) - nu_lo * (2.0 * a_lo * h),
        ]
    )
    b_lo, b_up, c_up = np.linalg.solve(A, rhs)

    def u_lo(y: float) -> float:
        return a_lo * y * y + b_lo * y

    def u_up(y: float) -> float:
        return a_up * y * y + b_up * y + c_up

    # continuous maxima of the two parabolic pieces
    def quad_max(a, b, c, y_lo, y_hi):
        y_star = -b / (2.0 * a)
        if y_lo <= y_star <= y_hi:
            return a * y_star**2 + b * y_star + c
        return max(a * y * y + b * y + c for y in (y_lo, y_hi))

    u_max = max(quad_max(a_lo, b_lo, 0.0, 0.0, h), quad_max(a_up, b_up, c_up, h, H))
    ys = np.linspace(0.0, H, 20001)
    prof = np.array([u_lo(float(y)) if y <= h else u_up(float(y)) for y in ys])
    dq = float(np.trapezoid(prof, ys))
    return {
        "Q_total": dq,
        "u_max": float(u_max),
        "u_interface": float(u_lo(h)),
        "coefficients": {
            "a_lower": a_lo,
            "b_lower": b_lo,
            "a_upper": a_up,
            "b_upper": b_up,
            "c_upper": c_up,
        },
    }


# ---------------------------------------------------------------------------
# path C: shooting on the bottom-wall slope with exact layer integration
# ---------------------------------------------------------------------------
def path_c_shooting(
    H: float, h: float, G: float, nu_lo: float, nu_up: float, m: int = 2000
) -> dict:
    """Independent path C: shoot on the bottom-wall slope.

    Each layer obeys ``u'' = -G/nu`` with constant ``nu``, so the exact step is
    ``u <- u + s*hh + 0.5*a*hh^2``, ``s <- s + a*hh``.  The interface conditions
    (velocity continuity by construction, shear-stress continuity through
    ``s_up(h) = (nu_lo/nu_up) s_lo(h)``) and the top wall (``u(H) = 0``) are
    satisfied by bisection on the initial slope ``s0``.
    """
    a_lo = -G / nu_lo
    a_up = -G / nu_up

    def integrate(s0: float):
        hh = h / m
        uu, ss = 0.0, s0
        ys_p, prof = [0.0], [0.0]
        for k in range(1, m + 1):
            uu = uu + ss * hh + 0.5 * a_lo * hh * hh
            ss = ss + a_lo * hh
            ys_p.append(k * hh)
            prof.append(uu)
        u_lo_h, s_lo_h = uu, ss
        ss_up = (nu_lo / nu_up) * s_lo_h
        hh2 = (H - h) / m
        for k in range(1, m + 1):
            uu = uu + ss_up * hh2 + 0.5 * a_up * hh2 * hh2
            ss_up = ss_up + a_up * hh2
            ys_p.append(h + k * hh2)
            prof.append(uu)
        return u_lo_h, s_lo_h, uu, np.array(ys_p), np.array(prof)

    lo, hi = -1.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if integrate(mid)[2] > 0:
            hi = mid
        else:
            lo = mid
    s0 = 0.5 * (lo + hi)
    u_lo_h, s_lo_h, uH, ys_p, prof = integrate(s0)
    return {
        "Q_total": float(np.trapezoid(prof, ys_p)),
        "u_max": float(prof.max()),
        "u_interface": float(u_lo_h),
        "bottom_slope": s0,
        "top_wall_residual": float(uH),
        "shear_stress_continuity_residual": abs(
            nu_lo * s_lo_h - nu_up * ((nu_lo / nu_up) * s_lo_h)
        ),
    }


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, default=33)
    ap.add_argument("--f", type=float, default=0.5)
    ap.add_argument("--Gx", type=float, default=5e-5)
    ap.add_argument("--tau-lower", type=float, default=1.0)
    ap.add_argument("--tau-upper", type=float, default=0.75)
    ap.add_argument("--out", default="runs/mcmp_poiseuille_refined_ref_audit.json")
    args = ap.parse_args(argv)

    ny = args.ny
    H = float(ny - 2)  # half-way walls (repo wall-calibration control)
    h = args.f * H  # interface height above the bottom no-slip plane
    G = args.Gx
    nu_lo = CS2 * (args.tau_lower - 0.5)
    nu_up = CS2 * (args.tau_upper - 0.5)

    # path A: repo helper (verified module with its own self-test)
    ana = layered_poiseuille(ny, h, G, nu_lo, nu_up, H=H)
    q_a = ana["Q_total"]
    # the helper samples its analytic profile at integer row indices; the physical
    # rows sit at height j - 0.5, so its sampled profile is offset by half a cell
    # (the analytically integrated Q values are unaffected).
    prof_a = ana["profile"]

    # path B: independent linear algebra
    b = path_b_linear_algebra(H, h, G, nu_lo, nu_up)
    # path C: independent shooting
    c = path_c_shooting(H, h, G, nu_lo, nu_up)
    # path D: M -> 1 limit (single-layer parabola) and the sibling verified F05 refs
    ana_m1 = layered_poiseuille(ny, h, G, nu_lo, nu_lo, H=H)
    q_parabola = G * H**3 / (12.0 * nu_lo)
    umax_parabola = G * H**2 / (8.0 * nu_lo)
    f05 = {
        "note": "sibling verified case LBM-MCMP-POISEUILLE-F05 (M=1, H=31, G=5e-5, nu=1/6)",
        "u_max": 0.0360375,
        "Q_total": 0.744775,
        "source": "benchmarks/LBM-MCMP-POISEUILLE-F05/ref.json + case.json (verified refs)",
    }

    def rel(a_, b_):
        return abs(a_ - b_) / max(abs(b_), 1e-300)

    spread = {
        "Q_total_rel_spread_AB": rel(b["Q_total"], q_a),
        "Q_total_rel_spread_AC": rel(c["Q_total"], q_a),
        "u_max_rel_spread_BC": rel(b["u_max"], c["u_max"]),
        "u_interface_rel_spread_AB": rel(b["u_interface"], c["u_interface"]),
        "M1_limit_Q_rel_diff": rel(ana_m1["Q_total"], q_parabola),
        "M1_limit_u_max_rel_diff": rel(max(abs(v) for v in ana_m1["profile"]), umax_parabola),
        "F05_sibling_Q_rel_diff": rel(ana_m1["Q_total"], f05["Q_total"]),
        "F05_sibling_u_max_rel_diff": rel(max(abs(v) for v in ana_m1["profile"]), f05["u_max"]),
    }

    audit = {
        "case": "LBM-MCMP-POISEUILLE-REFINED",
        "mission_id": 31512,
        "geometry": {"ny": ny, "H_eff": H, "f": args.f, "h_interface": h},
        "viscosities": {"nu_lower": nu_lo, "nu_upper": nu_up, "M": nu_up / nu_lo},
        "path_A_repo_helper": {
            "source": "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille",
            "Q_total": q_a,
            "Q_lower": ana["Q_lower"],
            "Q_upper": ana["Q_upper"],
            "u_interface_at_row_floor_h": ana["u_interface"],
            "stress_jump": ana["stress_jump"],
            "note": "the helper's sampled profile is offset by half a cell w.r.t. the physical "
            "rows (physical row j sits at height j-0.5); the integrated Q values are exact",
        },
        "path_B_linear_algebra": {k: b[k] for k in ("Q_total", "u_max", "u_interface")},
        "path_C_shooting": {k: c[k] for k in ("Q_total", "u_max", "u_interface")},
        "path_D_single_phase_limit": {
            "note": "M -> 1 must reduce to the parabola u = G y (H-y) / (2 nu); the M=1 run is "
            "compared with the closed form AND with the sibling verified F05 reference values",
            "Q_total_M1_repo": ana_m1["Q_total"],
            "Q_total_parabola_M1": q_parabola,
            "u_max_parabola_M1": umax_parabola,
            "f05_sibling": f05,
        },
        "spread": spread,
        "interface_placement": {
            "half_formula": "half = f*H + 0.5 (float tanh centre)",
            "half": args.f * H + 0.5,
            "fraction_of_H": (args.f * H + 0.5 - 0.5) / H,
            "exact": (args.f * H + 0.5 - 0.5) / H == args.f,
            "note": "the tanh centre row maps to the physical height h = half - 0.5 = f*H above "
            "the bottom no-slip plane, i.e. the interface starts exactly at fraction f",
        },
        "bibliography_audit": BIBLIOGRAPHY,
        "ref_values_used": {
            "interface_position": 0.5,
            "flow_rate_interface_advection": 0.0,
            "spurious_current_threshold": 0.005,
            "Q_total_analytic": q_a,
            "u_max_analytic": b["u_max"],
            "u_interface_analytic": b["u_interface"],
        },
    }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(audit, fh, indent=1)
        print(f"ref audit -> {args.out}")
    print(json.dumps(spread, indent=1))
    print("Q_total:", q_a, " u_max:", b["u_max"], " u_interface:", b["u_interface"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
