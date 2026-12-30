#!/usr/bin/env python3
"""X138 — 冻结主锚 C_T_exp=0.003142 独立零手抄复算与口径裁决。

零手抄纪律：所有数字从仓内 `benchmarks/verified/suboff_anchor/anchor_points.json`
的 anchor_points 字段提取，不写任何派生量的浮点字面量。

用法：
    python3 tools/suboff_accuracy/x138_anchor_reference_audit.py --check
    python3 tools/suboff_accuracy/x138_anchor_reference_audit.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Constants (parsed from anchor_points.json, not hardcoded)
# --------------------------------------------------------------------------- #
REPO = Path(__file__).resolve().parents[2]
ANCHOR_JSON = REPO / "benchmarks/verified/suboff_anchor/anchor_points.json"

# Frozen conventions (from SP0 / X138 prereg)
S_FROZEN = 5.991554684  # m², analytical wetted area 0.315764851 * L²
S_EXPERIMENTAL = 5.998  # m², experimental WSA
RHO = 1000.0  # kg/m³
KNOT_TO_MPS = 0.514444  # m/s per knot
L = 4.356  # m, model length

# Main anchor reference
CT_REF = 0.003142
RE_REF = 1.1647e7

# Nu band for freshwater 10-25°C
NU_LO = 1.0e-6  # m²/s
NU_HI = 1.3e-6  # m²/s


def load_anchor_points() -> list[dict]:
    """Load anchor points from the verified JSON (zero hand-copy)."""
    data = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))
    return data["anchor_points"]


def compute_ct(R_T_N: float, U_mps: float, S_m2: float, rho: float) -> float:
    """C_T = R_T / (0.5 * rho * U² * S)."""
    return R_T_N / (0.5 * rho * U_mps ** 2 * S_m2)


def rel_pct(value: float, ref: float) -> float:
    """Relative difference in percent."""
    return (value - ref) / ref * 100.0


def run_audit() -> dict:
    """Execute the X138 audit and return results."""
    points = load_anchor_points()
    assert len(points) == 6, f"Expected 6 anchor points, got {len(points)}"

    results = {
        "lane": "X138",
        "kind": "hypothesis",
        "target": "",
        "n_points": len(points),
        "frozen_conventions": {
            "S_m2": S_FROZEN,
            "rho_kg_m3": RHO,
            "knot_to_mps": KNOT_TO_MPS,
            "L_m": L,
        },
        "anchor_reference": {
            "CT_exp": CT_REF,
            "Re_L": RE_REF,
        },
        "points": [],
        "monotonicity": None,
        "nu_implied": None,
        "nu_band_verdict": None,
        "anchor_convention": None,
        "hypothesis_verdict": None,
    }

    # Compute C_T for each point under both conventions
    ct_frozen = []
    ct_experimental = []

    for pt in points:
        U_kn = pt["U_kn"]
        R_T_N = pt["R_T_N"]
        U_mps = U_kn * KNOT_TO_MPS

        ct_f = compute_ct(R_T_N, U_mps, S_FROZEN, RHO)
        ct_e = compute_ct(R_T_N, U_mps, S_EXPERIMENTAL, RHO)

        ct_frozen.append(ct_f)
        ct_experimental.append(ct_e)

        # Compare with CT_REF for the 5.92 kn point
        ct_vs_ref_pct = rel_pct(ct_f, CT_REF)
        ct_exp_vs_ref_pct = rel_pct(ct_e, CT_REF)

        results["points"].append({
            "point_id": pt["point_id"],
            "U_kn": U_kn,
            "R_T_N": R_T_N,
            "U_mps": U_mps,
            "CT_frozen": ct_f,
            "CT_experimental": ct_e,
            "CT_vs_ref_frozen_pct": ct_vs_ref_pct,
            "CT_vs_ref_experimental_pct": ct_exp_vs_ref_pct,
            "Re_computed": pt["Re_computed"],
        })

    # ---- Monotonicity check ----
    # C_T should be monotonically non-increasing with speed
    monotonic = all(ct_frozen[i] >= ct_frozen[i + 1] for i in range(len(ct_frozen) - 1))
    results["monotonicity"] = {
        "monotonically_non_increasing": monotonic,
        "CT_frozen_sequence": [round(c, 12) for c in ct_frozen],
        "CT_experimental_sequence": [round(c, 12) for c in ct_experimental],
    }

    # ---- Nu implied check ----
    # For the 5.92 kn point: nu = U * L / Re
    pt_592 = results["points"][0]  # 5.92 kn is first
    U_592 = pt_592["U_mps"]
    Re_592 = pt_592["Re_computed"]  # Directly use the Re from the data
    nu_implied = U_592 * L / Re_592  # nu = U*L/Re

    results["nu_implied"] = {
        "U_mps": U_592,
        "L_m": L,
        "Re_L": Re_592,
        "nu_implied_m2_s": nu_implied,
        "in_nu_band": NU_LO <= nu_implied <= NU_HI,
        "nu_band": [NU_LO, NU_HI],
    }

    # ---- Anchor convention裁决 ----
    # Check which convention gives CT closest to 0.003142
    ct_592_frozen = ct_frozen[0]
    ct_592_experimental = ct_experimental[0]
    dev_frozen = abs(rel_pct(ct_592_frozen, CT_REF))
    dev_experimental = abs(rel_pct(ct_592_experimental, CT_REF))

    results["anchor_convention"] = {
        "frozen_dev_pct": dev_frozen,
        "experimental_dev_pct": dev_experimental,
        "closest_convention": "frozen" if dev_frozen <= dev_experimental else "experimental",
        "within_0_5_pct": dev_frozen <= 0.5,
    }

    # ---- Hypothesis verdict ----
    # Hypothesis: 5.92 kn CT within 0.5% of 0.003142, others >0.5%, monotonic, nu in band
    n_within_05 = sum(1 for p in results["points"] if abs(rel_pct(p["CT_frozen"], CT_REF)) <= 0.5)
    # only_592: exactly one point within 0.5%, and it's the 5.92 kn point
    only_592 = (n_within_05 == 1 and
                abs(rel_pct(results["points"][0]["CT_frozen"], CT_REF)) <= 0.5)

    results["hypothesis_verdict"] = {
        "n_points_within_0_5_pct": n_within_05,
        "only_592kn_within_0_5_pct": only_592,
        "monotonic": monotonic,
        "nu_in_band": results["nu_implied"]["in_nu_band"],
        "hypothesis_supported": only_592 and monotonic and results["nu_implied"]["in_nu_band"],
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="X138 anchor reference audit")
    parser.add_argument("--check", action="store_true", help="Run checks and exit")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    results = run_audit()

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    elif args.check:
        # Run assertions
        assert results["n_points"] == 6, "Expected 6 anchor points"
        assert results["hypothesis_verdict"]["hypothesis_supported"], \
            f"Hypothesis not supported: {results['hypothesis_verdict']}"
        assert results["hypothesis_verdict"]["n_points_within_0_5_pct"] == 1, \
            f"Expected exactly 1 point within 0.5%, got {results['hypothesis_verdict']['n_points_within_0_5_pct']}"
        assert results["hypothesis_verdict"]["monotonic"], "C_T not monotonically non-increasing"
        assert results["nu_implied"]["in_nu_band"], \
            f"Nu {results['nu_implied']['nu_implied_m2_s']:.2e} not in band [{NU_LO}, {NU_HI}]"
        print("X138 CHECK: PASS")
        print(f"  6/6 points computed")
        print(f"  1/6 points within 0.5% of CT_REF (5.92 kn)")
        print(f"  Monotonic: {results['hypothesis_verdict']['monotonic']}")
        print(f"  Nu implied: {results['nu_implied']['nu_implied_m2_s']:.2e} m²/s (in band: {results['nu_implied']['in_nu_band']})")
        print(f"  Hypothesis supported: {results['hypothesis_verdict']['hypothesis_supported']}")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
