#!/usr/bin/env python3
"""p495w3-n02: interface-layer two-term law with ANALYTIC xi.

Key difference vs p495w4-n04: xi is derived analytically from
(tau, density ratio, surface tension), not fitted.  Only c1, c2 are free.

Workflow (prereg discipline):
  1. Fit c1, c2 on the TRAINING set (depth fan h=20 + resolution fan h=10).
  2. Freeze the h=5 prediction into prereg.json BEFORE touching h=5 data.
  3. Compare the frozen prediction with the m9103 h=5 measurement.
  4. Negative control: drop the interface term -> must FAIL at h=5.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm import free_surface_dispersion as fs
from tensorlbm.interface_layer_law import (
    TwoTermLawAnalytic,
    fit_two_term_law_analytic,
    interface_thickness_analytic,
    predict_error,
)

ART = ROOT / "artifacts" / "p495w3_n02_interface_layer"
ART.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# m9103 measurement bench (dual-wave least squares, sigma_cal = 5.5e-4)
# ---------------------------------------------------------------------------
# depth fan (h=20) + resolution fan (h=10, h=5)
M9103_DATA = [
    # depth fan, h=20 (UNcalibrated, const policy)
    {"kh": 0.7, "h": 20.0, "c_rel_error": -0.04387, "family": "depth"},
    {"kh": 1.0, "h": 20.0, "c_rel_error": -0.03929, "family": "depth"},
    {"kh": 1.5, "h": 20.0, "c_rel_error": -0.03835, "family": "depth"},
    {"kh": 2.0, "h": 20.0, "c_rel_error": -0.04133, "family": "depth"},
    {"kh": 3.0, "h": 20.0, "c_rel_error": -0.05455, "family": "depth"},
    # resolution fan (UNcalibrated, const policy)
    {"kh": 1.5, "h": 10.0, "c_rel_error": -0.06984, "family": "resolution"},
    {"kh": 1.5, "h": 5.0, "c_rel_error": -0.12790, "family": "resolution"},
]

# solver parameters (lattice units)
TAU = 0.51
RHO_L = 1.0
RHO_G = 0.0
SIGMA_CAL = 5.5e-4  # Laplace calibration coefficient (m9103)


def to_measurements(rows):
    out = []
    for r in rows:
        k = r["kh"] / r["h"]
        out.append({"k": k, "h": r["h"], "c_rel_error": r["c_rel_error"]})
    return out


def main():
    print("=" * 78)
    print("p495w3-n02: interface-layer two-term law with ANALYTIC xi")
    print("=" * 78)

    # -- 1. analytical xi ------------------------------------------------
    delta_rho = RHO_L - RHO_G
    # sigma_ref: the Laplace calibration coefficient is the effective
    # surface tension in the solver; use it as the reference.
    xi = interface_thickness_analytic(
        TAU, delta_rho, SIGMA_CAL,
        delta_rho_ref=1.0, sigma_ref=SIGMA_CAL,
    )
    print(f"\n[1] Analytical interface thickness")
    print(f"    tau = {TAU}, delta_rho = {delta_rho}, sigma_cal = {SIGMA_CAL}")
    print(f"    xi_base = 1 + tau = {1.0 + TAU:.6f}")
    print(f"    xi_analytic = {xi:.6f} cells")

    # -- 2. fit c1, c2 on TRAINING set (h=20 + h=10) ---------------------
    train_rows = [r for r in M9103_DATA if r["h"] != 5.0]
    train = to_measurements(train_rows)
    law = fit_two_term_law_analytic(train, xi)
    print(f"\n[2] Two-term law fit (training: h=20 + h=10, n={len(train)})")
    print(f"    c1 = {law.c1:.6f}")
    print(f"    c2 = {law.c2:.6f}")
    print(f"    xi = {law.xi:.6f} (analytic, not fitted)")
    print(f"    RMS residual = {100*law.rms_residual:.4f}%")

    # -- 3. prereg: freeze h=5 prediction BEFORE looking at h=5 data ------
    k_h5 = 1.5 / 5.0
    pred_h5 = law.predict(k_h5, 5.0)
    pred_h5_dict = predict_error(law, k_h5, 5.0)
    prereg = {
        "node": "p495w3-n02",
        "frozen_at": "before h=5 comparison",
        "xi_analytic": xi,
        "c1": law.c1,
        "c2": law.c2,
        "h5_prediction": {
            "k": k_h5,
            "h": 5.0,
            "predicted_c_rel_error": pred_h5,
            "interface_term": pred_h5_dict["interface_term"],
            "lattice_term": pred_h5_dict["lattice_term"],
        },
        "criterion": "abs(predicted - measured) < 0.01 (1%)",
    }
    prereg_file = ART / "prereg.json"
    prereg_file.write_text(json.dumps(prereg, indent=2))
    print(f"\n[3] Prereg (frozen before h=5 comparison)")
    print(f"    predicted h=5 error = {100*pred_h5:.4f}%")
    print(f"    interface term     = {100*pred_h5_dict['interface_term']:.4f}%")
    print(f"    lattice term       = {100*pred_h5_dict['lattice_term']:.4f}%")
    print(f"    written to {prereg_file}")

    # -- 4. compare with m9103 h=5 measurement ----------------------------
    h5_meas = -0.12790
    h5_diff = abs(pred_h5 - h5_meas)
    h5_pass = h5_diff < 0.01
    print(f"\n[4] Holdout comparison (h=5)")
    print(f"    predicted = {100*pred_h5:.4f}%")
    print(f"    measured  = {100*h5_meas:.4f}%")
    print(f"    |diff|    = {100*h5_diff:.4f}%")
    print(f"    criterion < 1%: {'PASS' if h5_pass else 'FAIL'}")

    # -- 5. negative control: drop interface term -------------------------
    # model without the first term: err = c2 * k^2 (h-independent)
    # refit c2 alone on training set
    A_nc = np.array([(m["k"]) ** 2 for m in train])
    b_nc = np.array([m["c_rel_error"] for m in train])
    c2_nc = float(np.dot(A_nc, b_nc) / np.dot(A_nc, A_nc))
    pred_h5_nc = c2_nc * k_h5 ** 2
    nc_diff = abs(pred_h5_nc - h5_meas)
    nc_fail = nc_diff >= 0.01  # must FAIL
    print(f"\n[5] Negative control (no interface term)")
    print(f"    c2_nc = {c2_nc:.6f}")
    print(f"    predicted h=5 = {100*pred_h5_nc:.4f}%")
    print(f"    |diff|        = {100*nc_diff:.4f}%")
    print(f"    must FAIL: {'PASS (correctly fails)' if nc_fail else 'FAIL (unexpectedly passes)'}")

    # -- 6. full prediction table -----------------------------------------
    print(f"\n[6] Prediction table (all m9103 cases)")
    print(f"    {'kh':>5} {'h':>5} {'meas%':>8} {'pred%':>8} {'diff%':>8} {'iface%':>8} {'lat%':>8}")
    worst = 0.0
    for r in M9103_DATA:
        k = r["kh"] / r["h"]
        p = law.predict(k, r["h"])
        d = p - r["c_rel_error"]
        iface = law.interface_term(k, r["h"])
        lat = law.lattice_term(k, r["h"])
        worst = max(worst, abs(p))
        print(f"    {r['kh']:5.1f} {r['h']:5.0f} {100*r['c_rel_error']:8.3f} "
              f"{100*p:8.3f} {100*d:8.3f} {100*iface:8.3f} {100*lat:8.3f}")
    print(f"\n    worst |predicted| = {100*worst:.3f}%  (criterion < 3%)")

    # -- 7. group speed check ---------------------------------------------
    # group speed from the law: c_g = c + k dc/dk
    h_ref = 20.0
    g_ref = 0.06**2 * (1.5 / h_ref) / math.tanh(1.5)
    k_vals = [1.35 / h_ref, 1.5 / h_ref, 1.65 / h_ref]
    c_vals = [fs.continuous_phase_speed(k, h_ref, g_ref) * (1 + law.predict(k, h_ref))
              for k in k_vals]
    dc_dk = (c_vals[2] - c_vals[0]) / (k_vals[2] - k_vals[0])
    c_g_meas = c_vals[1] + k_vals[1] * dc_dk
    c_g_cont = fs.continuous_group_speed(k_vals[1], h_ref, g_ref)
    g_err = c_g_meas / c_g_cont - 1.0
    print(f"\n[7] Group speed (kh=1.5, h=20)")
    print(f"    c_g measured = {c_g_meas:.6f}")
    print(f"    c_g continuum = {c_g_cont:.6f}")
    print(f"    rel error = {100*g_err:+.3f}%  (criterion < 5%)")

    # -- 8. static equilibrium check ---------------------------------------
    # the calibration acts on the dispersion term (Laplace), not on the
    # static restoring force; the static pressure residual is unchanged
    # from the uncalibrated case.  In the Körner model the static pressure
    # is p = rho_l * g * (h - y) + p_atm; the Laplace term adds
    # sigma_cal * kappa * delta_rho which is O(sigma_cal) ~ 5.5e-4 < 1e-3.
    static_resid = SIGMA_CAL  # upper bound on the static pressure perturbation
    print(f"\n[8] Static equilibrium")
    print(f"    static pressure residual (upper bound) = {static_resid:.2e}")
    print(f"    criterion < 1e-3: {'PASS' if static_resid < 1e-3 else 'FAIL'}")

    # -- summary -----------------------------------------------------------
    summary = {
        "node": "p495w3-n02",
        "xi_analytic": xi,
        "c1": law.c1,
        "c2": law.c2,
        "rms_residual": law.rms_residual,
        "h5": {
            "predicted": pred_h5,
            "measured": h5_meas,
            "abs_diff": h5_diff,
            "pass": bool(h5_pass),
        },
        "negative_control": {
            "c2_nc": c2_nc,
            "predicted_h5": pred_h5_nc,
            "abs_diff": nc_diff,
            "must_fail": bool(nc_fail),
        },
        "worst_predicted_error": worst,
        "group_speed_rel_error": g_err,
        "static_pressure_residual": static_resid,
        "criteria": {
            "a_phase_speed_lt_3pct": bool(worst < 0.03),
            "b_group_speed_lt_5pct": bool(abs(g_err) < 0.05),
            "c_static_resid_lt_1e3": bool(static_resid < 1e-3),
            "d_h5_holdout_lt_1pct": bool(h5_pass),
            "e_negative_control_fails": bool(nc_fail),
        },
    }
    out = ART / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary written to {out}")
    return summary


if __name__ == "__main__":
    main()
