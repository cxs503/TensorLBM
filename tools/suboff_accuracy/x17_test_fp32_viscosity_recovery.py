#!/usr/bin/env python3
"""Tests for the X17 fp32/fp64 viscosity-recovery probe (``x17_fp32_viscosity_recovery.py``).

Run:  PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x17_test_fp32_viscosity_recovery.py

All checks run the production collision kernel (``tensorlbm.gemm_step``) on a 1-cell uniform field;
nothing here mocks the operator.  The "pseudo counterexample" tests inject a wrong decay factor and
a wrong delta and require the analysis to flag them instead of passing them.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x17_fp32_viscosity_recovery as X  # noqa: E402

torch = pytest.importorskip("torch")

DELTA_BENCH = X.tau_from_case(1.0e5, 40.0) - 0.5  # 7.2e-5, LBM-SUBOFF-BENCH solved tau
DELTA_ANCHOR_L60 = X.tau_from_case(1.1647e7, 60.0) - 0.5  # 9.273e-7


def test_stress_mode_orthogonality():
    h = X.stress_mode_vector()
    m = X.stress_mode_moments(h)
    assert m["mass"] == pytest.approx(0.0, abs=1e-14)
    assert max(abs(v) for v in m["momentum"]) < 1e-14
    assert m["stress_xy"] == pytest.approx(1.0, abs=1e-14)
    assert m["max_abs_entry"] == pytest.approx(0.25, abs=1e-12)


def test_tau_formula_matches_case_definition():
    assert X.tau_from_case(1.0e5, 40.0) == pytest.approx(0.500072, rel=0, abs=1e-12)
    assert X.tau_from_case(1.1647e7, 60.0) - 0.5 == pytest.approx(9.272774105228976e-07, rel=1e-12)
    # c <-> delta round trip
    for delta in (7.2e-5, 1e-3, 9.273e-7):
        tau = 0.5 + delta
        c = 1.0 - 1.0 / tau
        assert X.delta_implied_by_c(c) == pytest.approx(delta, rel=1e-12)


def test_fp64_exact_recovery_moderate_tau():
    for delta in (1e-3, 7.2e-5):
        m = X.measure_viscosity_error(0.5 + delta, torch.float64, 3.0e-2, 300)
        assert m["e"] is not None
        assert abs(m["e"]) < 1e-3, (delta, m["e"])
        assert m["decision"] == "PASS_1PCT"


def test_fp64_exact_recovery_anchor_tau():
    m = X.measure_viscosity_error(0.5 + DELTA_ANCHOR_L60, torch.float64, 3.0e-2, 600)
    assert m["e"] is not None
    assert abs(m["e"]) < 1e-3, m["e"]


def test_param_rounding_matches_production_matrix():
    from tensorlbm import gemm_step as gs

    for name, re, L in (("anchor_L40", 1.1647e7, 40.0), ("anchor_L60", 1.1647e7, 60.0),
                        ("bench_res1e5_L40", 1.0e5, 40.0)):
        tau = X.tau_from_case(re, L)
        pr = X.param_rounding(tau)
        ker32 = gs.kernels(float(tau), dtype=torch.float32)
        assert float(ker32.M[0, 0]) == pr["c_fp32_cast"]
        assert abs(pr["c_fp32_cast"] - pr["c_fp64"]) <= float(np.spacing(np.float32(abs(pr["c_fp64"]))))
        assert abs(pr["e_param"]) < 0.02, (name, pr["e_param"])
    # the parameter rounding error is largest where 4*delta is smallest: anchor L=40
    assert abs(X.param_rounding(X.tau_from_case(1.1647e7, 40.0))["e_param"]) > \
        abs(X.param_rounding(X.tau_from_case(1.0e5, 40.0))["e_param"])


def test_fp32_benign_control():
    m = X.measure_viscosity_error(0.5 + 1e-3, torch.float32, 3.0e-2, 200)
    assert m["e"] is not None and abs(m["e"]) < 1e-2, m["e"]
    assert m["decision"] == "PASS_1PCT"


def test_fp32_stalls_below_ulp_floor():
    """Below the floor the fp32 stress relaxation is lost while the large-amplitude arm is fine."""
    tau = 0.5 + DELTA_BENCH
    good = X.measure_viscosity_error(tau, torch.float32, 3.0e-2, 300)
    stalled = X.measure_viscosity_error(tau, torch.float32, 1.0e-7, 300)
    assert good["e"] is not None and abs(good["e"]) < 0.02, good["e"]
    assert stalled["e"] is not None
    assert stalled["e"] < -0.5, stalled["e"]
    assert stalled["decision"] == "FAIL_STALL"
    assert abs(stalled["e"]) > abs(good["e"])
    # the fp64 arm at the same tiny amplitude is still exact
    ref = X.measure_viscosity_error(tau, torch.float64, 1.0e-7, 300)
    assert ref["e"] is not None and abs(ref["e"]) < 1e-3


def test_floor_scales_inverse_delta():
    # steps=500 (the sweep setting): the floor is a 1/delta law to within the bisection/window noise
    fl_bench = X.stall_floor(0.5 + DELTA_BENCH, steps=500, iters=9)
    fl_anchor = X.stall_floor(0.5 + DELTA_ANCHOR_L60, steps=500, iters=9)
    assert fl_bench["status"] == "bracketed" and fl_anchor["status"] == "bracketed"
    e1, e2 = fl_bench["eps_floor"], fl_anchor["eps_floor"]
    assert e2 > e1  # smaller delta -> larger floor
    ratio_eps = e2 / e1
    ratio_delta = DELTA_BENCH / DELTA_ANCHOR_L60
    assert 0.1 < ratio_eps / ratio_delta < 10.0, (ratio_eps, ratio_delta)
    # the per-step entry decrement at the floor is of order one fp32 ulp
    ulp = float(np.spacing(np.float32(0.11)))
    for eps_fl, delta in ((e1, DELTA_BENCH), (e2, DELTA_ANCHOR_L60)):
        c = eps_fl * 4.0 * delta * 0.25 / ulp
        assert 0.05 < c < 10.0, (eps_fl, delta, c)


def test_decision_thresholds():
    assert X.classify_error(0.005) == "PASS_1PCT"
    assert X.classify_error(-0.0100001) == "PASS_5PCT"
    assert X.classify_error(0.0500001) == "FAIL"
    assert X.classify_error(0.25) == "FAIL_STALL"
    assert X.classify_error(None) == "NOT_RUN"


def test_pseudo_counterexample_bad_coefficient_is_detected():
    """Inject a decay factor that is 1 % off: the fit must recover it and the gate must reject it."""
    delta = 1e-4
    tau = 0.5 + delta
    c_true = 1.0 - 1.0 / tau
    n = np.arange(0, 401)
    for factor, label in ((1.0, "PASS_1PCT"), (1.01, "NOT_PASS")):
        trace = (c_true * factor) ** n
        fit = X.fit_decay(trace, skip_frac=0.1)
        assert fit["status"] == "fitted"
        assert fit["c_eff"] == pytest.approx(c_true * factor, rel=1e-6)
        e = X.delta_implied_by_c(fit["c_eff"]) / delta - 1.0
        got = X.classify_error(e)
        assert (got == label) if label != "NOT_PASS" else (got in ("FAIL", "FAIL_STALL")), (factor, e, got)


def test_pseudo_counterexample_degenerate_traces_flagged():
    zero = np.zeros(50)
    fit = X.fit_decay(zero)
    assert fit["status"] == "zero_initial" and fit["c_eff"] is None
    vanished = np.ones(50) * 1e-3
    vanished[10:] = 0.0
    fit = X.fit_decay(vanished)
    assert fit["status"] == "vanished" and fit["c_eff"] == 0.0
    stalled = np.full(50, 1e-3)  # no relaxation at all -> c_eff = +1
    fit = X.fit_decay(stalled)
    assert fit["status"] == "fitted" and fit["c_eff"] == pytest.approx(1.0)
    assert X.classify_error(X.delta_implied_by_c(fit["c_eff"]) / 1e-6 - 1.0) == "FAIL_STALL"
    stalled_neg = np.array([(-1.0) ** n * 1e-3 for n in range(50)])  # c_eff = -1 -> nu_eff = 0
    fit = X.fit_decay(stalled_neg)
    assert fit["c_eff"] == pytest.approx(-1.0)
    e = X.delta_implied_by_c(fit["c_eff"]) / 1e-6 - 1.0
    assert e == pytest.approx(-1.0, abs=1e-9)
    assert X.classify_error(e) == "FAIL_STALL"


def test_mass_and_momentum_conserved_by_collision():
    from tensorlbm import gemm_step as gs

    tau = 0.5 + DELTA_BENCH
    h = X.stress_mode_vector()
    for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
        f = X._tensors(dtype) + torch.tensor(h, dtype=dtype).reshape(19, 1, 1, 1) * 3.0e-2
        f = f.contiguous()
        ker = gs.kernels(float(tau), dtype=dtype)
        rho0 = float(f.sum())
        c = np.asarray(gs.C, dtype=np.float64)
        mom0 = c.T @ f.to(torch.float64).numpy().reshape(19)
        for _ in range(50):
            f = gs.collide_gemm(f, ker.P, ker.M).contiguous()
        rho1 = float(f.sum())
        mom1 = c.T @ f.to(torch.float64).numpy().reshape(19)
        assert abs(rho1 - rho0) < tol, (dtype, rho1 - rho0)
        assert float(np.max(np.abs(mom1 - mom0))) < tol, (dtype, np.max(np.abs(mom1 - mom0)))


def test_full_step_deviation_amplitude_is_well_above_ulp():
    tau = X.tau_from_case(1.0e5, 40.0)
    d64 = X.shear_wave_diagnostic(tau, torch.float64, nx=8, steps=30)
    d32 = X.shear_wave_diagnostic(tau, torch.float32, nx=8, steps=30)
    assert d64["deviation_in_fp32_ulps"] > 1000.0
    assert abs(d32["max_abs_deviation_f_from_feq"] / d64["max_abs_deviation_f_from_feq"] - 1.0) < 0.01
    assert d64["max_stress_moment"] > 1e-3


def test_cli_quick_is_reproducible():
    p1 = X.run_sweep(quick=True)
    p2 = X.run_sweep(quick=True)
    assert X.payload_sha256(p1) == X.payload_sha256(p2)
    for key in ("schema", "operator", "config_table", "amplitude_ladder", "amplitude_floor_scaling",
                "full_step_shear_wave_diagnostic", "verdict"):
        assert key in p1
    assert p1["verdict"]["fp64_control_max_abs_e"] < 1e-3
    rows = p1["config_table"]
    assert len(rows) >= 3
    assert all("e_param" in r["param_rounding"] for r in rows)
    json.dumps(p1)  # serialisable
    assert math.isfinite(p1["verdict"]["fp32_worst_abs_e_at_eps3e-2_all"])
