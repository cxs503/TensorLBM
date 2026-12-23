"""P219-N03 — non-Newtonian power-law verification ladder (TensorLBM).

The five-rung ladder is verified end to end:

* rung 1/2 — the **full-field analytic anchor** of power-law plane-Poiseuille
  flow (``u``, ``γ̇``, ``ν``, ``τ`` and the flow-rate law) for
  ``n ∈ {0.5, 0.75, 1.0, 1.25, 1.5}``, and the D2Q9 variable-viscosity LBM
  against it (C1: L2 < 2 %, C2: Q < 2 %);
* rung 3 — Herschel–Bulkley **plug flow**: the LBM plug half-width matches
  ``r_c = τ_y/(ρa)`` (C3: < 5 %);
* rung 4 — **apparent-viscosity self-consistency**: the stress
  ``τ = ν_app·γ̇`` reconstructed from the LBM field matches the
  rheology-independent driving stress ``G|y|`` (C4: < 1 %);
* rung 5 — **grid convergence**: 2nd order in the asymptotic range
  ``[16, 32, 64]`` (C5).

All simulations are deliberately small (h ≤ 64, ≤ 20 000 steps) so the file
runs in about two minutes on one core; the production numbers live in
``benchmarks/p219_n03_nonnewtonian_verification_ladder/result.json``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

torch.set_num_threads(4)

from tensorlbm.nonnewtonian_verification_ladder import (  # noqa: E402
    POWERLAW_N_VALUES,
    apparent_viscosity_self_consistency,
    grid_convergence_order,
    powerlaw_anchor_flow_rate,
    powerlaw_anchor_mean_velocity,
    powerlaw_poiseuille_anchor,
    run_verification_ladder,
    verify_hb_plug_flow,
    verify_powerlaw_poiseuille,
)

# ---------------------------------------------------------------------------
# rung 2 — full-field analytic anchor (no LBM)
# ---------------------------------------------------------------------------


def test_powerlaw_anchor_velocity_closed_form():
    """u(y) = n/(n+1)·(G/K)^{1/n}·[H^p − |y|^p] for every n in the ladder."""
    H, G, K = 12.0, 1.0e-4, 0.05
    y = torch.linspace(-H, H, 101, dtype=torch.float64)
    for n in POWERLAW_N_VALUES:
        a = powerlaw_poiseuille_anchor(H, G, K, n, y=y)
        p = (n + 1.0) / n
        pref = n / (n + 1.0) * (G / K) ** (1.0 / n)
        u_ref = pref * (H**p - torch.clamp(y.abs(), max=H) ** p)
        assert torch.allclose(a["u"], u_ref, rtol=1e-10, atol=1e-12)
        # no-slip at the walls, u_max at the centre
        assert float(a["u"][0]) == pytest.approx(0.0, abs=1e-12)
        assert float(a["u"][50]) == pytest.approx(a["u_max"], rel=1e-10)


def test_powerlaw_anchor_shear_rate_and_stress():
    """γ̇(y) = (G|y|/K)^{1/n} and τ(y) = G|y| (rheology-independent)."""
    H, G, K = 10.0, 2.0e-4, 0.08
    y = torch.linspace(-H, H, 81, dtype=torch.float64)
    for n in POWERLAW_N_VALUES:
        a = powerlaw_poiseuille_anchor(H, G, K, n, y=y)
        s = y.abs()
        assert torch.allclose(a["gamma_dot"], (G * s / K) ** (1.0 / n), rtol=1e-10)
        assert torch.allclose(a["tau"], G * s, rtol=1e-10)
        # the wall shear rate is the closed-form value
        assert a["gamma_dot_wall"] == pytest.approx((G * H / K) ** (1.0 / n), rel=1e-10)


def test_powerlaw_anchor_viscosity():
    """ν(y) = K·γ̇^{n−1} — the Ostwald–de Waele apparent viscosity."""
    H, G, K = 8.0, 3.0e-4, 0.1
    y = torch.linspace(-H, H, 65, dtype=torch.float64)
    for n in POWERLAW_N_VALUES:
        a = powerlaw_poiseuille_anchor(H, G, K, n, y=y)
        gamma = (G * y.abs() / K) ** (1.0 / n)
        assert torch.allclose(a["nu"], K * gamma ** (n - 1.0), rtol=1e-10)
        # shear-thinning (n<1): ν is largest at the centre (y=0, index 32)
        if n < 1.0:
            assert float(a["nu"][32]) > float(a["nu"][0])
        # shear-thickening (n>1): ν is smallest at the centre
        if n > 1.0:
            assert float(a["nu"][32]) < float(a["nu"][0])


def test_powerlaw_anchor_flow_rate_closed_form():
    """Q = 2n/(2n+1)·(G/K)^{1/n}·H^{(2n+1)/n} — the anchor and the closed form agree."""
    H, G, K = 12.0, 1.0e-4, 0.05
    for n in POWERLAW_N_VALUES:
        a = powerlaw_poiseuille_anchor(H, G, K, n)
        q_closed = powerlaw_anchor_flow_rate(H, G, K, n)
        assert a["flow_rate"] == pytest.approx(q_closed, rel=1e-12)
        assert a["mean_velocity"] == pytest.approx(
            powerlaw_anchor_mean_velocity(H, G, K, n), rel=1e-12
        )
        # Newtonian limit: Q = 2/3·(G/ν)·H³
        if n == 1.0:
            assert q_closed == pytest.approx(2.0 / 3.0 * G / K * H**3, rel=1e-12)


def test_powerlaw_anchor_newtonian_limit():
    """n = 1 reduces the anchor to the Newtonian parabola u = G(H²−y²)/(2ν)."""
    H, G, nu = 10.0, 1.0e-4, 0.05
    y = torch.linspace(0.0, H, 51, dtype=torch.float64)
    a = powerlaw_poiseuille_anchor(H, G, nu, 1.0, y=y)
    u_parabola = G * (H**2 - y**2) / (2.0 * nu)
    assert torch.allclose(a["u"], u_parabola, rtol=1e-10)
    assert a["u_max"] == pytest.approx(G * H**2 / (2.0 * nu), rel=1e-10)


def test_powerlaw_anchor_validation():
    """Invalid anchor inputs are rejected instead of silently producing NaNs."""
    with pytest.raises(ValueError):
        powerlaw_poiseuille_anchor(0.0, 1e-4, 0.05, 0.7)
    with pytest.raises(ValueError):
        powerlaw_poiseuille_anchor(10.0, 0.0, 0.05, 0.7)
    with pytest.raises(ValueError):
        powerlaw_poiseuille_anchor(10.0, 1e-4, 0.0, 0.7)
    with pytest.raises(ValueError):
        powerlaw_poiseuille_anchor(10.0, 1e-4, 0.05, 0.0)
    with pytest.raises(ValueError):
        powerlaw_anchor_flow_rate(0.0, 1e-4, 0.05, 0.7)


# ---------------------------------------------------------------------------
# rung 2 — LBM vs the anchor (C1, C2)
# ---------------------------------------------------------------------------


def test_powerlaw_lbm_profile_and_flow_all_n():
    """C1/C2: LBM velocity L2 < 2 % and flow rate < 2 % for every n in the ladder."""
    r = verify_powerlaw_poiseuille(h=24, n_steps=20_000)
    assert r["worst_l2"] < 0.02, f"worst L2 = {r['worst_l2']:.3%} (gate 2%)"
    assert r["worst_flow_rate_error"] < 0.02, (
        f"worst flow-rate error = {r['worst_flow_rate_error']:.3%} (gate 2%)"
    )
    # every individual n also passes (not just the worst)
    for key, case in r["cases"].items():
        assert case["l2_vs_closed_form"] < 0.02, f"{key}: L2 = {case['l2_vs_closed_form']:.3%}"
        assert abs(case["flow_rate_relative_error"]) < 0.02, (
            f"{key}: Q err = {case['flow_rate_relative_error']:.3%}"
        )
        assert case["converged"], f"{key}: solver did not converge"
    # the Newtonian control (n = 1) is an order of magnitude tighter
    assert r["cases"]["n=1"]["l2_vs_closed_form"] < 0.005


# ---------------------------------------------------------------------------
# rung 3 — Herschel–Bulkley plug flow (C3)
# ---------------------------------------------------------------------------


def test_hb_plug_flow():
    """C3: the LBM plug half-width matches τ_y/(ρa) within 5 % and is a flat core."""
    r = verify_hb_plug_flow(h=48, n_steps=20_000)
    err = abs(r["plug_width_relative_error"])
    assert err < 0.05, f"plug width error = {err:.3%} (gate 5%)"
    # the ideal plug is where the stress crosses τ_y: r_c = τ_y/(ρa)
    assert r["r_c_ideal"] == pytest.approx(r["tau_y"] / r["accel"], rel=1e-10)

    # the reference (regularised) plug is within 1 % of the ideal — the LBM
    # error is pure discretisation, not regularisation bias
    assert abs(r["rel_ref_fit"]) < 0.01
    # the plug is a flat core: u is constant inside r_c and falls off outside
    y = r["out"]["y"]
    u = r["out"]["u"]
    r_c = r["r_c_lbm_fit"]
    core = y.abs() <= r_c * 0.5
    u_core = u[core]
    assert float((u_core - u_core.max()).abs().max()) / float(u_core.max()) < 0.05
    flank = y.abs() >= r_c * 1.2
    assert float(u[flank].min()) < float(u_core.max())


# ---------------------------------------------------------------------------
# rung 4 — apparent-viscosity self-consistency (C4)
# ---------------------------------------------------------------------------


def test_apparent_viscosity_self_consistency():
    """C4: the stress τ = ν_app·γ̇ matches G|y| within 1 % in the yielded region."""
    r = apparent_viscosity_self_consistency(h=48, n_steps=20_000)
    assert r["worst_stress_l2"] < 0.01, f"worst stress L2 = {r['worst_stress_l2']:.3%} (gate 1%)"
    for key, case in r["cases"].items():
        assert case["stress_l2"] < 0.01, f"{key}: stress L2 = {case['stress_l2']:.3%}"


# ---------------------------------------------------------------------------
# rung 5 — grid convergence (C5)
# ---------------------------------------------------------------------------


def test_grid_convergence_order():
    """C5: the power-law channel L2 error converges at ~2nd order in [16, 32, 64]."""
    r = grid_convergence_order(grids=(16, 32, 64), n=0.7, n_steps=20_000)
    assert r["fitted_order"] >= 1.8, f"fitted order = {r['fitted_order']:.2f} (gate 1.8)"
    # the two-grid Richardson pairs bracket 2nd order
    for key, order in r["observed_order_pairs"].items():
        assert order > 1.5, f"{key}: order = {order:.2f}"
    # the error decreases monotonically with the grid
    errs = [r["l2_relative"][str(h)] for h in r["grids"]]
    assert all(errs[i] > errs[i + 1] for i in range(len(errs) - 1))


# ---------------------------------------------------------------------------
# ladder verdict
# ---------------------------------------------------------------------------


def test_verification_ladder_verdict():
    """The five-rung ladder returns a machine-checked PASS with all C1–C5 gates.

    Uses a fast configuration (h = 16/48/48, [16, 32]) so the whole ladder is
    re-run in under a minute; every gate still has a comfortable margin.
    """
    r = run_verification_ladder(
        h_profile=16,
        h_plug=48,
        h_viscosity=48,
        h_convergence=(16, 32),
        n_values=(0.5,),
        n_steps=20_000,
    )
    assert r["verdict"] == "PASS"
    for key, gate in r["criteria"].items():
        assert gate["passed"], f"{key} gate failed: {gate}"
    # the summary strings carry the gate numbers (no bare assertions)
    assert "2%" in r["summary"]["C1"] and "2%" in r["summary"]["C2"]
    assert "5%" in r["summary"]["C3"] and "1%" in r["summary"]["C4"]
