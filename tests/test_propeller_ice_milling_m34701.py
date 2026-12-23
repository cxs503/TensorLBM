"""Tests for the m34701 fixes to the ice-milling solver.

Covers:
* (a) per-link mass bookkeeping -> mass ledger residual <= 1e-12 (C1)
* (b) interface power identity -> energy residual <= 5% (C2)
* (d) 2-D to 3-D dimensional bridge + ablation (C4)
plus regression guards for the existing behaviour.

Run:  PYTHONPATH=src pytest tests/test_propeller_ice_milling_m34701.py -q
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.ice_milling_bridge import (
    BridgeConfig,
    ablation_sweep,
    decompose,
    ice_factor,
    reynolds_factor,
    span_factor,
)
from tensorlbm.propeller_ice_milling import (
    Iso19906Ice,
    MillingConfig,
    dominant_frequency,
    energy_ledger_residual,
    fluctuation_rms,
    iso19906_milling_torque,
    mass_ledger_residual,
    physical_scaling,
    richardson_order,
    run_milling,
    torque_coefficient,
)

# ---------------------------------------------------------------------------
# small, fast case for the ledger tests
# ---------------------------------------------------------------------------


def _small_cfg(with_ice: bool = True, n: int = 32, rev: float = 0.25) -> MillingConfig:
    return MillingConfig(
        n=n,
        n_blades=2,
        blade_radius_frac=0.40,
        hub_radius_frac=0.32,
        blade_thickness_frac=0.12,
        gap_frac=0.15,
        ice_sector_width_deg=60.0,
        ice_sector_center_deg=0.0,
        wall_cells=2,
        tip_ma=0.18,
        reynolds=120.0,
        with_ice=with_ice,
        revolutions=rev,
        idle_revolutions=0.0,
    )


@pytest.fixture(scope="module")
def hist_ice() -> dict:
    return run_milling(_small_cfg(with_ice=True), collect_dissipation=True)


@pytest.fixture(scope="module")
def hist_noice() -> dict:
    return run_milling(_small_cfg(with_ice=False), collect_dissipation=True)


# ---------------------------------------------------------------------------
# (a) per-link mass bookkeeping
# ---------------------------------------------------------------------------


def test_perlink_mass_ledger_residual_below_1e_12(hist_ice):
    """C1: the per-link bookkeeping makes the mass ledger residual <= 1e-12."""
    res = mass_ledger_residual(hist_ice)
    assert res["relative"] <= 1e-12, f"mass residual {res['relative']:.3e} > 1e-12"


def test_perlink_mass_ledger_books_full_exchange(hist_ice):
    """The wall mass source is the full per-link exchange (nonzero for a
    moving blade), not just the Ladd term."""
    res = mass_ledger_residual(hist_ice)
    # a moving blade in a pressure field produces a genuine mass source
    assert res["wall_mass_source"] != 0.0
    # the shadow mass tracks the ledger exactly (self-consistency)
    assert (
        abs(
            res["mass_end_shadow"]
            - (res["mass0"] + res["added"] - res["removed"] - res["wall_mass_source"])
        )
        < 1e-6
    )


def test_mass_ledger_reports_distribution_mismatch(hist_ice):
    """The float32 distribution mismatch is reported separately (diagnostic)."""
    res = mass_ledger_residual(hist_ice)
    assert "distribution_mismatch_relative" in res
    # the distribution mismatch is the float32 representation limit, larger
    # than the bookkeeping residual but small in absolute terms
    assert res["distribution_mismatch_relative"] < 1e-3


def test_frozen_geometry_mass_still_conserved():
    """Regression: a frozen (Omega=0) geometry conserves mass to machine
    precision (the per-link exchange is zero at equilibrium).  Calls
    lbm_step directly (as the original test) to avoid the omega=0 division in
    the config's period property."""
    from tensorlbm.propeller_ice_milling import (
        GeometryCache,
        equilibrium,
        lbm_step,
    )

    cfg = _small_cfg(with_ice=True, n=24, rev=0.1)
    cfg.omega = 0.0  # frozen rotor: no moving-wall term
    cache = GeometryCache(cfg)
    labels = cache.labels(0.0).clone()
    solid = labels > 0
    rho0 = torch.ones((cfg.n, cfg.n))
    u0 = torch.zeros((cfg.n, cfg.n))
    f = equilibrium(rho0, u0, u0)
    f = torch.where(solid.unsqueeze(0), torch.zeros_like(f), f)
    m0 = float(f.sum(dtype=torch.float64).item())
    for _ in range(20):
        f, _, _ = lbm_step(f, labels, cfg, collect_dissipation=False)
    m1 = float(f.sum(dtype=torch.float64).item())
    assert abs(m1 - m0) / m0 <= 1e-10


# ---------------------------------------------------------------------------
# (b) interface power identity
# ---------------------------------------------------------------------------


def test_power_identity_matches_torque_power(hist_ice):
    """The interface power identity (sum over links) agrees with the torque
    power (-T_blade * omega) to within the half-step phase tolerance."""
    import numpy as np

    p_iface = np.asarray(hist_ice["power_iface"], float)
    p_torque = np.asarray(hist_ice["power_in"], float)
    # compare time-averaged powers (the instantaneous values have a 2-step
    # phase oscillation inherent to the Ladd scheme)
    mean_iface = float(p_iface.mean())
    mean_torque = float(p_torque.mean())
    if abs(mean_torque) > 1e-9:
        rel = abs(mean_iface - mean_torque) / abs(mean_torque)
        assert rel < 0.25, f"power identity vs torque power mismatch {rel:.2f}"


def test_energy_ledger_uses_interface_identity(hist_ice):
    """The energy ledger reports that the power comes from the interface
    identity (not the torque)."""
    el = energy_ledger_residual(hist_ice, _small_cfg(with_ice=True))
    assert el["power_source"] == "interface_identity"
    assert "int_power_in_torque" in el


def test_energy_residual_below_5pct(hist_ice):
    """C2: the energy residual (with the interface power identity) is <= 5%."""
    el = energy_ledger_residual(hist_ice, _small_cfg(with_ice=True))
    assert el["relative"] <= 0.05, f"energy residual {el['relative']:.3f} > 5%"


def test_energy_ledger_reports_both_powers(hist_noice):
    """The energy ledger reports both the interface and torque powers."""
    el = energy_ledger_residual(hist_noice, _small_cfg(with_ice=False))
    assert "int_power_in" in el and "int_power_in_torque" in el


# ---------------------------------------------------------------------------
# (d) 2-D to 3-D dimensional bridge + ablation
# ---------------------------------------------------------------------------


def test_span_factor_value():
    """The span factor is R (1 - k^3) / (3 b) with the documented geometry."""
    cfg = BridgeConfig(propeller_radius_m=1.0, hub_tip_ratio=0.32, ice_thickness_m=0.5)
    expected = 1.0 * (1.0 - 0.32**3) / (3.0 * 0.5)
    assert span_factor(cfg) == pytest.approx(expected, rel=1e-12)


def test_span_factor_scales_with_hub_tip_ratio():
    """A larger hub (smaller span) gives a smaller span factor."""
    small_hub = BridgeConfig(hub_tip_ratio=0.2)
    large_hub = BridgeConfig(hub_tip_ratio=0.5)
    assert span_factor(small_hub) > span_factor(large_hub)


def test_reynolds_factor_switchable():
    """The Re factor is switchable (1 when off) and < 1 for low lattice Re."""
    cfg = BridgeConfig()
    on = reynolds_factor(cfg)
    off = reynolds_factor(BridgeConfig(**{**cfg.to_dict(), "apply_re": False}))
    assert off == 1.0
    assert 0.0 < on < 1.0  # lattice Re << target Re


def test_ice_factor_switchable():
    """The ice factor is switchable (1 when off)."""
    cfg = BridgeConfig()
    off = ice_factor(BridgeConfig(**{**cfg.to_dict(), "apply_ice": False}))
    assert off == 1.0


def test_decompose_reconstructs_raw_ratio():
    """The decomposition reconstructs the raw ratio (product * residual)."""
    cfg = BridgeConfig()
    raw = 8.01
    d = decompose(raw, cfg)
    assert d["reconstructed"] == pytest.approx(raw, rel=1e-12)
    assert d["raw_ratio"] == pytest.approx(raw)


def test_decompose_residual_finite():
    """The residual is finite for the documented operating point."""
    cfg = BridgeConfig()
    d = decompose(8.01, cfg)
    assert math.isfinite(d["residual"])


def test_ablation_each_factor_independently_switchable():
    """C4: each factor is independently switchable (the ablation sweep turns
    each one off and the decomposition still reconstructs the raw ratio)."""
    cfg = BridgeConfig()
    sweep = ablation_sweep(8.01, cfg)
    assert set(sweep.keys()) == {"all_on", "apply_span_off", "apply_re_off", "apply_ice_off"}
    for key, d in sweep.items():
        assert d["reconstructed"] == pytest.approx(8.01, rel=1e-12)
        # turning a factor off sets it to 1
        if key == "apply_span_off":
            assert d["s_span"] == 1.0
        if key == "apply_re_off":
            assert d["s_re"] == 1.0
        if key == "apply_ice_off":
            assert d["s_ice"] == 1.0


def test_ablation_residual_changes_when_factor_off():
    """Turning a factor off changes the residual (the factor was carrying
    part of the correction)."""
    cfg = BridgeConfig()
    all_on = decompose(8.01, cfg)
    span_off = decompose(8.01, BridgeConfig(**{**cfg.to_dict(), "apply_span": False}))
    assert all_on["residual"] != pytest.approx(span_off["residual"], rel=1e-9)


# ---------------------------------------------------------------------------
# regression guards for the existing helpers
# ---------------------------------------------------------------------------


def test_torque_coefficient_unchanged():
    cfg = _small_cfg()
    ct = torque_coefficient(1.0, cfg, rho=1.0)
    assert ct == pytest.approx(1.0 / (cfg.omega**2 * cfg.blade_radius**4), rel=1e-12)


def test_richardson_order_recovers_exponent():
    # f(h) = 1 + h^2 on three grids
    h = [1.0, 0.5, 0.25]
    vals = [1.0 + hh**2 for hh in h]
    r = richardson_order(h, vals)
    assert r["p"] == pytest.approx(2.0, abs=0.05)


def test_dominant_frequency_on_synthetic():
    import numpy as np

    # 2 Hz signal, dt=0.01 (Nyquist 50 Hz) -> well resolved, no aliasing
    t = np.arange(0, 10, 0.01)
    sig = np.sin(2 * math.pi * 2.0 * t)
    d = dominant_frequency(sig.tolist(), dt=0.01)
    assert d["f_peak"] == pytest.approx(2.0, rel=0.05)


def test_fluctuation_rms_known():
    sig = [1.0, -1.0, 1.0, -1.0]
    r = fluctuation_rms(sig)
    assert r["mean"] == pytest.approx(0.0, abs=1e-12)
    assert r["rms"] == pytest.approx(1.0, rel=1e-12)


def test_iso19906_baseline_physical():
    ice = Iso19906Ice()
    out = iso19906_milling_torque(ice)
    assert out["p_G"] > 0.0
    assert out["torque"] > 0.0
    assert out["contact_force"] > 0.0


def test_physical_scaling_returns_scale():
    cfg = _small_cfg()
    out = physical_scaling(cfg)
    assert out["torque_scale"] > 0.0
    assert out["u_tip_m_per_s"] > 0.0


def test_run_milling_records_power_iface_and_mass64(hist_ice):
    """The driver records the interface power and the float64 shadow mass."""
    assert "power_iface" in hist_ice
    assert "mass64" in hist_ice
    assert len(hist_ice["power_iface"]) == len(hist_ice["step"])
    assert len(hist_ice["mass64"]) == len(hist_ice["step"])
    assert "mass64_total" in hist_ice


def test_noice_case_runs_and_ledger_closes(hist_noice):
    """The no-ice case runs and its mass ledger closes to machine precision."""
    res = mass_ledger_residual(hist_noice)
    assert res["relative"] <= 1e-12
