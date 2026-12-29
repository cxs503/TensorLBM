"""Tests for the X96 von Neumann stability tool (production D3Q19 kernels)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "x96_von_neumann", Path(__file__).with_name("x96_von_neumann.py")
)
x96 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(x96)

OPS = x96.production_operators()
C = OPS["C"]
U = 0.06
SHAPE = (16, 8, 8)


def _tau(nu: float) -> float:
    return x96.tau_from_nu(nu)


# ---------------------------------------------------------------------------
# input contracts
# ---------------------------------------------------------------------------
def test_tau_from_nu_rejects_nonpositive_and_nonfinite():
    assert _tau(5.0e-4) == pytest.approx(0.5015, abs=1e-15)
    for bad in (0.0, -1.0e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            x96.tau_from_nu(bad)


def test_jacobian_rejects_bad_parameters():
    with pytest.raises(ValueError):
        x96.jacobian(OPS, "bgk", 0.5, U)
    with pytest.raises(ValueError):
        x96.jacobian(OPS, "bgk", float("nan"), U)
    with pytest.raises(ValueError):
        x96.jacobian(OPS, "bgk", 0.6, 0.6)
    with pytest.raises(ValueError):
        x96.jacobian(OPS, "bgk", 0.6, U, eps=0.0)
    with pytest.raises(ValueError):
        x96.jacobian(OPS, "bgk", 0.6, U, eps=1.0e-2)
    with pytest.raises(ValueError):
        x96.jacobian(OPS, "not_a_kernel", 0.6, U)


def test_wavevectors_rejects_degenerate_grid():
    with pytest.raises(ValueError):
        x96.wavevectors((1, 8, 8))
    wedge = x96.wavevectors(SHAPE, wedge=True)
    full = x96.wavevectors(SHAPE, wedge=False)
    assert wedge.shape == (9 * 15, 3)
    assert full.shape == (16 * 8 * 8, 3)
    assert np.allclose(wedge[0], 0.0)


def test_seeded_run_rejects_bad_inputs():
    jac = x96.jacobian(OPS, "bgk", _tau(5.0e-4), U)
    k = np.array([math.pi, 0.0, 0.0])
    lam, vec = x96.dominant_eigenvector(jac, C, k)
    with pytest.raises(ValueError):
        x96.seeded_run(OPS, "bgk", _tau(5.0e-4), U, SHAPE, k, vec, lam, steps=10)
    with pytest.raises(ValueError):
        x96.seeded_run(OPS, "bgk", _tau(5.0e-4), U, SHAPE, k, vec, lam, eps=0.0)
    with pytest.raises(ValueError):
        x96.seeded_run(OPS, "bgk", _tau(5.0e-4), U, SHAPE, k, vec, lam, fit_fraction=0.0)


def test_production_smoke_rejects_short_runs():
    with pytest.raises(ValueError):
        x96.production_smoke("bgk", 5.0e-4, steps=100)
    with pytest.raises(ValueError):
        x96.production_smoke("bgk", 5.0e-4, steps=200, sponge_width=-1)


# ---------------------------------------------------------------------------
# Jacobian correctness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel", ["bgk", "mrt"])
@pytest.mark.parametrize("nu", [1.0e-3, 5.0e-4])
def test_finite_difference_jacobian_matches_closed_form(kernel, nu):
    jac = x96.jacobian(OPS, kernel, _tau(nu), U)
    analytic = x96.analytic_jacobian(OPS, kernel, _tau(nu), U)
    assert np.max(np.abs(jac - analytic)) < 1.0e-8


@pytest.mark.parametrize("kernel", x96.KERNELS)
def test_uniform_equilibrium_is_a_fixed_point(kernel):
    f0 = x96.uniform_state(OPS, U)
    stepped = OPS["stream"](OPS["collide"](f0, kernel, _tau(5.0e-4), 0.05))
    assert float(np.max(np.abs((stepped - f0).numpy()))) < 1.0e-14


def test_bgk_ghost_factor_at_zero_wavevector():
    tau = _tau(5.0e-4)
    jac = x96.jacobian(OPS, "bgk", tau, U)
    values = np.linalg.eigvals(x96.amplification(np.zeros((1, 3)), jac, C)[0])
    moduli = np.sort(np.abs(values))[::-1]
    # four conserved modes at 1, the ghost modes at |1 - 1/tau|
    assert moduli[3] == pytest.approx(1.0, abs=1.0e-9)
    assert moduli[4] == pytest.approx(abs(1.0 - 1.0 / tau), rel=1.0e-8)


def test_wedge_spectrum_equals_full_spectrum():
    jac = x96.jacobian(OPS, "mrt", _tau(5.0e-4), U)
    result = x96.check_wedge_equivalence(jac, C, SHAPE)
    assert result["abs_difference"] < 1.0e-9


# ---------------------------------------------------------------------------
# the period-2 neutral mode
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel", x96.KERNELS)
@pytest.mark.parametrize("nu", [1.0e-3, 5.0e-4, 2.5e-4])
def test_nyquist_mode_is_neutral_and_period_two(kernel, nu):
    jac = x96.jacobian(OPS, kernel, _tau(nu), U, cs=0.05 if kernel != "bgk" else 0.0)
    mode = x96.nyquist_x_mode(jac, C)
    assert abs(mode["growth_per_step"]) < 1.0e-9
    assert abs(abs(mode["phase_rad"]) - math.pi) < 1.0e-6


@pytest.mark.parametrize("u", [0.02, 0.06, 0.1])
def test_nyquist_eigenvector_is_an_equilibrium_perturbation(u):
    tau = _tau(5.0e-4)
    jac = x96.analytic_jacobian(OPS, "bgk", tau, u)
    lam, vec = x96.dominant_eigenvector(jac, C, np.array([math.pi, 0.0, 0.0]))
    assert abs(abs(lam) - 1.0) < 1.0e-12
    jeq = x96.equilibrium_jacobian(OPS, u)
    assert np.linalg.norm(vec - jeq @ vec) < 1.0e-10 * np.linalg.norm(vec)
    even = np.abs(C[:, 0]) < 0.5
    assert np.linalg.norm(vec[even]) < 1.0e-10 * np.linalg.norm(vec)
    rho = float(np.sum(vec.real))
    jx = float(np.sum(C[:, 0] * vec.real))
    if u > 0:
        assert jx / rho == pytest.approx((1.0 + 1.5 * u * u) / (3.0 * u), rel=1.0e-9)


def test_seeded_neutral_mode_keeps_amplitude_and_alternates():
    tau = _tau(5.0e-4)
    jac = x96.jacobian(OPS, "bgk", tau, U)
    k = np.array([math.pi, 0.0, 0.0])
    lam, vec = x96.dominant_eigenvector(jac, C, k)
    run = x96.seeded_run(OPS, "bgk", tau, U, SHAPE, k, vec, lam, steps=200, eps=1.0e-6)
    assert run["read_out"] == "self_conjugate_projection"
    assert run["sign_alternation_fraction"] == 1.0
    assert abs(run["measured_rate_per_step"]) < 1.0e-6
    assert run["one_step_residual"] < 1.0e-3


def test_one_step_residual_is_linear_in_the_seed_amplitude():
    tau = _tau(5.0e-4)
    jac = x96.jacobian(OPS, "bgk", tau, U)
    k = np.array([math.pi, 0.0, 0.0])
    lam, vec = x96.dominant_eigenvector(jac, C, k)
    small = x96.seeded_run(OPS, "bgk", tau, U, SHAPE, k, vec, lam, steps=20, eps=1.0e-7)
    large = x96.seeded_run(OPS, "bgk", tau, U, SHAPE, k, vec, lam, steps=20, eps=1.0e-5)
    ratio = large["one_step_residual"] / small["one_step_residual"]
    assert 50.0 < ratio < 200.0


def test_smagorinsky_closure_does_not_damp_the_neutral_mode():
    tau = _tau(5.0e-4)
    jac = x96.jacobian(OPS, "bgk", tau, U)
    k = np.array([math.pi, 0.0, 0.0])
    lam, vec = x96.dominant_eigenvector(jac, C, k)
    plain = x96.seeded_run(OPS, "bgk", tau, U, SHAPE, k, vec, lam, steps=200, eps=1.0e-4)
    smag = x96.seeded_run(
        OPS, "bgk_smag", tau, U, SHAPE, k, vec, lam, steps=200, eps=1.0e-4, cs=0.05
    )
    assert abs(plain["measured_rate_per_step"] - smag["measured_rate_per_step"]) < 1.0e-9


# ---------------------------------------------------------------------------
# the long-wave instability of MRT and cumulant
# ---------------------------------------------------------------------------
def test_mrt_and_cumulant_are_unstable_at_the_ladder_viscosity():
    for kernel, nu in (("mrt", 5.0e-4), ("cumulant", 5.0e-4)):
        jac = x96.jacobian(OPS, kernel, _tau(nu), U, cs=0.0)
        spec = x96.spectrum(jac, C, SHAPE, wedge=True)
        assert spec["max_growth_per_step"] > 1.0e-3
        assert spec["unstable_eigenvalues"] > 0
    for kernel in ("bgk", "bgk_smag"):
        jac = x96.jacobian(OPS, kernel, _tau(5.0e-4), U, cs=0.05 if kernel == "bgk_smag" else 0.0)
        spec = x96.spectrum(jac, C, SHAPE, wedge=True)
        assert abs(spec["max_growth_per_step"]) < 1.0e-9
        assert spec["unstable_eigenvalues"] == 0


def test_mrt_and_cumulant_are_marginal_at_large_tau():
    for kernel in ("mrt", "cumulant"):
        jac = x96.jacobian(OPS, kernel, 0.6, U, cs=0.0)
        spec = x96.spectrum(jac, C, SHAPE, wedge=True)
        assert spec["unstable_eigenvalues"] == 0
        assert abs(spec["max_growth_per_step"]) < 1.0e-9


def test_seeded_run_reproduces_the_predicted_growth_rate():
    tau = _tau(5.0e-4)
    jac = x96.jacobian(OPS, "mrt", tau, U)
    spec = x96.spectrum(jac, C, SHAPE, wedge=True)
    k = np.asarray(spec["dominant_k_rad"])
    lam, vec = x96.dominant_eigenvector(jac, C, k)
    run = x96.seeded_run(OPS, "mrt", tau, U, SHAPE, k, vec, lam, steps=300, eps=1.0e-7)
    assert run["rate_rel_error"] < 1.0e-3
    assert run["measured_phase_per_step_rad"] == pytest.approx(
        run["predicted_phase_rad"], abs=1.0e-4
    )


# ---------------------------------------------------------------------------
# read-out metric and evidence checker
# ---------------------------------------------------------------------------
def test_period2_amplitude_recovers_a_known_alternation():
    series = [1.0 + 0.1 * ((-1.0) ** n) for n in range(400)]
    result = x96.period2_amplitude(series, block=100)
    assert result["blocks"][0]["relative"] == pytest.approx(0.1, rel=1.0e-9)
    assert result["mean_relative_tail"] == pytest.approx(0.1, rel=1.0e-9)
    quiet = x96.period2_amplitude([2.0] * 400, block=100)
    assert quiet["mean_relative_tail"] == pytest.approx(0.0, abs=1.0e-12)
    with pytest.raises(ValueError):
        x96.period2_amplitude([1.0] * 150, block=100)


def _write_ladder(directory: Path) -> dict:
    payload = x96.part_ladder()
    payload["ladder"] = [dict(row) for row in payload["ladder"][:2]]
    for row in payload["ladder"]:
        row["kernel"] = "bgk"
        row["nu"] = 5.0e-4
        row["jacobian_fd_vs_analytic_max_abs"] = 1.0e-10
        row["nyquist_x_mode_analytic"] = {"growth_per_step": 0.0}
        row["max_abs"] = 1.0
        row["unstable_eigenvalues"] = 0
    (directory / "X96_ladder.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_check_evidence_accepts_a_consistent_ladder_and_rejects_mutations(tmp_path):
    _write_ladder(tmp_path)
    assert x96.check_evidence(tmp_path)["ok"] is True
    path = tmp_path / "X96_ladder.json"
    good = json.loads(path.read_text(encoding="utf-8"))
    mutations = [
        ("max_abs", float("nan")),
        ("unstable_eigenvalues", 3),
        ("jacobian_fd_vs_analytic_max_abs", 1.0e-3),
    ]
    for key, value in mutations:
        bad = json.loads(json.dumps(good))
        bad["ladder"][0][key] = value
        path.write_text(json.dumps(bad), encoding="utf-8")
        verdict = x96.check_evidence(tmp_path)
        assert verdict["ok"] is False and verdict["problems"], key
    bad = json.loads(json.dumps(good))
    bad["bgk_ghost_mode_factor_nu5e-4"] = 0.5
    path.write_text(json.dumps(bad), encoding="utf-8")
    assert x96.check_evidence(tmp_path)["ok"] is False
    bad = json.loads(json.dumps(good))
    bad["wedge_equivalence"]["abs_difference"] = 1.0e-3
    path.write_text(json.dumps(bad), encoding="utf-8")
    assert x96.check_evidence(tmp_path)["ok"] is False
    bad = json.loads(json.dumps(good))
    bad["schema"] = "other"
    path.write_text(json.dumps(bad), encoding="utf-8")
    assert x96.check_evidence(tmp_path)["ok"] is False
    empty = tmp_path / "empty"
    empty.mkdir()
    assert x96.check_evidence(empty)["ok"] is False


def test_check_evidence_rejects_a_seeded_rate_mismatch(tmp_path):
    _write_ladder(tmp_path)
    row = {
        "kernel": "mrt",
        "tau": 0.5015,
        "predicted_rate_per_step": 0.0069,
        "measured_rate_per_step": 0.0050,
        "rate_abs_error": 0.0019,
        "random_seed": None,
        "one_step_residual": 1.0e-5,
    }
    (tmp_path / "X96_seeded.json").write_text(
        json.dumps({"schema": x96.SCHEMA, "seeded": [row]}), encoding="utf-8"
    )
    verdict = x96.check_evidence(tmp_path)
    assert verdict["ok"] is False
    row["rate_abs_error"] = 1.0e-9
    (tmp_path / "X96_seeded.json").write_text(
        json.dumps({"schema": x96.SCHEMA, "seeded": [row]}), encoding="utf-8"
    )
    assert x96.check_evidence(tmp_path)["ok"] is True
