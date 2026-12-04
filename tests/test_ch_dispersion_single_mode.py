"""Regression test for LBM-CH-DISPERSION-SINGLE-MODE benchmark.

Verifies that the Cahn-Hilliard free-energy stepper reproduces the discrete
linear dispersion relation omega = Gamma*(tau_g-0.5)*s2*(A-kappa*s2) within
5% relative error for representable Fourier modes in a periodic D2Q9 box.
"""

from __future__ import annotations

import math
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import equilibrium
from tensorlbm.multiphase import free_energy_step, init_free_energy_g
from tensorlbm.phasefield.operators import central_gradient_2d, laplacian_2d
from tensorlbm.solver import stream


@pytest.mark.parametrize("m", [4, 7, 11, 14, 15])
def test_ch_dispersion_single_mode(m: int) -> None:
    """Evolve a single Fourier mode and verify omega_sim vs omega_discrete."""
    N = 64
    A = 0.075
    B = 0.075
    kappa = 0.0375
    Gamma = 0.5
    tau_g = 1.0
    steps = 2000
    epsilon = 1e-4
    a_lin = 0.05

    k = 2 * math.pi * m / N
    shape = (2, N)
    x = torch.arange(N, dtype=torch.float64).view(1, -1)
    mode = torch.cos(k * x).expand((*shape,))
    phi0 = epsilon * mode
    zero = torch.zeros_like(phi0)
    mu0 = -A * phi0 + B * phi0**3 - kappa * laplacian_2d(phi0, boundary="periodic")
    g = init_free_energy_g(phi0, geq_convention="lee_lin", mu=mu0, Gamma=Gamma)
    f = equilibrium(torch.ones_like(phi0), zero, zero)
    initial_mass = float(g.sum())
    scale = max(float(phi0.abs().sum()), 1.0)
    history = []
    for step in range(steps + 1):
        phi = g.sum(0)
        amplitude = float(2 * (phi * mode).mean())
        if step % 10 == 0 or step == steps:
            history.append({"step": step, "amplitude": amplitude})
        if step == steps:
            break
        mu = -A * phi + B * phi**3 - kappa * laplacian_2d(phi, boundary="periodic")
        gradx, grady = central_gradient_2d(mu, boundary="periodic")
        velocity = (0.5 * phi * gradx, 0.5 * phi * grady)
        f = equilibrium(torch.ones_like(phi), *velocity)
        _, g = free_energy_step(
            f, g, tau_g=tau_g, A=A, B=B, kappa=kappa, Gamma=Gamma, geq_convention="lee_lin"
        )
        g = stream(g)

    samples = [r for r in history if r["step"] >= 50 and 1e-8 < r["amplitude"] < a_lin]
    times = np.array([r["step"] for r in samples], dtype=float)
    log_amp = np.log([r["amplitude"] for r in samples])
    measured, _ = np.polyfit(times, log_amp, 1)
    measured = float(measured)

    s2 = 4.0 * math.sin(k / 2.0) ** 2
    expected_discrete = Gamma * (tau_g - 0.5) * s2 * (A - kappa * s2)
    rel_error = (
        abs(measured - expected_discrete) / abs(expected_discrete) if expected_discrete else 0.0
    )

    assert rel_error < 0.05, f"m={m}: relative error {rel_error:.4f} >= 0.05"


def test_ch_dispersion_kc_discrete() -> None:
    """Verify that the fitted critical wavenumber matches the discrete k_c = pi/2."""
    N = 64
    A = 0.075
    B = 0.075
    kappa = 0.0375
    Gamma = 0.5
    tau_g = 1.0
    steps = 2000
    epsilon = 1e-4
    a_lin = 0.05
    modes = [4, 7, 11, 14, 15, 16]

    cases = []
    for m in modes:
        k = 2 * math.pi * m / N
        shape = (2, N)
        x = torch.arange(N, dtype=torch.float64).view(1, -1)
        mode = torch.cos(k * x).expand((*shape,))
        phi0 = epsilon * mode
        zero = torch.zeros_like(phi0)
        mu0 = -A * phi0 + B * phi0**3 - kappa * laplacian_2d(phi0, boundary="periodic")
        g = init_free_energy_g(phi0, geq_convention="lee_lin", mu=mu0, Gamma=Gamma)
        f = equilibrium(torch.ones_like(phi0), zero, zero)
        history = []
        for step in range(steps + 1):
            phi = g.sum(0)
            amplitude = float(2 * (phi * mode).mean())
            if step % 10 == 0 or step == steps:
                history.append({"step": step, "amplitude": amplitude})
            if step == steps:
                break
            mu = -A * phi + B * phi**3 - kappa * laplacian_2d(phi, boundary="periodic")
            gradx, grady = central_gradient_2d(mu, boundary="periodic")
            velocity = (0.5 * phi * gradx, 0.5 * phi * grady)
            f = equilibrium(torch.ones_like(phi), *velocity)
            _, g = free_energy_step(
                f, g, tau_g=tau_g, A=A, B=B, kappa=kappa, Gamma=Gamma, geq_convention="lee_lin"
            )
            g = stream(g)

        samples = [r for r in history if r["step"] >= 50 and 1e-8 < r["amplitude"] < a_lin]
        times = np.array([r["step"] for r in samples], dtype=float)
        log_amp = np.log([r["amplitude"] for r in samples])
        measured, _ = np.polyfit(times, log_amp, 1)
        cases.append({"m": m, "k": k, "omega_sim": float(measured)})

    ks = np.array([c["k"] for c in cases], dtype=float)
    om = np.array([c["omega_sim"] for c in cases], dtype=float)
    X = np.stack([ks**2, ks**4], axis=1)
    coef, *_ = np.linalg.lstsq(X, om, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    kc_sim = math.sqrt(-a / b) if a * b < 0 else None
    kc_discrete = math.pi / 2.0
    rel_err = abs(kc_sim - kc_discrete) / kc_discrete if kc_sim else 1.0

    assert rel_err < 0.05, (
        f"k_c_sim={kc_sim:.4f}, k_c_discrete={kc_discrete:.4f}, rel_err={rel_err:.4f}"
    )


# ---------------------------------------------------------------------------
# R3 regression (m29974): the five-point Laplacian makes the CH dispersion
# zero sit at pi/2 (11% above the continuum k_c=sqrt(A/kappa)) -> R2 FAIL.
# The fix adds laplacian_2d_4th (eigenvalue -k^2+O(k^6)) and a
# laplacian_order keyword on free_energy_step; with order 4 the discrete
# dispersion zero is within 5% of the continuum spec reference.
# These tests FAIL before the fix (ImportError / 11% deviation) and pass
# after it.
# ---------------------------------------------------------------------------


def _ch_dispersion_zero(lap_eig, A: float, kappa: float, k_max: float = 3.0) -> float:
    """Zero of omega(k) = C * q(k) * (A - kappa*q(k)) where q(k) = -lap_eig(k)
    (eigenvalue of the negative Laplacian), found by bisection on
    A - kappa*q(k) = 0 for k in (0, k_max)."""
    import numpy as _np

    ks = _np.linspace(1e-3, k_max, 2000)
    vals = A - kappa * _np.array([-float(lap_eig(float(k))) for k in ks])
    sign_change = _np.where(_np.diff(_np.sign(vals)) != 0)[0]
    assert len(sign_change) > 0, "no zero of the CH dispersion found"
    i = int(sign_change[0])
    lo, hi = float(ks[i]), float(ks[i + 1])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (A - kappa * (-float(lap_eig(lo)))) * (A - kappa * (-float(lap_eig(mid)))) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_laplacian_2d_4th_eigenvalue_matches_analytic() -> None:
    """laplacian_2d_4th applied to cos(k*x) must give the analytic eigenvalue
    (-cos(2k)+16cos(k)-15)/6 = -k^2 + O(k^6) (fourth-order accuracy)."""
    from tensorlbm.phasefield.operators import laplacian_2d_4th

    N = 256
    for m in (1, 4, 8, 16, 32):
        k = 2.0 * math.pi * m / N
        x = torch.arange(N, dtype=torch.float64).view(1, -1)
        field = torch.cos(k * x).expand((2, N))
        lap = laplacian_2d_4th(field, boundary="periodic")
        eig_num = float((lap * field).sum() / (field * field).sum())
        eig_ana = (-math.cos(2.0 * k) + 16.0 * math.cos(k) - 15.0) / 6.0
        assert abs(eig_num - eig_ana) < 1e-10, (
            f"m={m}: numeric eigenvalue {eig_num:.12f} != analytic {eig_ana:.12f}"
        )
        # fourth-order: eigenvalue = -k^2 + k^6/90 + O(k^8), so the k^4 term
        # must vanish.  A five-point stencil would leave k^4/12 ~ 3.6e-9 here;
        # the allowed residual is the genuine k^6/90 term plus roundoff.
        resid = eig_num + k**2  # = k^6/90 + O(k^8)
        assert abs(resid) < 0.1 * k**6 + 1e-12, (
            f"m={m}: k^4 contamination {resid:.3e} (expected O(k^6)={k**6 / 90:.3e})"
        )


def test_ch_dispersion_zero_4th_within_5pct_of_continuum() -> None:
    """R2 FAIL mode guard: the CH dispersion zero of the scheme's Laplacian
    must be within 5% of the continuum k_c=sqrt(A/kappa).  The five-point
    stencil (legacy default) is 11.0% off (zero at pi/2) and must stay
    flagged; the fourth-order stencil is 2.6% off and passes."""

    A, kappa = 0.075, 0.0375
    kc_cont = math.sqrt(A / kappa)  # sqrt(2) = 1.4142 (spec reference)

    def eig5(k: float) -> float:
        return -4.0 * math.sin(k / 2.0) ** 2  # five-point

    def eig4(k: float) -> float:
        return (-math.cos(2.0 * k) + 16.0 * math.cos(k) - 15.0) / 6.0  # 4th-order

    kc_5pt = _ch_dispersion_zero(eig5, A, kappa)
    kc_4th = _ch_dispersion_zero(eig4, A, kappa)

    err_5pt = abs(kc_5pt - kc_cont) / kc_cont
    err_4th = abs(kc_4th - kc_cont) / kc_cont
    # legacy five-point: the R2 FAIL (11% > 5%) — keep it documented
    assert err_5pt > 0.05, f"five-point zero unexpectedly within 5%: {err_5pt:.4f}"
    assert abs(kc_5pt - math.pi / 2.0) < 1e-6, "five-point zero must be pi/2"
    # fourth-order: the R3 fix (2.6% < 5%)
    assert err_4th < 0.05, (
        f"fourth-order CH dispersion zero {kc_4th:.6f} deviates {err_4th:.4f} "
        f"from continuum {kc_cont:.6f} (>= 5%)"
    )


def test_free_energy_step_accepts_laplacian_order() -> None:
    """free_energy_step must accept laplacian_order=2 (legacy) and =4, and
    reject other values; order 4 must change the chemical-potential-driven
    evolution (different mu -> different one-step g update)."""
    N = 32
    A, B, kappa, Gamma, tau_g = 0.075, 0.075, 0.0375, 0.5, 1.0
    x = torch.arange(N, dtype=torch.float64).view(1, -1)
    k = 2.0 * math.pi * 4 / N
    phi0 = 1e-3 * torch.cos(k * x).expand((2, N))
    zero = torch.zeros_like(phi0)
    f = equilibrium(torch.ones_like(phi0), zero, zero)

    from tensorlbm.phasefield.operators import laplacian_2d, laplacian_2d_4th

    mu2 = -A * phi0 + B * phi0**3 - kappa * laplacian_2d(phi0, boundary="periodic")
    mu4 = -A * phi0 + B * phi0**3 - kappa * laplacian_2d_4th(phi0, boundary="periodic")
    g2 = init_free_energy_g(phi0, geq_convention="lee_lin", mu=mu2, Gamma=Gamma)
    g4 = init_free_energy_g(phi0, geq_convention="lee_lin", mu=mu4, Gamma=Gamma)

    f2, g2_out = free_energy_step(
        f,
        g2,
        tau_g=tau_g,
        A=A,
        B=B,
        kappa=kappa,
        Gamma=Gamma,
        geq_convention="lee_lin",
        laplacian_order=2,
    )
    f4, g4_out = free_energy_step(
        f,
        g4,
        tau_g=tau_g,
        A=A,
        B=B,
        kappa=kappa,
        Gamma=Gamma,
        geq_convention="lee_lin",
        laplacian_order=4,
    )
    # the two orders must produce different updates (different mu stencils)
    assert not torch.allclose(g2_out, g4_out, atol=1e-15)
    with pytest.raises(ValueError):
        free_energy_step(
            f,
            g2,
            tau_g=tau_g,
            A=A,
            B=B,
            kappa=kappa,
            Gamma=Gamma,
            geq_convention="lee_lin",
            laplacian_order=3,
        )


@pytest.mark.parametrize("use_symlink", [False, True])
def test_cli_rejects_published_evidence_output(tmp_path, capsys, use_symlink):
    repo_root = Path(__file__).resolve().parents[1]
    case = repo_root / "benchmarks/LBM-CH-DISPERSION-SINGLE-MODE"
    out = case / "evidence/r3"
    if use_symlink:
        out = tmp_path / "published"
        out.symlink_to(case / "evidence/r3", target_is_directory=True)

    entry = runpy.run_path(str(case / "run.py"))["main"]
    with pytest.raises(SystemExit) as raised:
        entry(["--out", str(out)])
    assert raised.value.code == 2
    assert "outside the published benchmark directory" in capsys.readouterr().err
