"""Round-5 XVAL tests: **oscillating** driving of the periodic-x channel and the
solver's amplitude/phase fidelity to the exact Womersley solution.

Rounds 1-3 pinned the steady field, round 4 the impulsive start.  Both are
blind to a *frequency-dependent* defect: a steady state does not know when the
force was injected, and a single-exponential start-up only probes
``omega -> 0``.  The fifth axis is the response to ``F(t) = g cos(omega t)``:

* the analytic solution itself -- quasi-steady limit equals the Poiseuille
  parabola, agreement with an *independent* RK4 shooting solve of the complex
  boundary-value problem, no-slip walls, start from rest, PDE residual,
  convergence of the start-up series onto the steady-periodic particular
  solution, and the harmonic fit that extracts amplitude/phase;
* the solver -- amplitude, phase, spurious mean flow and mass under an
  oscillating drive, plus the requirement that the error *shrinks* with
  resolution (the coarse, under-resolved Stokes layer is not allowed to pass).

The analytic functions are NumPy-only, so this file also protects the module's
claim to run on the loong64 nodes without torch.
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorlbm.periodic_channel_dpdx import (
    DpdxChannel,
    FORCE_GUO_HALF_FROZEN,
    FORCE_SPLIT_GUO,
    WALL_HALFWAY_BB,
    WALL_REGULARISED,
    fit_harmonic,
    poiseuille_analytic,
    womersley_steady,
    womersley_transient,
)

TAU = 0.5375
NU = (TAU - 0.5) / 3.0
U_TARGET = 0.01
GATE = 0.03


def geom(h: float, wall: str) -> int:
    return int(round(h)) + 1 if wall == WALL_REGULARISED else int(round(h)) + 2


def drive(h: float, wo: float) -> tuple[float, float]:
    """``(omega, g)`` for a Womersley number ``wo`` at wall distance ``h``."""
    omega = NU * (wo / h) ** 2
    return omega, 8.0 * NU * U_TARGET / h ** 2


# ---------------------------------------------------------------------------
# the analytic solution
# ---------------------------------------------------------------------------
def test_quasi_steady_limit_is_the_poiseuille_parabola():
    """``omega -> 0``: the oscillatory response must collapse onto ``u_inf``.

    This is the identity that the naive ``1 - cosh/cosh`` form loses to
    cancellation; the ``expm1`` form keeps it to 1e-9 over 8 decades of
    ``omega``.
    """
    ny = 33
    _, u_inf, _, _ = poiseuille_analytic(ny, NU, 1.0, wall=WALL_REGULARISED)
    rel = {}
    for omega in (1e-6, 1e-7, 1e-8, 1e-9):
        _, u, _, _ = womersley_steady(ny, NU, 1.0, omega, wall=WALL_REGULARISED)
        rel[omega] = np.max(np.abs(np.real(u) - u_inf)) / np.max(np.abs(u_inf))
    for omega in (1e-7, 1e-8, 1e-9):
        assert rel[omega] < 1e-6, (omega, rel[omega])
    # and the approach is quadratic in omega (the O(omega^2) correction of the
    # real part), which is the quantitative form of "quasi-steady limit"
    assert 90.0 < rel[1e-7] / rel[1e-8] < 110.0, rel


def test_steady_periodic_amplitude_matches_independent_bvp_solve():
    """Independent check: RK4 shooting on ``U'' = (i omega U - g)/nu``.

    The closed form is derived from the same ODE, so this is only a check of
    the algebra -- but it is exactly the algebra that the ``expm1`` rewrite and
    the sign conventions could break.
    """
    ny = 33
    h = float(ny - 1)
    omega = 2e-3
    g = 1e-3
    _, U, _, _ = womersley_steady(ny, NU, g, omega, wall=WALL_REGULARISED)

    def integrate(z: complex, n: int = 60000) -> complex:
        dy = h / n
        u, du = 0j, z
        for _ in range(n):
            k1u, k1d = du, (1j * omega * u - g) / NU
            k2u = du + 0.5 * dy * k1d
            k2d = (1j * omega * (u + 0.5 * dy * k1u) - g) / NU
            k3u = du + 0.5 * dy * k2d
            k3d = (1j * omega * (u + 0.5 * dy * k2u) - g) / NU
            k4u = du + dy * k3d
            k4d = (1j * omega * (u + dy * k3u) - g) / NU
            u = u + dy / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u)
            du = du + dy / 6.0 * (k1d + 2 * k2d + 2 * k3d + k4d)
        return u

    b = integrate(0j)
    ab = integrate(1.0)
    z = -b / (ab - b)
    # integrate once more, sampling at the lattice rows
    dy = h / 60000
    u, du = 0j, z
    vals = []
    for i in range(60000):
        k1u, k1d = du, (1j * omega * u - g) / NU
        k2u = du + 0.5 * dy * k1d
        k2d = (1j * omega * (u + 0.5 * dy * k1u) - g) / NU
        k3u = du + 0.5 * dy * k2d
        k3d = (1j * omega * (u + 0.5 * dy * k2u) - g) / NU
        k4u = du + dy * k3d
        k4d = (1j * omega * (u + dy * k3u) - g) / NU
        u = u + dy / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u)
        du = du + dy / 6.0 * (k1d + 2 * k2d + 2 * k3d + k4d)
        if (i + 1) % (60000 // int(h)) == 0:
            vals.append(u)
    ref = np.array(vals[: len(U)])
    rel = np.max(np.abs(U - ref)) / np.max(np.abs(U))
    assert rel < 1e-4, rel


def test_wall_no_slip_is_exact():
    """``U(s = 0) = U(s = 1) = 0`` exactly, and no lattice row ever sits there.

    The lattice rows are one cell away from the wall whatever ``ny`` is (so the
    first-row value is grid independent and *not* a no-slip check); the closure
    is instead evaluated at the wall itself through ``s_eval``.
    """
    s_eval = np.array([0.0, 1.0, 0.25, 0.5])
    _, U, _, h = womersley_steady(33, NU, 1e-3, 2e-3, wall=WALL_REGULARISED, s_eval=s_eval)
    scale = np.max(np.abs(U))
    assert abs(U[0]) < 1e-14 * scale
    assert abs(U[1]) < 1e-14 * scale
    assert abs(U[2]) > 0.0
    # the fluid rows are the same field sampled at s = 1/H .. 1 - 1/H
    _, U_rows, _, hh = womersley_steady(33, NU, 1e-3, 2e-3, wall=WALL_REGULARISED)
    _, U_check, _, _ = womersley_steady(
        33, NU, 1e-3, 2e-3, wall=WALL_REGULARISED,
        s_eval=np.arange(1, 32, dtype=float) / hh)
    assert np.max(np.abs(U_rows - U_check)) < 1e-14 * scale


def test_transient_starts_from_rest():
    ny = 33
    _, u, _, _, modes = womersley_transient(ny, NU, 1e-3, 2e-3, 0.0, wall=WALL_REGULARISED)
    assert modes == 0
    assert np.all(u == 0.0)
    with pytest.raises(ValueError):
        womersley_transient(ny, NU, 1e-3, 2e-3, -1.0, wall=WALL_REGULARISED)


def test_transient_initial_acceleration_is_the_force():
    """``u ~ g t`` for ``t -> 0`` (the viscous term is second order there)."""
    ny = 33
    g, omega = 1e-3, 2e-3
    t = 0.5
    _, u, _, _, _ = womersley_transient(ny, NU, g, omega, t, wall=WALL_REGULARISED)
    assert np.max(np.abs(u - g * t)) / (g * t) < 2e-3


def test_transient_satisfies_the_momentum_equation():
    ny = 65
    h = float(ny - 1)
    g, omega = 1e-3, 2e-3
    t, dt = 300.0, 0.5
    _, um, _, _, _ = womersley_transient(ny, NU, g, omega, t - dt, wall=WALL_REGULARISED)
    _, u0, _, _, _ = womersley_transient(ny, NU, g, omega, t, wall=WALL_REGULARISED)
    _, up, _, _, _ = womersley_transient(ny, NU, g, omega, t + dt, wall=WALL_REGULARISED)
    dudt = (up - um) / (2 * dt)
    d2 = np.zeros_like(u0)
    dy = h * (1.0 / h)                      # lattice spacing in y
    d2[1:-1] = (u0[2:] - 2.0 * u0[1:-1] + u0[:-2]) / dy ** 2
    resid = dudt[1:-1] - (g * np.cos(omega * t) + NU * d2[1:-1])
    assert np.max(np.abs(resid)) / np.max(np.abs(u0)) < 1e-3


def test_transient_converges_onto_the_steady_periodic_solution():
    """After ~20 e-folding times only the particular solution is left."""
    ny = 65
    h = float(ny - 1)
    g, omega = 1e-3, 2e-3
    t = 20.0 * h * h / (NU * np.pi ** 2)
    _, u, _, _, _ = womersley_transient(ny, NU, g, omega, t, wall=WALL_REGULARISED)
    _, U, _, _ = womersley_steady(ny, NU, g, omega, wall=WALL_REGULARISED)
    exact = np.real(U * np.exp(1j * omega * t))
    assert np.max(np.abs(u - exact)) / np.max(np.abs(U)) < 1e-10


def test_transient_mode_count_and_truncation_control():
    """Smaller ``t`` needs more modes, and the cut is not the answer's error.

    ``A_n = O(n^-3)`` so the ``tol`` stop is safe here; the check that matters
    is that the value does not move when the mode cap is raised 40x.
    """
    ny = 33
    t = 0.05
    _, u_a, _, _, n_a = womersley_transient(ny, NU, 1e-3, 2e-3, t, wall=WALL_REGULARISED)
    _, u_b, _, _, n_b = womersley_transient(ny, NU, 1e-3, 2e-3, 1.0, wall=WALL_REGULARISED)
    assert n_a > n_b, (n_a, n_b)
    _, u_c, _, _, _ = womersley_transient(ny, NU, 1e-3, 2e-3, t, wall=WALL_REGULARISED,
                                          n_modes=40 * n_a)
    assert np.max(np.abs(u_a - u_c)) < 1e-9 * np.max(np.abs(u_a))


# ---------------------------------------------------------------------------
# the harmonic fit
# ---------------------------------------------------------------------------
def test_fit_harmonic_recovers_amplitude_phase_and_mean():
    omega, n = 2 * np.pi / 500.0, 400
    t = np.linspace(0.0, 1000.0, n)
    amp, phase, mean = 1.5e-3, np.radians(23.0), -4e-5
    u = mean + amp * np.cos(omega * t + phase)
    fit = fit_harmonic(t, u, omega)
    assert abs(fit["amplitude"] / amp - 1.0) < 1e-12
    assert abs(np.degrees(fit["phase"] - phase)) < 1e-10
    assert abs(fit["mean"] - mean) < 1e-12
    assert fit["rms_resid"] < 1e-15


def test_fit_harmonic_residual_exposes_a_start_up_transient():
    """The residual is a *diagnostic*: a decaying transient must show up there."""
    omega, n = 2 * np.pi / 500.0, 400
    t = np.linspace(0.0, 1000.0, n)
    clean = np.cos(omega * t)
    dirty = clean + 0.5 * np.exp(-t / 300.0)
    r_clean = fit_harmonic(t, clean, omega)["rms_resid"]
    r_dirty = fit_harmonic(t, dirty, omega)["rms_resid"]
    assert r_dirty > 100.0 * max(r_clean, 1e-15)


def test_fit_harmonic_rejects_a_short_window():
    with pytest.raises(ValueError):
        fit_harmonic(np.arange(3.0), np.zeros(3), 1.0)


# ---------------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------------
def _run_oscillating(h: float, wo: float, wall: str, scheme: str) -> dict:
    ny = geom(h, wall)
    hh = float(ny - 1) if wall == WALL_REGULARISED else float(ny - 2)
    omega, g = drive(hh, wo)
    per = 2.0 * np.pi / omega
    tau_d = hh * hh / (NU * np.pi ** 2)
    t_end = int(np.ceil(max(3.0 * per, per + 6.0 * tau_d)))
    w0 = t_end - int(round(per))
    stride = max(1, int(round(per)) // 64)
    ch = DpdxChannel(nx=2, ny=ny, tau=TAU, force=lambda n: g * np.cos(omega * n),
                     wall=wall, force_scheme=scheme)
    mass0 = ch.mass()
    ts, uc, prof = [], [], []
    for _ in range(t_end):
        ch.step()
        if ch.steps > w0 and ch.steps % stride == 0:
            ts.append(float(ch.steps))
            uc.append(float(ch.profile().mean()))
            prof.append(ch.profile())
    ts_a, uc_a, prof_a = np.array(ts), np.array(uc), np.array(prof)
    ex = np.array([womersley_transient(ny, NU, g, omega, float(t))[1] for t in ts_a])
    sim_fit = fit_harmonic(ts_a, uc_a, omega)
    ex_fit = fit_harmonic(ts_a, ex.mean(axis=1), omega)
    return {
        "rel_l2": float(np.linalg.norm(prof_a - ex) / np.linalg.norm(ex)),
        "amp_ratio": float(sim_fit["amplitude"] / ex_fit["amplitude"]),
        "phase_deg": float(np.degrees(sim_fit["phase"] - ex_fit["phase"])),
        "mean_err": float((sim_fit["mean"] - ex_fit["mean"]) / ex_fit["amplitude"]),
        "mass_drift": float((ch.mass() - mass0) / mass0),
        "delta_cells": float(np.sqrt(2.0 * NU / omega)),
    }


def test_callable_force_is_sampled_at_the_step_count():
    seen = []

    def f(n: int) -> float:
        seen.append(n)
        return 0.01 * np.cos(0.01 * n)

    ch = DpdxChannel(nx=2, ny=8, tau=TAU, force=f, wall=WALL_REGULARISED,
                     force_scheme=FORCE_GUO_HALF_FROZEN)
    assert ch.current_force == pytest.approx(f(0))
    ch.step()
    ch.step()
    assert ch.current_force == pytest.approx(f(2))
    assert seen[0] == 0 and seen[-1] == 2
    with pytest.raises(ValueError):
        ch.analytic()


def test_solver_matches_womersley_with_a_resolved_stokes_layer():
    """Halfway bounce-back + split Guo at ``delta = 2.3`` cells, ``H = 16``.

    Gates: profile L2 < 3 %, amplitude < 3 %, phase < 3 deg, spurious mean
    < 0.1 % of the amplitude, mass drift < 1e-9 (the round's predeclared
    numbers, see ``run_xval_r5.py``).
    """
    r = _run_oscillating(16.0, 10.0, WALL_HALFWAY_BB, FORCE_SPLIT_GUO)
    assert r["rel_l2"] < GATE, r
    assert abs(r["amp_ratio"] - 1.0) < GATE, r
    assert abs(r["phase_deg"]) < 3.0, r
    assert abs(r["mean_err"]) < 1e-3, r
    assert abs(r["mass_drift"]) < 1e-9, r


def test_solver_error_falls_when_the_stokes_layer_is_resolved():
    """Resolution is the requirement: the coarse run must be *worse*, not equal.

    Same closure and same physics, Stokes layer ``1.1`` cells (under-resolved)
    versus ``4.5`` cells (resolved).  A pass at the coarse setting would mean
    the case is not sensitive to the boundary layer at all -- which would make
    it a worthless benchmark.
    """
    coarse = _run_oscillating(16.0, 20.0, WALL_HALFWAY_BB, FORCE_SPLIT_GUO)
    fine = _run_oscillating(32.0, 20.0, WALL_HALFWAY_BB, FORCE_SPLIT_GUO)
    assert coarse["delta_cells"] < 1.5 < 2.0 < fine["delta_cells"]
    assert fine["rel_l2"] < coarse["rel_l2"], (coarse, fine)