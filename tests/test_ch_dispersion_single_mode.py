"""Regression test for LBM-CH-DISPERSION-SINGLE-MODE benchmark.

Verifies that the Cahn-Hilliard free-energy stepper reproduces the discrete
linear dispersion relation omega = Gamma*(tau_g-0.5)*s2*(A-kappa*s2) within
5% relative error for representable Fourier modes in a periodic D2Q9 box.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import equilibrium
from tensorlbm.multiphase import free_energy_step, init_free_energy_g
from tensorlbm.solver import stream
from tensorlbm.phasefield.operators import central_gradient_2d, laplacian_2d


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
