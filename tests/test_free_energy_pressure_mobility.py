"""Pressure-embedded D2Q9 CH mobility (periodic zero-velocity linear regime)."""

import math

import pytest
import torch

from tensorlbm.phasefield.free_energy_pressure import (
    FreeEnergyBinaryParams,
    chemical_potential,
    equilibrium_g,
    grad_lap,
    stream,
)


@pytest.mark.parametrize("tau", [1.0, 1.5])
def test_pressure_mobility_long_wave(tau):
    p = FreeEnergyBinaryParams(A=0.1, kappa=0.2, Gamma=0.2, tau_phi=tau)
    n = 128
    k = 2 * math.pi / n
    wave = torch.cos(k * torch.arange(n, dtype=torch.float64)).repeat(4, 1)
    phi = 1e-5 * wave
    u = torch.zeros_like(phi)
    _, _, lap = grad_lap(phi)
    g = equilibrium_g(phi, u, u, chemical_potential(phi, lap, p.A, p.kappa), p.Gamma)
    mass = g.sum().item()
    amps = []
    for step in range(101):
        phi = g.sum(0)
        amps.append(((phi * wave).sum() / (wave * wave).sum()).item())
        if step == 100:
            break
        _, _, lap = grad_lap(phi)
        geq = equilibrium_g(phi, u, u, chemical_potential(phi, lap, p.A, p.kappa), p.Gamma)
        g = stream(g - (g - geq) / tau)
    rate = math.log(amps[100] / amps[40]) / 60
    measured = rate / (k * k * (p.A - p.kappa * k * k))
    assert abs(g.sum().item() - mass) < 1e-12
    assert p.mobility == pytest.approx(p.Gamma * (tau - 0.5), rel=1e-14)
    assert measured == pytest.approx(p.mobility, rel=0.005)
