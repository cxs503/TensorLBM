"""Pressure-evolution phase normal: exact zero and periodic chain AD."""

import math

import pytest
import torch

from tensorlbm.phasefield import pf_pressure_evolution as M


@pytest.mark.parametrize("cutoff", [0.0, 1e-3, 1e-2])
@pytest.mark.parametrize("xy", [(0.0, 0.0), (1e-5, 2e-5), (1e-3, 0.0), (0.02, -0.03)])
def test_normal_forward_parity_and_branch_vjp(cutoff, xy):
    g = torch.tensor(xy, dtype=torch.float64, requires_grad=True)
    v = torch.tensor([0.7, -0.4], dtype=g.dtype)
    r = g.square().sum().sqrt()
    old = g / torch.where(r > cutoff, r, torch.ones_like(r))
    new = torch.stack(M._phase_normal_from_gradient(tuple(g), cutoff))
    assert torch.equal(old, new)
    got = torch.autograd.grad(new @ v, g)[0]
    r0 = math.hypot(*xy)
    expected = (
        v if r0 <= cutoff else v / r0 - g.detach() * (g.detach() @ v) / r0**3
    )
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
    # At the switching surface this is the branch convention, not classical AD.


@pytest.mark.parametrize("cutoff", [1e-3, 1e-2])
def test_periodic_five_step_zero_phase_directional_ad(cutoff):
    # Equal densities, zero tension and no forcing give an exactly decoupled
    # zero-velocity fluid. Start from prescribed phase populations so the
    # initializer's historical zero-cutoff semantics are not conflated.
    axis = torch.arange(8, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    v = torch.sin(2 * math.pi * x / 8) + 0.2 * torch.cos(2 * math.pi * y / 8)

    def evolve(phi):
        sol = M.PFPressureEvolution(
            shape=(8, 8), rho_h=1.0, rho_l=1.0, sigma=0.0, min_gradient=cutoff
        )
        sol.h = sol.st.W.view(9, 1, 1) * phi
        for _ in range(5):
            sol.step()
        return sol.phi

    phi = torch.zeros_like(v, requires_grad=True)
    out = evolve(phi)
    assert torch.equal(out, torch.zeros_like(out))
    grad = torch.autograd.grad((out * v).sum(), phi)[0]
    assert torch.isfinite(grad).all()
    eps = 1e-7
    with torch.no_grad():
        plus = evolve(phi + eps * v)
        minus = evolve(phi - eps * v)
        fd = ((plus - minus) * v).sum() / (2 * eps)
        assert abs(float(plus.sum() - (phi + eps * v).sum())) < 1e-12
        assert abs(float(minus.sum() - (phi - eps * v).sum())) < 1e-12
    torch.testing.assert_close((grad * v).sum(), fd, rtol=1e-7, atol=1e-10)


def _phase_fourier_matrix(kx, ky, width):
    # Independent tensor-product lattice; no production stencil or collision calls.
    c = torch.tensor(
        [
            (0, 0),
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (1, 1),
            (-1, 1),
            (-1, -1),
            (1, -1),
        ],
        dtype=torch.float64,
    )
    w = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=c.dtype)
    k = torch.tensor([kx, ky], dtype=c.dtype)
    g = torch.tensor(
        [
            math.sin(kx) * (2 + math.cos(ky)) / 3,
            math.sin(ky) * (2 + math.cos(kx)) / 3,
        ],
        dtype=c.dtype,
    )
    omega = 1 / (0.5 + 3 * 0.05)
    a = w * (1 + 1j * (3 * 0.05 / width) * (c @ g))
    t = torch.exp(-1j * (c @ k))[:, None] * (
        (1 - omega) * torch.eye(9, dtype=c.dtype) + omega * a[:, None]
    )
    return t, w


@pytest.mark.parametrize("width", [0.5, 1.0, 4.0])
@pytest.mark.parametrize("mode", [(1, 0), (2, 1), (8, 0), (16, 0)])
def test_periodic_nonzero_phase_twenty_step_fourier(width, mode):
    # Equal densities, zero tension, zero f: direct production step in the
    # decoupled phase limit. Nonzero mean phase and nontrivial perturbation.
    n, eps, cutoff = 32, 1e-6, 0.01
    kx, ky = (2 * math.pi * m / n for m in mode)
    axis = torch.arange(n, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angle = kx * x + ky * y
    wave = torch.cos(angle)
    t, w = _phase_fourier_matrix(kx, ky, width)
    amp = (torch.linalg.matrix_power(t, 20) @ w.to(t.dtype)).sum()
    expected = (amp * torch.exp(1j * angle)).real

    def evolve(phi):
        sol = M.PFPressureEvolution(
            shape=(n, n),
            rho_h=1.0,
            rho_l=1.0,
            sigma=0.0,
            width=width,
            mobility=0.05,
            min_gradient=cutoff,
        )
        sol.h = sol.st.W.view(9, 1, 1) * phi
        for _ in range(20):
            _, _, grad, _ = sol.kinetics()
            assert float(sum(g.square() for g in grad).sqrt().max()) < cutoff
            sol.step()
            assert abs(sol.mass() - float(phi.sum())) < 1e-9
            assert max(float(u.abs().max()) for u in sol.velocity()) < 1e-12
        return sol.phi

    with torch.no_grad():
        fd = (evolve(0.5 + eps * wave) - evolve(0.5 - eps * wave)) / (2 * eps)
    error = torch.linalg.vector_norm(fd - expected) / torch.linalg.vector_norm(expected)
    assert float(error) < 1e-6
    if width == 0.5 and mode == (2, 1):
        assert float(amp.abs()) > 1.18  # Retain the physical instability counterexample.
