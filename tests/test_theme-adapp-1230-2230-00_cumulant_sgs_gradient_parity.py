"""Gradient parity tests for cumulant SGS coefficients in ``differentiable_step_gemm``.

Extends T03 (differentiable GEMM gradient equivalence to MRT/cumulant) to the
cumulant SGS closure coefficients ``C_s``, ``C_w``, ``C_v``.

Acceptance (tolerances fixed here, not tuned to the run):

* forward parity of the GEMM step against the eager chain (``autograd_path.differentiable_step``
  with ``collide_cumulant_d3q19``) for each SGS coefficient: bitwise equal;
* backward parity (gradients w.r.t. populations, ``tau`` and the SGS coefficient) between the
  two chains: relative error <= 1e-6;
* AD vs centred finite differences for each SGS coefficient at two step sizes (1e-4, 1e-5):
  relative error <= 1e-6.
"""

from __future__ import annotations

import pytest
import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm, stream_

SEED = 20261230
GRID = (3, 3, 4)
STEPS = 3
TAU = 0.8
FD_STEPS = (1e-4, 1e-5)
TOL_FORWARD = 0.0  # bitwise equal
TOL_GRAD_EAGER = 1e-6
TOL_AD_FD = 1e-6

CLOSURES = (("C_s", 0.1), ("C_w", 0.5), ("C_v", 0.025))


def _state():
    nz, ny, nx = GRID
    gen = torch.Generator().manual_seed(SEED)
    rho = torch.ones(nz, ny, nx, dtype=torch.float64)
    u = 0.01 * torch.randn(3, nz, ny, nx, generator=gen, dtype=torch.float64)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    f = f + 1e-3 * torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    probe = torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    return f.detach(), probe


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def _eager_collide_cumulant(**coefficients):
    return lambda f, tau: collide_cumulant_d3q19(f, tau, **coefficients)


def _run_gemm(f, tau, **coefficients):
    x = f
    for _ in range(STEPS):
        x = differentiable_step_gemm(x, tau=tau, collision="cumulant", **coefficients)
    return x


def _run_eager(f, tau, **coefficients):
    cf = _eager_collide_cumulant(**coefficients)
    x = f
    for _ in range(STEPS):
        x = differentiable_step(x, tau, collide=cf)
    return x


def _max_rel_tensor(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-300)


# ---------------------------------------------------------------------------
# Forward parity: GEMM vs eager for each SGS coefficient
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_forward_parity_sgs_coefficient(name: str, value: float):
    """GEMM and eager cumulant with SGS coefficient produce bitwise-identical output."""
    f, _ = _state()
    got = _run_gemm(f, TAU, **{name: value})
    ref = _run_eager(f, TAU, **{name: value})
    assert torch.isfinite(got).all()
    assert torch.equal(got, ref), f"forward max_abs_diff={float((got - ref).abs().max())}"


@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_forward_parity_sgs_coefficient_tensor(name: str, value: float):
    """Same test but with the coefficient as a torch tensor (keeps autograd connection)."""
    f, _ = _state()
    got = _run_gemm(f, TAU, **{name: torch.tensor(value, dtype=torch.float64)})
    ref = _run_eager(f, TAU, **{name: value})
    assert torch.isfinite(got).all()
    assert torch.equal(got, ref), f"forward max_abs_diff={float((got - ref).abs().max())}"


# ---------------------------------------------------------------------------
# Gradient parity: GEMM vs eager for each SGS coefficient
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_gradient_parity_sgs_coefficient_f(name: str, value: float):
    """Gradient w.r.t. populations: GEMM vs eager relative error <= 1e-6."""
    f, probe = _state()
    fg = f.clone().requires_grad_(True)
    fe = f.clone().requires_grad_(True)
    (probe * _run_gemm(fg, TAU, **{name: value})).sum().backward()
    (probe * _run_eager(fe, TAU, **{name: value})).sum().backward()
    assert torch.isfinite(fg.grad).all()
    assert _max_rel_tensor(fg.grad, fe.grad) <= TOL_GRAD_EAGER


@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_gradient_parity_sgs_coefficient_tau(name: str, value: float):
    """Gradient w.r.t. tau: GEMM vs eager relative error <= 1e-6."""
    f, probe = _state()
    tg = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    te = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    (probe * _run_gemm(f, tg, **{name: value})).sum().backward()
    (probe * _run_eager(f, te, **{name: value})).sum().backward()
    assert tg.grad is not None and te.grad is not None
    assert abs(float(te.grad)) > 0.0
    assert _rel(float(tg.grad), float(te.grad)) <= TOL_GRAD_EAGER


@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_gradient_parity_sgs_coefficient_coefficient(name: str, value: float):
    """Gradient w.r.t. the SGS coefficient itself: GEMM vs eager relative error <= 1e-6."""
    f, probe = _state()
    cg = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    ce = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    (probe * _run_gemm(f, TAU, **{name: cg})).sum().backward()
    (probe * _run_eager(f, TAU, **{name: ce})).sum().backward()
    assert cg.grad is not None and ce.grad is not None
    assert abs(float(ce.grad)) > 0.0
    assert _rel(float(cg.grad), float(ce.grad)) <= TOL_GRAD_EAGER


# ---------------------------------------------------------------------------
# AD vs centred finite differences for SGS coefficients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_ad_matches_centred_fd_sgs_coefficient(name: str, value: float):
    """AD gradient w.r.t. SGS coefficient matches centred finite differences."""
    f, probe = _state()

    def loss(coeff):
        return (probe * _run_gemm(f, TAU, **{name: coeff})).sum()

    c = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    loss(c).backward()
    ad = float(c.grad)

    def fd(h):
        return float(loss(value + h) - loss(value - h)) / (2 * h)

    assert abs(ad) > 0.0
    for h in FD_STEPS:
        assert _rel(ad, fd(h)) <= TOL_AD_FD


@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_ad_matches_centred_fd_sgs_tau(name: str, value: float):
    """AD gradient w.r.t. tau (with SGS coefficient active) matches centred finite differences."""
    f, probe = _state()

    def loss(tau_val):
        return (probe * _run_gemm(f, tau_val, **{name: value})).sum()

    t = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    loss(t).backward()
    ad = float(t.grad)

    def fd(h):
        return float(loss(TAU + h) - loss(TAU - h)) / (2 * h)

    assert abs(ad) > 0.0
    for h in FD_STEPS:
        assert _rel(ad, fd(h)) <= TOL_AD_FD


# ---------------------------------------------------------------------------
# Default zero-coefficient path unchanged
# ---------------------------------------------------------------------------
def test_default_zero_sgs_coefficients_bitwise_unchanged():
    """Setting C_s=C_w=C_v=0 (scalar, tensor, or omitted) is bitwise identical."""
    f, _ = _state()
    baseline = differentiable_step_gemm(f, TAU, collision="cumulant")
    explicit = differentiable_step_gemm(
        f, TAU, collision="cumulant", C_s=0.0, C_w=0.0, C_v=0.0
    )
    tensor_zero = differentiable_step_gemm(
        f,
        TAU,
        collision="cumulant",
        C_s=torch.tensor(0.0, dtype=f.dtype),
        C_w=torch.tensor(0.0, dtype=f.dtype),
        C_v=torch.tensor(0.0, dtype=f.dtype),
    )
    assert torch.equal(baseline, explicit)
    assert torch.equal(baseline, tensor_zero)


# ---------------------------------------------------------------------------
# Invalid coefficient rejection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_invalid_sgs_coefficient_rejected(name: str, value: float):
    """Non-finite or wrong-shape SGS coefficients are rejected."""
    f, _ = _state()
    # NaN
    with pytest.raises((ValueError, RuntimeError)):
        differentiable_step_gemm(f, TAU, collision="cumulant", **{name: float("nan")})
    # Inf
    with pytest.raises((ValueError, RuntimeError)):
        differentiable_step_gemm(f, TAU, collision="cumulant", **{name: float("inf")})
    # Wrong shape (1-D tensor)
    with pytest.raises((ValueError, RuntimeError)):
        differentiable_step_gemm(f, TAU, collision="cumulant", **{name: torch.tensor([value])})
