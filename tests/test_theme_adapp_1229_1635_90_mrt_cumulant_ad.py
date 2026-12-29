"""AD tests for the MRT / cumulant collision options of ``differentiable_step_gemm``.

Acceptance (tolerances fixed here, not tuned to the run):

* forward parity of the GEMM step against the eager chain (``autograd_path.differentiable_step``
  with the same collision callable) on a 4x4x4 D3Q19 FP64 box over 3 steps, plain and with a hard
  solid mask: relative error <= 1e-12;
* backward parity (gradients w.r.t. populations, tau and one relaxation rate) between the two
  chains: relative error <= 1e-9;
* AD vs centred finite differences for the scalar parameters tau / s_e / omega_b / omega_even at
  two step sizes (1e-4, 1e-5): relative error <= 1e-6;
* the default (``collision="bgk"``) path stays bit-identical to the legacy composition;
* ``omega_odd`` is inert in the D3Q19 cumulant kernel: unchanged output and no gradient.
"""

from __future__ import annotations

import pytest
import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import collide_gemm, differentiable_step_gemm, kernels, stream_
from tensorlbm.solver3d import collide_mrt3d_fused

SEED = 20261229
GRID = (4, 4, 4)
STEPS = 3
TAU = 0.8
FD_STEPS = (1e-4, 1e-5)
TOL_FORWARD = 1e-12
TOL_GRAD_EAGER = 1e-9
TOL_AD_FD = 1e-6


def _state():
    nz, ny, nx = GRID
    gen = torch.Generator().manual_seed(SEED)
    rho = torch.ones(nz, ny, nx, dtype=torch.float64)
    u = 0.02 * torch.randn(3, nz, ny, nx, generator=gen, dtype=torch.float64)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    f = f + 1e-4 * torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    probe = torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    return f.detach(), probe


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def _eager_collide(collision: str, rates: dict | None):
    rates = dict(rates or {})
    if collision == "mrt":
        return lambda f, tau: collide_mrt3d_fused(f, tau, **rates)
    if collision == "cumulant":
        return lambda f, tau: collide_cumulant_d3q19(f, tau, **rates)
    raise ValueError(collision)


def _run_gemm(f, tau, collision, rates=None, mask=None, steps=STEPS):
    x = f
    for _ in range(steps):
        x = differentiable_step_gemm(
            x, tau=tau, mask=mask, collision=collision, collision_rates=rates
        )
    return x


def _run_eager(f, tau, collision, rates=None, mask=None, steps=STEPS):
    cf = _eager_collide(collision, rates)
    x = f
    for _ in range(steps):
        x = differentiable_step(x, tau, mask=mask, collide=cf)
    return x


def _max_rel_tensor(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-300)


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_forward_parity_with_eager(collision, use_mask):
    f, _ = _state()
    mask = None
    if use_mask:
        mask = torch.zeros(GRID, dtype=torch.bool)
        mask[1, 1, 1] = True
    got = _run_gemm(f, TAU, collision, mask=mask)
    ref = _run_eager(f, TAU, collision, mask=mask)
    assert torch.isfinite(got).all()
    assert _max_rel_tensor(got, ref) <= TOL_FORWARD


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
def test_gradient_parity_with_eager(collision):
    f, probe = _state()
    fg = f.clone().requires_grad_(True)
    fe = f.clone().requires_grad_(True)
    (probe * _run_gemm(fg, TAU, collision)).sum().backward()
    (probe * _run_eager(fe, TAU, collision)).sum().backward()
    assert torch.isfinite(fg.grad).all()
    assert _max_rel_tensor(fg.grad, fe.grad) <= TOL_GRAD_EAGER

    tg = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    te = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    (probe * _run_gemm(f, tg, collision)).sum().backward()
    (probe * _run_eager(f, te, collision)).sum().backward()
    assert tg.grad is not None and te.grad is not None
    assert _rel(float(tg.grad), float(te.grad)) <= TOL_GRAD_EAGER


@pytest.mark.parametrize(
    ("collision", "param", "value"),
    [
        ("mrt", "s_e", 1.19),
        ("cumulant", "omega_b", 1.3),
        ("cumulant", "omega_even", 1.1),
    ],
)
def test_rate_gradient_parity_with_eager(collision, param, value):
    f, probe = _state()
    pg = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    pe = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    (probe * _run_gemm(f, TAU, collision, rates={param: pg})).sum().backward()
    (probe * _run_eager(f, TAU, collision, rates={param: pe})).sum().backward()
    assert pg.grad is not None and pe.grad is not None
    assert abs(float(pe.grad)) > 0.0
    assert _rel(float(pg.grad), float(pe.grad)) <= TOL_GRAD_EAGER


@pytest.mark.parametrize(
    ("collision", "param", "value"),
    [
        ("mrt", "tau", TAU),
        ("mrt", "s_e", 1.19),
        ("cumulant", "tau", TAU),
        ("cumulant", "omega_b", 1.3),
        ("cumulant", "omega_even", 1.1),
    ],
)
def test_ad_matches_centred_finite_differences(collision, param, value):
    f, probe = _state()

    def loss(tau, rates):
        return (probe * _run_gemm(f, tau, collision, rates=rates)).sum()

    if param == "tau":
        t = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        loss(t, None).backward()
        ad = float(t.grad)

        def fd(h):
            return float(loss(value + h, None) - loss(value - h, None)) / (2 * h)
    else:
        p = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        loss(TAU, {param: p}).backward()
        ad = float(p.grad)

        def fd(h):
            return float(loss(TAU, {param: value + h}) - loss(TAU, {param: value - h})) / (2 * h)

    assert abs(ad) > 0.0
    for h in FD_STEPS:
        assert _rel(ad, fd(h)) <= TOL_AD_FD


def test_default_bgk_path_unchanged():
    f, _ = _state()
    legacy = stream_(
        collide_gemm(
            f,
            kernels(TAU, dtype=f.dtype, device=f.device).P,
            kernels(TAU, dtype=f.dtype, device=f.device).M,
            split=True,
            backward_precision="float64",
        )
    )
    default = differentiable_step_gemm(f, tau=TAU)
    explicit = differentiable_step_gemm(f, tau=TAU, collision="bgk")
    assert torch.equal(default, explicit)
    assert torch.equal(default, legacy)


def test_omega_odd_is_inert_in_d3q19_cumulant():
    f, _ = _state()
    a = _run_gemm(f, TAU, "cumulant", rates={"omega_odd": 1.0})
    b = _run_gemm(f, TAU, "cumulant", rates={"omega_odd": 1.4})
    assert torch.equal(a, b)
    p = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    out = _run_gemm(f, TAU, "cumulant", rates={"omega_odd": p})
    assert not out.requires_grad


def test_collision_argument_validation():
    f, _ = _state()
    with pytest.raises(ValueError, match="collision must be"):
        differentiable_step_gemm(f, tau=TAU, collision="trt")
    with pytest.raises(ValueError, match="collision_rates"):
        differentiable_step_gemm(f, tau=TAU, collision="bgk", collision_rates={"s_e": 1.19})
    with pytest.raises(ValueError, match="unknown MRT collision_rates"):
        differentiable_step_gemm(f, tau=TAU, collision="mrt", collision_rates={"omega_b": 1.3})
    with pytest.raises(ValueError, match="unknown cumulant collision_rates"):
        differentiable_step_gemm(f, tau=TAU, collision="cumulant", collision_rates={"s_e": 1.19})
    with pytest.raises(ValueError, match="packed"):
        differentiable_step_gemm(f, tau=TAU, collision="mrt", form="packed")
    with pytest.raises(ValueError, match="collide=None"):
        differentiable_step_gemm(f, tau=TAU, collide=lambda g, t: g)
    with pytest.raises(ValueError, match="scalar tensor"):
        differentiable_step_gemm(
            f, tau=TAU, collision="mrt", collision_rates={"s_e": torch.ones(2, dtype=torch.float64)}
        )
    with pytest.raises(ValueError, match="finite"):
        differentiable_step_gemm(f, tau=TAU, collision="mrt", collision_rates={"s_e": float("nan")})
    with pytest.raises(ValueError, match="must be a dict"):
        differentiable_step_gemm(f, tau=TAU, collision="mrt", collision_rates=[("s_e", 1.19)])
