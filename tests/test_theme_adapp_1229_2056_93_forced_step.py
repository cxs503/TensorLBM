"""Verification gate for the differentiable Guo body force of the GEMM LBM step."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm, kernels
from tensorlbm.theme_adapp_1229_2056_93_forced_step import (
    collide_gemm_forced,
    guo_force_term,
    validate_force,
)

DTYPE = torch.float64
TAU = 0.9
BALANCE_LIMIT = 1e-12
RAMP_LIMIT = 1e-12
AD_LIMIT = 1e-6
FD_STEP = 1e-6


def _rest_state(shape=(6, 6, 6)) -> torch.Tensor:
    nz, ny, nx = shape
    zero = torch.tensor(0.0, dtype=DTYPE)
    feq = equilibrium3d(
        torch.tensor(1.0, dtype=DTYPE), zero, zero, zero, "cpu"
    )
    return feq.view(19, 1, 1, 1).expand(19, nz, ny, nx).clone()


def _moments(f: torch.Tensor) -> torch.Tensor:
    """``[rho, jx, jy, jz]`` per flattened cell."""
    k = kernels(TAU, dtype=f.dtype, device=f.device)
    return k.P @ f.reshape(19, -1)


def _energy(f: torch.Tensor) -> torch.Tensor:
    m = _moments(f)
    rho = m[0]
    return ((m[1] ** 2 + m[2] ** 2 + m[3] ** 2) / rho).sum() / rho.numel()


def _rollout(f, force, steps=3, **kwargs):
    out = f
    for _ in range(steps):
        out = differentiable_step_gemm(out, TAU, force=force, **kwargs)
    return out


def _fd_scalar(fn, x: torch.Tensor, eps: float = FD_STEP) -> torch.Tensor:
    """Central finite difference gradient over every element of *x*."""
    grad = torch.zeros_like(x)
    flat = x.reshape(-1)
    gflat = grad.reshape(-1)
    for i in range(flat.numel()):
        xp = flat.clone()
        xm = flat.clone()
        xp[i] += eps
        xm[i] -= eps
        gflat[i] = (fn(xp.view(x.shape)) - fn(xm.view(x.shape))) / (2.0 * eps)
    return grad


def _direction_check(fn, x: torch.Tensor, seed: int) -> float:
    """Relative error between the AD directional derivative and the central FD one."""
    v = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed), dtype=DTYPE)
    v = v / v.norm()
    leaf = x.detach().clone().requires_grad_(True)
    out = fn(leaf)
    (g_ad,) = torch.autograd.grad(out, leaf)
    ad = float((g_ad * v).sum())
    eps = FD_STEP
    fd = float((fn(x + eps * v) - fn(x - eps * v)) / (2.0 * eps))
    denom = max(abs(fd), abs(ad), 1e-12)
    return abs(ad - fd) / denom


# --------------------------------------------------------------------------- #
# exact discrete invariants
# --------------------------------------------------------------------------- #
def test_momentum_balance_per_cell_uniform():
    shape = (6, 6, 6)
    f = _rest_state(shape)
    k = kernels(TAU, dtype=DTYPE)
    force = validate_force(torch.tensor([1e-4, -2e-5, 3e-5], dtype=DTYPE), shape, DTYPE, f.device)
    f_col = collide_gemm_forced(f, k.P, k.M, force, TAU, split=True)
    delta = f_col.reshape(19, -1) - f.reshape(19, -1)
    m = k.P @ delta
    assert float(m[0].abs().max()) <= BALANCE_LIMIT  # mass conserved
    err = float((m[1:4] - torch.tensor([1e-4, -2e-5, 3e-5], dtype=DTYPE).view(3, 1)).abs().max())
    assert err <= BALANCE_LIMIT


def test_momentum_balance_per_cell_spatial_force():
    shape = (4, 5, 6)
    f = _rest_state(shape)
    k = kernels(TAU, dtype=DTYPE)
    g = torch.Generator().manual_seed(7)
    force_field = torch.randn((3,) + shape, generator=g, dtype=DTYPE) * 1e-4
    force = validate_force(force_field, shape, DTYPE, f.device)
    f_col = collide_gemm_forced(f, k.P, k.M, force, TAU, split=False)
    m = k.P @ (f_col.reshape(19, -1) - f.reshape(19, -1))
    assert float(m[0].abs().max()) <= BALANCE_LIMIT
    err = float((m[1:4] - force).abs().max())
    assert err <= BALANCE_LIMIT


def test_uniform_force_exact_linear_ramp():
    shape = (6, 6, 6)
    f = _rest_state(shape)
    force = torch.tensor([1e-4, -2e-5, 3e-5], dtype=DTYPE)
    out = f
    for n in range(1, 6):
        out = differentiable_step_gemm(out, TAU, force=force)
        m = _moments(out)
        assert float((m[0] - 1.0).abs().max()) <= RAMP_LIMIT
        target = force.view(3, 1) * n
        assert float((m[1:4] - target).abs().max()) <= RAMP_LIMIT


def test_zero_force_is_bitwise_force_free():
    f = _rest_state((5, 4, 6))
    for form in ("split", "packed"):
        base = differentiable_step_gemm(f, TAU, form=form)
        forced = differentiable_step_gemm(f, TAU, form=form, force=torch.zeros(3, dtype=DTYPE))
        assert torch.equal(base, forced)
    # packed forced collision also equals the force-free collision
    k = kernels(TAU, dtype=DTYPE)
    zero = validate_force(torch.zeros(3, dtype=DTYPE), f.shape[1:], DTYPE, f.device)
    fc = collide_gemm_forced(f, k.P, k.M, zero, TAU, split=False)
    assert torch.equal(fc, differentiable_step_gemm(f, TAU, form="packed"))


def test_split_and_packed_forced_agree():
    f = _rest_state((4, 4, 4))
    force = torch.tensor([2e-4, 1e-4, -3e-4], dtype=DTYPE)
    a = differentiable_step_gemm(f, TAU, form="split", force=force)
    b = differentiable_step_gemm(f, TAU, form="packed", force=force)
    rel = float((a - b).norm() / b.norm())
    assert rel <= 1e-13


def test_force_shape_forms_equivalent():
    shape = (4, 3, 5)
    f = _rest_state(shape)
    amp = torch.tensor([1e-4, -5e-5, 2e-5], dtype=DTYPE)
    field = amp.view(3, 1, 1, 1).expand((3,) + shape).contiguous()
    form_a = differentiable_step_gemm(f, TAU, force=amp)
    form_b = differentiable_step_gemm(f, TAU, force=amp.view(3, 1, 1, 1))
    form_c = differentiable_step_gemm(f, TAU, force=field)
    assert torch.equal(form_a, form_b)
    assert torch.equal(form_a, form_c)


def test_guo_force_term_vector_is_zero_for_uniform_equilibrium_force_chain():
    # Sanity: S summed over q is zero (mass source free).
    u = torch.zeros((3, 4), dtype=DTYPE)
    force = torch.tensor([[1e-3], [-2e-3], [5e-4]], dtype=DTYPE)
    S = guo_force_term(u, force, 1.0 - 0.5 / TAU, DTYPE, torch.device("cpu"))
    assert float(S.sum(dim=0).abs().max()) <= 1e-16


# --------------------------------------------------------------------------- #
# gradients
# --------------------------------------------------------------------------- #
def test_ad_uniform_force_matches_analytic_gradient():
    f = _rest_state((4, 4, 4))
    weights = torch.tensor([[0.7], [-0.3], [0.5]], dtype=DTYPE)
    n_steps = 3
    leaf = torch.tensor([1e-4, -2e-5, 3e-5], dtype=DTYPE).requires_grad_(True)

    def objective(force):
        out = _rollout(f, force, steps=n_steps)
        m = _moments(out)
        return (m[1:4] * weights).sum() / m.shape[1]

    value = objective(leaf)
    (grad,) = torch.autograd.grad(value, leaf)
    analytic = (weights.view(3) * n_steps).to(DTYPE)
    rel = float((grad - analytic).norm() / analytic.norm())
    assert rel <= 1e-12


def test_ad_nonuniform_force_matches_central_fd():
    shape = (4, 4, 4)
    f = _rest_state(shape)
    g = torch.Generator().manual_seed(11)
    base = torch.randn((3,) + shape, generator=g, dtype=DTYPE) * 1e-5

    def objective(force_field):
        out = _rollout(f, force_field, steps=2)
        return _energy(out)

    leaf = base.clone().requires_grad_(True)
    (g_ad,) = torch.autograd.grad(objective(leaf), leaf)
    g_fd = _fd_scalar(objective, base)
    rel = float((g_ad - g_fd).norm() / g_fd.norm())
    assert rel <= AD_LIMIT, rel


def test_ad_f0_matches_central_fd_with_force():
    shape = (3, 4, 4)
    f = _rest_state(shape)
    g = torch.Generator().manual_seed(23)
    f0 = f + 1e-3 * torch.randn(f.shape, generator=g, dtype=DTYPE)
    force = torch.tensor([1e-4, 5e-5, -2e-5], dtype=DTYPE)

    def objective(state):
        return _energy(_rollout(state, force, steps=2))

    rel = _direction_check(objective, f0, seed=5)
    assert rel <= AD_LIMIT


def test_ad_tau_matches_central_fd_with_force():
    shape = (4, 4, 4)
    g = torch.Generator().manual_seed(17)
    f = _rest_state(shape) + 2e-3 * torch.randn((19,) + shape, generator=g, dtype=DTYPE)
    force = torch.tensor([1e-4, 5e-5, -2e-5], dtype=DTYPE)

    def objective(tau):
        out = f
        for _ in range(2):
            out = differentiable_step_gemm(out, tau, force=force)
        return _energy(out)

    tau0 = torch.tensor(TAU, dtype=DTYPE)
    leaf = tau0.clone().requires_grad_(True)
    (g_ad,) = torch.autograd.grad(objective(leaf), leaf)
    eps = FD_STEP
    fd = float((objective(tau0 + eps) - objective(tau0 - eps)) / (2.0 * eps))
    assert abs(float(g_ad) - fd) / max(abs(fd), 1e-12) <= AD_LIMIT


def test_ad_force_with_soft_band_matches_fd():
    shape = (5, 5, 5)
    g = torch.Generator().manual_seed(31)
    f = _rest_state(shape) + 1e-3 * torch.randn((19,) + shape, generator=g, dtype=DTYPE)
    zz, yy, xx = torch.meshgrid(
        torch.arange(shape[0], dtype=DTYPE),
        torch.arange(shape[1], dtype=DTYPE),
        torch.arange(shape[2], dtype=DTYPE),
        indexing="ij",
    )
    r = ((xx - 2.0) ** 2 + (yy - 2.0) ** 2 + (zz - 2.0) ** 2).sqrt()
    weight = torch.sigmoid(1.5 * (r - 1.0)).to(DTYPE)  # soft solid sphere weight
    force = torch.tensor([2e-4, -1e-4, 1e-4], dtype=DTYPE)

    def objective(force_value):
        return _energy(_rollout(f, force_value, steps=2, weight=weight))

    leaf = force.clone().requires_grad_(True)
    (g_ad,) = torch.autograd.grad(objective(leaf), leaf)
    g_fd = _fd_scalar(objective, force)
    rel = float((g_ad - g_fd).norm() / g_fd.norm())
    assert rel <= AD_LIMIT, rel

    def weight_objective(w):
        return _energy(_rollout(f, force, steps=2, weight=w))

    assert _direction_check(weight_objective, weight, seed=41) <= AD_LIMIT


def test_forced_step_with_plane_boundaries():
    shape = (4, 6, 6)
    g = torch.Generator().manual_seed(3)
    f = _rest_state(shape) + 1e-3 * torch.randn((19,) + shape, generator=g, dtype=DTYPE)
    inlet = InletSpec(rho0=1.0, ux=0.03, uy=0.0, uz=0.0, method="equilibrium")
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    force = torch.tensor([5e-5, 0.0, 1e-5], dtype=DTYPE)

    def objective(force_value):
        out = _rollout(
            f, force_value, steps=2, inlet=inlet, outlet=outlet, walls=walls
        )
        assert bool(torch.isfinite(out).all())
        return _energy(out)

    leaf = force.clone().requires_grad_(True)
    (g_ad,) = torch.autograd.grad(objective(leaf), leaf)
    g_fd = _fd_scalar(objective, force)
    rel = float((g_ad - g_fd).norm() / g_fd.norm())
    assert rel <= AD_LIMIT, rel


def test_newton_calibration_recovers_analytic_force():
    """AD closes an inverse application: recover the body force that gives a target velocity."""
    shape = (4, 4, 4)
    f = _rest_state(shape)
    target_ux = 0.01
    n_steps = 4
    rho = 1.0
    analytic = target_ux * rho / n_steps

    def mean_ux(f_value):
        out = _rollout(f, f_value, steps=n_steps)
        return _moments(out)[1].mean()

    leaf = torch.tensor([1e-5, 0.0, 0.0], dtype=DTYPE, requires_grad=True)
    for _ in range(3):
        value = mean_ux(leaf)
        (grad,) = torch.autograd.grad(value, leaf)
        leaf = (leaf.detach() - (value.detach() - target_ux) / grad[0].detach()).requires_grad_(True)
    recovered = float(leaf.detach()[0])
    assert abs(recovered - analytic) / analytic <= 1e-10


# --------------------------------------------------------------------------- #
# fail-closed contract on invalid force inputs
# --------------------------------------------------------------------------- #
def _bad_forces():
    shape = (4, 4, 4)
    nan = torch.zeros(3, dtype=DTYPE)
    nan[1] = float("nan")
    inf = torch.zeros(3, dtype=DTYPE)
    inf[0] = float("inf")
    return [
        ("list", [1e-4, 0.0, 0.0]),
        ("float", 1e-4),
        ("none", None),
        ("bool_tensor", torch.tensor([True, False, True])),
        ("complex_tensor", torch.tensor([1.0 + 1.0j, 0.0, 0.0])),
        ("int_tensor", torch.tensor([1, 2, 3])),
        ("scalar_tensor", torch.tensor(1e-4, dtype=DTYPE)),
        ("len2", torch.zeros(2, dtype=DTYPE)),
        ("len4", torch.zeros(4, dtype=DTYPE)),
        ("ndim2", torch.zeros((3, 4), dtype=DTYPE)),
        ("ndim3", torch.zeros((3, 4, 4), dtype=DTYPE)),
        ("transposed4", torch.zeros((4, 4, 4, 3), dtype=DTYPE)),
        ("channels_not_3", torch.zeros((2, 4, 4, 4), dtype=DTYPE)),
        ("spatial_mismatch", torch.zeros((3, 4, 4, 5), dtype=DTYPE)),
        ("nan", nan),
        ("pos_inf", inf),
        ("neg_inf", -inf),
        ("field_nan", torch.full((3,) + shape, float("nan"), dtype=DTYPE)),
    ]


@pytest.mark.parametrize("name,value", _bad_forces(), ids=[n for n, _ in _bad_forces()])
def test_invalid_force_fail_closed(name, value):
    shape = (4, 4, 4)
    f = _rest_state(shape)
    with pytest.raises(ValueError):
        validate_force(value, shape, DTYPE, f.device)
    if value is not None:
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, TAU, force=value)


def test_force_rejected_with_non_bgk_collision():
    f = _rest_state((4, 4, 4))
    force = torch.tensor([1e-4, 0.0, 0.0], dtype=DTYPE)
    rates_mrt = {"s_e": 1.3, "s_eps": 1.3, "s_q": 1.2, "s_pi": 1.2}
    with pytest.raises(ValueError):
        differentiable_step_gemm(f, TAU, collision="mrt", collision_rates=rates_mrt, force=force)
    with pytest.raises(ValueError):
        differentiable_step_gemm(
            f,
            TAU,
            collision="cumulant",
            collision_rates={"omega_b": 1.0, "omega_odd": 1.0, "omega_even": 1.0},
            force=force,
        )


def test_float32_force_casts_and_keeps_gradient():
    shape = (4, 4, 4)
    f = _rest_state(shape)
    force32 = torch.tensor([1e-4, 0.0, 1e-5], dtype=torch.float32, requires_grad=True)
    out = differentiable_step_gemm(f, TAU, force=force32)
    assert out.dtype == DTYPE
    loss = _energy(out)
    (g,) = torch.autograd.grad(loss, force32)
    assert g.dtype == torch.float32
    assert torch.isfinite(g).all()
    # gradient value matches the same force cast to float64
    ref = force32.detach().to(DTYPE).requires_grad_(True)
    (g_ref,) = torch.autograd.grad(_energy(differentiable_step_gemm(f, TAU, force=ref)), ref)
    assert float((g.double() - g_ref).norm() / g_ref.norm()) <= 1e-6


# --------------------------------------------------------------------------- #
# archived evidence gate
# --------------------------------------------------------------------------- #
def _evidence_module():
    import importlib

    return importlib.import_module("tools.theme_adapp_1229_2056_93_forced_step_evidence")


def _archived_payload():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    path = root / "docs/theme_adapp_1229_2056_93/results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_archived_evidence_passes_and_matches_fresh_measurement():
    sys_path = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    import sys

    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    mod = _evidence_module()
    stored = _archived_payload()
    assert stored["schema"] == mod.SCHEMA
    stored_checks = mod.evaluate(stored)
    assert all(stored_checks.values()), stored_checks
    stored_body = {
        k: v
        for k, v in stored.items()
        if k not in ("schema", "task_key", "checks", "overall_pass")
    }
    fresh_body = mod.measure()
    diffs = mod._compare_fresh(stored_body, fresh_body)
    assert diffs == [], diffs


@pytest.mark.parametrize(
    "key,mutated",
    [
        ("balance_uniform_max_abs", 1e-6),
        ("balance_spatial_max_abs", 1e-9),
        ("ramp_max_abs_5step", 1e-8),
        ("ramp_rho_max_abs_5step", 1e-8),
        ("zero_force_bitwise_split", False),
        ("zero_force_bitwise_packed", False),
        ("split_packed_rel", 1e-9),
        ("ad_uniform_force_vs_analytic_rel", 1e-9),
        ("ad_nonuniform_force_vs_fd_rel", 1e-4),
        ("ad_f0_vs_fd_rel", 1e-4),
        ("ad_tau_vs_fd_rel", 1e-4),
        ("ad_band_force_vs_fd_rel", 1e-4),
        ("ad_band_weight_vs_fd_rel", 1e-4),
        ("ad_boundary_force_vs_fd_rel", 1e-4),
        ("newton_rel", 1e-4),
        ("invalid_cases_rejected", 17),
        ("invalid_cases_accepted", ["nan"]),
        ("non_bgk_force_rejected", 1),
        ("guo_term_mass_source_max_abs", 1e-12),
    ],
)
def test_evidence_gate_rejects_mutation(key, mutated):
    import pathlib
    import sys

    sys_path = str(pathlib.Path(__file__).resolve().parents[1])
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    mod = _evidence_module()
    payload = _archived_payload()
    payload[key] = mutated
    checks = mod.evaluate(payload)
    assert not all(checks.values()), f"mutation of {key} not rejected"
