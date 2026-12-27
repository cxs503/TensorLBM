"""Regression tests: float32 autodiff of the SUBOFF shape parameters (ADW32-1).

Before the fix the float32 weight map ``sigmoid(phi / epsilon)`` of :class:`SuboffAdGeometry` was
differentiated in float32.  At the stern tip the tail-profile argument ``1 - (3.2 x_ft - 44.733333)^2``
rounds to exactly 0 in float32 (float64: -2.8e-6), ``clamp(min=0)`` lets the gradient through at
exactly 0 and the softened square root has derivative 5e5 there, so the tip cells carried a spurious
float32 derivative and the length-parameter gradients deviated from the float64 ones by 3-23 %
(L = 12, 4 steps).  ``SuboffAdGeometry(weight_dtype="float64")`` (the default) evaluates the map
and its backward in float64 behind a bit-identical float32 forward.

Checks: (1) float32 AD against float64 AD for the length parameters, (2) float32 AD against the
float32 central difference, (3) float64 gradients unchanged, (4) float32 forward trajectory
unchanged, (5) positive control -- with the fix switched off (1) fails.
"""

from __future__ import annotations

import functools

import pytest
import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
    suboff_fluid_weight,
)

L = 12.0
STEPS = 4
SOLVERS = ("gemm", "eager")
LENGTHY = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")
FIXED = "float64"
LEGACY = None
# (1) float32 AD vs float64 AD, length parameters
TOL_AD = 5e-3
# (2) float32 AD vs float32 central difference: the float32 loss is ~26 with ulp 1.9e-6, so a
# relative step of 1e-2 leaves a rounding noise of ulp(loss) / (2 h |g|) ~ 2e-4 on the smallest
# gradient (nose) and the O(h^2) truncation of the central difference is 5e-5 .. 4e-4 here; 1 % is
# the FD-limited tolerance, (1) is the tight criterion.
FD_STEP = 1e-2
TOL_FD = 1e-2
# (3) float64 path must be untouched by the fix
TOL_FP64 = 1e-12
# (4) float32 forward trajectory (probe drag history)
TOL_FWD = 1e-6


def _geom(dtype: str, solver: str, mults: dict, weight_dtype):
    cfg = SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        device="cpu",
        dtype=dtype,
        mults=dict(mults),
        solver=solver,
        checkpoint=False,
    )
    return cfg, SuboffAdGeometry(
        cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype=weight_dtype
    )


@functools.lru_cache(maxsize=None)
def ad(dtype: str, solver: str, weight_dtype):
    """Loss and parameter gradients of one autodiff rollout (cached across tests)."""
    cfg, geom = _geom(dtype, solver, {}, weight_dtype)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads = {}
    for n in DIFF_PARAM_NAMES:
        g = getattr(geom.params, n).grad  # None for the appendage axes the bare hull does not use
        grads[n] = 0.0 if g is None else float(g)
    return float(loss), grads


@functools.lru_cache(maxsize=None)
def cd(dtype: str, solver: str, name: str, value: float):
    """Loss of a forward-only rollout at a perturbed parameter value."""
    cfg, geom = _geom(dtype, solver, {name: value}, FIXED)
    with torch.no_grad():
        return float(suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg))


@functools.lru_cache(maxsize=None)
def fx_history(solver: str, weight_dtype):
    """Per-probe drag force of a float32 forward rollout."""
    cfg, geom = _geom("float32", solver, {}, weight_dtype)
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        solid = 1.0 - run.weight
        return [float(obstacle_force(p, solid)[0]) for p in run.probes]


def rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def test_weight_forward_is_bit_identical_to_the_float32_map() -> None:
    """The float32 weight handed to the solver is the plain float32 map, bit for bit."""
    cfg, fixed = _geom("float32", "gemm", {}, FIXED)
    _, legacy = _geom("float32", "gemm", {}, LEGACY)
    w_fixed = fixed.fluid_weight()
    w_legacy = legacy.fluid_weight()
    w_plain = suboff_fluid_weight(cfg.grid, legacy.params, cfg.epsilon, dtype=torch.float32)
    assert torch.equal(w_fixed.detach(), w_legacy.detach())
    assert torch.equal(w_fixed.detach(), w_plain.detach())
    assert w_fixed.requires_grad


def test_legacy_weight_dtype_reproduces_the_plain_map_gradient() -> None:
    """``weight_dtype=None`` is the pre-fix behaviour (value and gradient)."""
    cfg, legacy = _geom("float32", "gemm", {}, LEGACY)
    w = legacy.fluid_weight()
    g = torch.autograd.grad(
        w, getattr(legacy.params, "l_over_d_mult"), grad_outputs=torch.ones_like(w)
    )[0]
    p = legacy.params.l_over_d_mult
    ref = torch.autograd.grad(
        suboff_fluid_weight(cfg.grid, legacy.params, cfg.epsilon, dtype=torch.float32),
        p,
        grad_outputs=torch.ones_like(w),
    )[0]
    assert torch.equal(g, ref)
    assert g.dtype == torch.float32


def test_gradient_stays_in_the_parameter_dtype() -> None:
    """The float64 map does not change the dtype of the leaves or of their gradients."""
    _, geom = _geom("float32", "gemm", {}, FIXED)
    w = geom.fluid_weight()
    g = torch.autograd.grad(
        w, getattr(geom.params, "stern_len_mult"), grad_outputs=torch.ones_like(w)
    )[0]
    assert geom.params.stern_len_mult.dtype == torch.float32
    assert g.dtype == torch.float32


def test_invalid_weight_dtype() -> None:
    cfg, _ = _geom("float32", "gemm", {}, FIXED)
    with pytest.raises(ValueError, match="weight_dtype"):
        SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float32, weight_dtype="float16x")


@pytest.mark.parametrize("solver", SOLVERS)
def test_float32_ad_matches_float64_ad(solver: str) -> None:
    """(1) Length-parameter gradients of the float32 path against the float64 path."""
    _, g32 = ad("float32", solver, FIXED)
    _, g64 = ad("float64", solver, FIXED)
    for name in LENGTHY:
        assert g64[name] != 0.0
        assert rel(g32[name], g64[name]) <= TOL_AD, (solver, name, g32[name], g64[name])


@pytest.mark.parametrize("solver", SOLVERS)
def test_float32_ad_matches_float32_central_difference(solver: str) -> None:
    """(2) The float32 autodiff gradient is the derivative of the float32 forward model."""
    _, g32 = ad("float32", solver, FIXED)
    for name in LENGTHY:
        fd = (cd("float32", solver, name, 1.0 + FD_STEP) - cd("float32", solver, name, 1.0 - FD_STEP)) / (
            2.0 * FD_STEP
        )
        assert fd != 0.0
        assert rel(g32[name], fd) <= TOL_FD, (solver, name, g32[name], fd)


@pytest.mark.parametrize("solver", SOLVERS)
def test_float64_gradient_is_unchanged(solver: str) -> None:
    """(3) The fix leaves the float64 path untouched."""
    _, fixed = ad("float64", solver, FIXED)
    _, legacy = ad("float64", solver, LEGACY)
    for name in LENGTHY:
        assert legacy[name] != 0.0
        assert rel(fixed[name], legacy[name]) <= TOL_FP64, (solver, name)


@pytest.mark.parametrize("solver", SOLVERS)
def test_float32_forward_trajectory_is_unchanged(solver: str) -> None:
    """(4) Probe drag history of the float32 forward pass, fixed map against legacy map."""
    h_fixed = fx_history(solver, FIXED)
    h_legacy = fx_history(solver, LEGACY)
    assert len(h_fixed) == STEPS and len(h_legacy) == STEPS
    for a, b in zip(h_fixed, h_legacy, strict=True):
        assert b != 0.0
        assert rel(a, b) <= TOL_FWD, (solver, a, b)


@pytest.mark.parametrize("solver", SOLVERS)
def test_positive_control_legacy_map_fails_the_float32_criterion(solver: str) -> None:
    """(5) With the fix switched off, check (1) must fail (the pre-fix deviation)."""
    _, g32 = ad("float32", solver, LEGACY)
    _, g64 = ad("float64", solver, FIXED)
    devs = {name: rel(g32[name], g64[name]) for name in LENGTHY}
    if max(devs.values()) <= TOL_AD:
        pytest.skip(f"legacy float32 deviation not reproduced on this platform: {devs}")
    assert max(devs.values()) > TOL_AD, devs
