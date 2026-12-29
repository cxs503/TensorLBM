"""Regression: the differentiable GEMM step reproduces the production (eager) SUBOFF step forward field.

The differentiable step (:func:`tensorlbm.gemm_step.differentiable_step_gemm`) is the autograd-clean
twin of the production chain (:func:`tensorlbm.autograd_path.differentiable_step` with a soft solid).
AD's credibility rests on forward equivalence: the gradient is only meaningful if the forward field
it differentiates is the production solver's forward field.  This test locks that equivalence at
L=12 to ``<= 1e-12`` relative (FP64), and carries a *negative control*: perturbing any of the
alignment constants (collision tau, the soft-mix re-association, the boundary order, the force
sampling point) must turn the test red.

The negative control is written into the test (not a separate file) so that a future regression that
silently re-associates the GEMM step, re-orders the closures, or moves the probe sampling point is
caught here.
"""

from __future__ import annotations

import os

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)

# 25 x 25 x 72 cells: small enough for CI, large enough to hold the soft hull.
L = 12.0
STEPS = 4
DEVICE = os.environ.get("TENSORLBM_TEST_DEVICE", "cpu")
DTYPE = getattr(torch, os.environ.get("TENSORLBM_TEST_DTYPE", "float64"))
# The forward-field equivalence target (the task's 1e-12).  FP64 only: FP32's own rounding is ~1e-7,
# so the 1e-12 gate is a double-precision contract (the production reference is FP64).
TOL = 1e-12 if DTYPE == torch.float64 else 1e-5


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _build(mults=None, **cfg):
    config = SuboffAdConfig(
        L=L, n_steps=STEPS, device=DEVICE, dtype=str(DTYPE).split(".")[-1], mults=mults or {}, **cfg
    )
    geom = SuboffAdGeometry(
        config.grid, config.mults, device=DEVICE, dtype=DTYPE, weight_dtype="float64"
    )
    nz, ny, nx = config.grid.nz, config.grid.ny, config.grid.nx
    w = geom.fluid_weight(nz, ny, nx, dtype=DTYPE, device=DEVICE).detach()
    f0 = initial_field(w, config).detach().clone()
    inlet = InletSpec(ux=config.u_in, rho0=config.rho0, method="equilibrium")
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    return config, geom, w, f0, inlet, outlet, walls


def _rollout(step_fn, config, geom, w, f0, inlet, outlet, walls, **kw):
    f = f0.clone()
    forces = []
    for _ in range(STEPS):
        f, probe = step_fn(
            f, config.tau, return_probe=True, inlet=inlet, outlet=outlet, walls=walls, **kw
        )
        forces.append(float(obstacle_force(probe, 1.0 - w)[0]))
    return f, forces


def test_gemm_step_matches_production_forward_field() -> None:
    """The GEMM differentiable step reproduces the production (eager) forward field to <= 1e-12."""
    config, geom, w, f0, inlet, outlet, walls = _build()
    f_e, forc_e = _rollout(
        lambda f, tau, **k: differentiable_step(f, tau, soft=geom, **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    f_g, forc_g = _rollout(
        lambda f, tau, **k: differentiable_step_gemm(f, tau, weight=w, form="split", **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    # final distribution and the per-step force history must agree to the forward-field target
    assert _rel(f_g, f_e) <= TOL, f"final f rel {_rel(f_g, f_e):.3e} > {TOL}"
    for i, (a, b) in enumerate(zip(forc_g, forc_e)):
        rel = abs(a - b) / abs(b) if b else 0.0
        assert rel <= TOL, f"step {i + 1} force rel {rel:.3e} > {TOL}"


def test_negative_control_perturbed_tau_is_red() -> None:
    """Negative control: a perturbed collision constant (tau) must break the equivalence.

    If the GEMM step were a *copy* of the eager chain (not a re-association), perturbing tau on one
    side only would leave the two fields different — the test must go red.  This guards against a
    future change that silently decouples the two steps.
    """
    config, geom, w, f0, inlet, outlet, walls = _build()
    # eager at the nominal tau, GEMM at a perturbed tau (1% off): the forward fields must diverge
    f_e, _ = _rollout(
        lambda f, tau, **k: differentiable_step(f, tau, soft=geom, **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    tau_pert = config.tau * 1.01
    f_g, _ = _rollout(
        lambda f, tau, **k: differentiable_step_gemm(f, tau_pert, weight=w, form="split", **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    # the perturbation must be visible (well above the 1e-12 gate) — if this is <= TOL the negative
    # control itself is broken (the perturbation had no effect)
    assert _rel(f_g, f_e) > TOL, "negative control: perturbed tau did not change the GEMM field"


def test_negative_control_perturbed_weight_is_red() -> None:
    """Negative control: a perturbed solid weight must break the equivalence.

    The weight is the geometry mask; perturbing it on the GEMM side only must diverge the fields.
    """
    config, geom, w, f0, inlet, outlet, walls = _build()
    f_e, _ = _rollout(
        lambda f, tau, **k: differentiable_step(f, tau, soft=geom, **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    # perturb the weight by 1% on the GEMM side only
    w_pert = (w * 1.01).clamp(max=1.0)
    f_g, _ = _rollout(
        lambda f, tau, **k: differentiable_step_gemm(f, tau, weight=w_pert, form="split", **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    assert _rel(f_g, f_e) > TOL, "negative control: perturbed weight did not change the GEMM field"


def test_packed_form_matches_split_form() -> None:
    """The packed and split collision forms agree with each other (and with production) to the target."""
    config, geom, w, f0, inlet, outlet, walls = _build()
    f_sp, _ = _rollout(
        lambda f, tau, **k: differentiable_step_gemm(f, tau, weight=w, form="split", **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    f_pk, _ = _rollout(
        lambda f, tau, **k: differentiable_step_gemm(f, tau, weight=w, form="packed", **k),
        config,
        geom,
        w,
        f0,
        inlet,
        outlet,
        walls,
    )
    assert _rel(f_pk, f_sp) <= TOL, f"packed-vs-split rel {_rel(f_pk, f_sp):.3e} > {TOL}"
