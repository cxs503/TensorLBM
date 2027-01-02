"""Smoke test: production SUBOFF AD chain (L=12, 40 steps, fp64, GEMM + soft geometry).

Verifies the chain runs end-to-end in the container and produces a finite drag loss
with non-zero gradients for the leaf tensors (geometry params, tau).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorlbm.autograd_path import obstacle_force, rollout  # noqa: E402
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)


def _build_chain(cfg, geom, *, checkpoint: bool):
    """Build the production SUBOFF chain (same as suboff_bare_hull_rollout) with a given checkpoint mode."""
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device=cfg.device)
    f0 = initial_field(w, cfg)
    # f0 is graph-connected to w (and thus to the geometry params); retain its grad
    f0.retain_grad()
    tau = torch.tensor(cfg.tau, dtype=cfg.dt, device=cfg.device, requires_grad=True)
    inlet, outlet, walls = cfg.specs
    f, probes = rollout(
        f0,
        cfg.n_steps,
        tau,
        None,
        step_fn=differentiable_step_gemm,
        step_kwargs={"weight": w, "form": cfg.form, "backward_precision": cfg.backward_precision},
        checkpoint=checkpoint,
        return_probes=True,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        probe_start=0,
    )
    solid = 1.0 - w
    fx = torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()
    loss = cfg.drag_coefficient(fx, r_over_l=geom.params.r_over_l)
    return loss, f0, tau


def test_production_chain_smoke() -> None:
    """L=12, 40 steps, fp64, GEMM + soft geometry + copy outlet + free-slip walls."""
    torch.manual_seed(0)
    cfg = SuboffAdConfig(
        L=12.0,
        n_steps=40,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=False,
        wall_method="free-slip",
        device="cpu",
        dtype="float64",
    )
    geom = SuboffAdGeometry(
        cfg.grid,
        cfg.mults,
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=cfg.dt,
    )
    loss, f0, tau = _build_chain(cfg, geom, checkpoint=False)
    assert torch.isfinite(loss), f"loss not finite: {loss}"
    assert loss.item() > 0, f"loss not positive: {loss}"
    loss.backward()
    # Check leaf-tensor gradients
    assert tau.grad is not None and torch.isfinite(tau.grad).all(), "tau grad not finite"
    assert geom.params.r_over_l.grad is not None, "r_over_l grad is None"
    assert torch.isfinite(geom.params.r_over_l.grad).all(), "r_over_l grad not finite"
    # f0 is non-leaf; retain_grad() should have populated its grad
    assert f0.grad is not None, "f0.grad is None (retain_grad not effective)"
    assert torch.isfinite(f0.grad).all(), "f0 grad not finite"
    print(
        f"SMOKE OK: loss={loss.item():.6e}, tau.grad={tau.grad.item():.6e}, "
        f"r_over_l.grad={geom.params.r_over_l.grad.item():.6e}, "
        f"f0.grad.norm={f0.grad.norm().item():.6e}"
    )


if __name__ == "__main__":
    test_production_chain_smoke()
    print("ALL SMOKE TESTS PASSED")
