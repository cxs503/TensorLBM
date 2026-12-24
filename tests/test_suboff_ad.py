"""Tests for :mod:`tensorlbm.suboff_ad` — differentiable SUBOFF bare-hull drag with the GEMM step."""

from __future__ import annotations

import os

import pytest
import torch

from tensorlbm.gemm_step import equilibrium_plane
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
    suboff_fluid_weight,
)
from tensorlbm.suboff_fast_cpu import fluid_weight_slab

# 96 x 34 x 34 cells: small enough for CI, large enough to hold the soft hull.
L = 16.0
STEPS = 3
# TENSORLBM_TEST_DEVICE / TENSORLBM_TEST_DTYPE override the defaults (CPU, fp64), e.g. "cuda".
DEVICE = os.environ.get("TENSORLBM_TEST_DEVICE", "cpu")
DTYPE = getattr(torch, os.environ.get("TENSORLBM_TEST_DTYPE", "float64"))
DTYPE_NAME = str(DTYPE).split(".")[-1]
# relative tolerance of the eager-vs-GEMM comparisons (floating-point re-association only)
TOL = 1e-9 if DTYPE == torch.float64 else 1e-5


def make(mults=None, **cfg) -> tuple[SuboffAdConfig, SuboffAdGeometry]:
    config = SuboffAdConfig(
        L=L, n_steps=STEPS, device=DEVICE, dtype=DTYPE_NAME, mults=mults or {}, **cfg
    )
    return config, SuboffAdGeometry(
        config.grid, config.mults, epsilon=config.epsilon, device=DEVICE, dtype=DTYPE
    )


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def test_fluid_weight_is_the_fast_runner_weight() -> None:
    cfg, _ = make()
    geom32 = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float32)
    w = suboff_fluid_weight(cfg.grid, geom32.params, cfg.epsilon, dtype=torch.float32)
    w_ref, r_over_l = fluid_weight_slab(cfg.grid, {}, cfg.epsilon)
    assert torch.equal(w.detach(), torch.from_numpy(w_ref))
    w64 = (
        SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
        .fluid_weight(dtype=torch.float32)
        .detach()
    )
    torch.testing.assert_close(w64, w.detach(), rtol=1e-6, atol=0.0)
    assert geom32.params.r_over_l.item() == pytest.approx(r_over_l)
    assert cfg.r_over_l == pytest.approx(r_over_l)


def test_rest_initial_field_matches_full_field_formula() -> None:
    cfg, geom = make()
    w = geom.fluid_weight(dtype=DTYPE)
    f0 = initial_field(w, cfg)
    feq_in = equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0, DTYPE, DEVICE)
    feq_rest = equilibrium_plane(cfg.rho0, 0.0, 0.0, 0.0, DTYPE, DEVICE)
    w4 = w.unsqueeze(0)
    torch.testing.assert_close(f0, w4 * feq_in + (1.0 - w4) * feq_rest, rtol=0, atol=0)
    assert f0.requires_grad and f0.grad_fn is not None
    uniform = initial_field(w, make(init="uniform")[0])
    assert torch.equal(uniform, feq_in.expand(19, *w.shape))


def test_gemm_rollout_matches_eager_rollout() -> None:
    cfg, geom = make(checkpoint=False)
    eager, _ = make(solver="eager", checkpoint=False)
    run_g = suboff_bare_hull_rollout(geom, cfg)
    run_e = suboff_bare_hull_rollout(geom, eager)
    assert torch.equal(run_g.weight.detach(), run_e.weight.detach())
    assert rel(run_g.f, run_e.f) < TOL
    assert len(run_g.probes) == len(run_e.probes) == STEPS
    assert rel(run_g.probes[-1], run_e.probes[-1]) < TOL
    cd_g = suboff_drag_loss(run_g, cfg)
    cd_e = suboff_drag_loss(run_e, eager)
    assert rel(cd_g, cd_e) < TOL


def test_field_weight_mode_keeps_values() -> None:
    cfg, geom = make()
    cfg_field, _ = make(weight_mode="field")
    run_sdf = suboff_bare_hull_rollout(geom, cfg)
    run_field = suboff_bare_hull_rollout(geom, cfg_field)
    assert run_field.weight.is_leaf and run_field.weight.requires_grad
    assert torch.equal(run_field.weight.detach(), run_sdf.weight.detach())
    assert torch.equal(run_field.f, run_sdf.f)


def test_checkpointed_rollout_matches_plain() -> None:
    cfg, geom = make(checkpoint=False)
    cfg_ckpt, _ = make(checkpoint=True)
    run = suboff_bare_hull_rollout(geom, cfg)
    run_c = suboff_bare_hull_rollout(geom, cfg_ckpt)
    assert torch.equal(run_c.f, run.f)


@pytest.mark.parametrize("name", ["l_over_d_mult", "nose_len_mult"])
def test_shape_gradient_matches_eager_and_finite_difference(name) -> None:
    geom = SuboffAdGeometry(SuboffAdConfig(L=L).grid, {name: 1.0}, device=DEVICE, dtype=DTYPE)
    cfg = SuboffAdConfig(L=L, n_steps=STEPS, device=DEVICE, dtype=DTYPE_NAME)
    p = getattr(geom.params, name)
    assert p.requires_grad
    loss = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg)
    loss.backward()
    g_gemm = p.grad.item()

    geom_e = SuboffAdGeometry(cfg.grid, {name: 1.0}, device=DEVICE, dtype=DTYPE)
    loss_e = suboff_drag_loss(suboff_bare_hull_rollout(geom_e, cfg), cfg)
    loss_e.backward()
    g_eager = getattr(geom_e.params, name).grad.item()
    assert g_gemm == pytest.approx(g_eager, rel=1e-6 if DTYPE == torch.float64 else 1e-3)

    def cd_at(value: float) -> float:
        g = SuboffAdGeometry(cfg.grid, {name: value}, device=DEVICE, dtype=DTYPE)
        with torch.no_grad():
            run = suboff_bare_hull_rollout(g, cfg)
            return float(suboff_drag_loss(run, cfg))

    h = 1e-2
    g_fd = (cd_at(1.0 + h) - cd_at(1.0 - h)) / (2.0 * h)
    assert g_fd != 0.0
    assert g_gemm == pytest.approx(g_fd, rel=5e-2)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="init"):
        SuboffAdConfig(init="warm")
    with pytest.raises(ValueError, match="solver"):
        SuboffAdConfig(solver="fd")
    with pytest.raises(ValueError, match="form"):
        SuboffAdConfig(form="magic")
    with pytest.raises(ValueError, match="weight_mode"):
        SuboffAdConfig(weight_mode="frozen")
    cfg = SuboffAdConfig(L=60.0)
    assert cfg.tau == pytest.approx(0.5 + 3.0 * 0.06 * 60.0 / 1000.0)
    assert (cfg.grid.nx, cfg.grid.ny, cfg.grid.nz) == (360, 126, 126)
