"""Regression tests for the differentiable SUBOFF drag normalisation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import spawn_sharded

L = 12.0
STEPS = 2
THREADS = 2
FD_STEP = 1e-5
REL_TOL = 1e-5


def _config(**overrides) -> SuboffAdConfig:
    values = dict(
        L=L,
        n_steps=STEPS,
        device="cpu",
        dtype="float64",
        solver="gemm",
        form="split",
        checkpoint=False,
    )
    values.update(overrides)
    return SuboffAdConfig(**values)


def _single_process() -> tuple[float, float, float, torch.Tensor]:
    """Return fixed loss/gradient, detached-normalisation gradient, and mean force."""
    torch.set_num_threads(THREADS)
    cfg = _config()
    geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    fx = torch.stack([obstacle_force(p, 1.0 - run.weight)[0] for p in run.probes]).mean()
    legacy_loss = cfg.drag_coefficient(fx)
    r = geom.params.r_over_l
    fixed_grad = torch.autograd.grad(loss, r, retain_graph=True)[0]
    legacy_grad = torch.autograd.grad(legacy_loss, r)[0]
    return float(loss), float(fixed_grad), float(legacy_grad), fx.detach()


def _central_difference() -> float:
    """Total derivative: perturb both the geometry and the Cd normalisation."""
    torch.set_num_threads(THREADS)
    cfg0 = _config()
    r0 = float(SuboffAdGeometry(cfg0.grid, {}, device="cpu", dtype=torch.float64).params.r_over_l)

    def loss_at(value: float) -> float:
        cfg = _config(mults={"r_over_l": value})
        geom = SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=torch.float64)
        with torch.no_grad():
            return float(suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg))

    return (loss_at(r0 + FD_STEP) - loss_at(r0 - FD_STEP)) / (2.0 * FD_STEP)


def _rel(actual: float, expected: float) -> float:
    return abs(actual - expected) / abs(expected)


def test_tensor_normalisation_keeps_the_denominator_gradient() -> None:
    cfg = _config()
    fx = torch.tensor(2.0, dtype=torch.float64)
    r = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    cd = cfg.drag_coefficient(fx, r_over_l=r)
    grad = torch.autograd.grad(cd, r)[0]
    assert torch.allclose(grad, -cd.detach() / r.detach(), rtol=0.0, atol=1e-15)


def test_single_process_total_derivative_matches_central_difference() -> None:
    loss, fixed_grad, legacy_grad, fx = _single_process()
    legacy_loss = _config().drag_coefficient(fx)
    assert loss == float(legacy_loss)  # forward value is unchanged bit for bit
    fd = _central_difference()
    assert fd < 0.0
    assert legacy_grad > 0.0  # the pre-fix graph saw only the force numerator
    assert _rel(legacy_grad, fd) > 1.0
    assert _rel(fixed_grad, fd) <= REL_TOL


@pytest.mark.slow
def test_two_rank_gloo_total_derivative_matches_single_process(tmp_path: Path) -> None:
    _cfg = _config()
    record = spawn_sharded(
        {
            "L": L,
            "n_steps": STEPS,
            "device": "cpu",
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "checkpoint": False,
            "mults": {},
        },
        2,
        str(tmp_path / "sharded"),
        threads=THREADS,
        timeout_s=100,
    )
    loss, fixed_grad, _, _ = _single_process()
    assert _rel(float(record["loss"]), loss) <= 1e-10
    assert _rel(float(record["grads"]["r_over_l"]), fixed_grad) <= 1e-9
    assert record["grads"]["r_over_l"] < 0.0
