"""Finalized GEMM geometry and collision-rate input contract regressions."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SHAPE = (2, 3, 4)
TAU = 0.8


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    rho = torch.ones(SHAPE, dtype=dtype)
    zero = torch.zeros_like(rho)
    return equilibrium3d(rho, 0.02 * rho, 0.01 * rho, zero)


@pytest.mark.parametrize(
    ("collision", "key"),
    [("mrt", "s_e"), ("cumulant", "omega_b")],
)
def test_boolean_tensor_collision_rate_fails_closed(collision: str, key: str) -> None:
    with pytest.raises(ValueError, match="real-valued"):
        differentiable_step_gemm(
            _state(),
            TAU,
            collision=collision,
            collision_rates={key: torch.tensor(True)},
        )


@pytest.mark.parametrize(
    ("collision", "key"),
    [("mrt", "s_e"), ("cumulant", "omega_b")],
)
def test_complex_tensor_collision_rate_fails_closed(collision: str, key: str) -> None:
    with pytest.raises(ValueError, match="real-valued"):
        differentiable_step_gemm(
            _state(),
            TAU,
            collision=collision,
            collision_rates={key: torch.tensor(1.0 + 0.25j, dtype=torch.complex128)},
        )


def test_broadcastable_weight_shape_fails_closed() -> None:
    with pytest.raises(ValueError, match="fluid weight must have shape"):
        differentiable_step_gemm(
            _state(),
            TAU,
            weight=torch.ones((1, SHAPE[1], SHAPE[2]), dtype=torch.float64),
        )


def test_non_boolean_mask_fails_closed() -> None:
    with pytest.raises(ValueError, match="mask must have dtype torch.bool"):
        differentiable_step_gemm(
            _state(),
            TAU,
            mask=torch.zeros(SHAPE, dtype=torch.float64),
        )


def test_complex_weight_fails_closed() -> None:
    with pytest.raises(ValueError, match="fluid weight must be a real floating-point tensor"):
        differentiable_step_gemm(
            _state(),
            TAU,
            weight=torch.ones(SHAPE, dtype=torch.complex128),
        )


def test_valid_full_grid_weight_matches_periodic_chain() -> None:
    f = _state()
    periodic = differentiable_step_gemm(f, TAU)
    weighted = differentiable_step_gemm(
        f,
        TAU,
        weight=torch.ones(SHAPE, dtype=torch.float64),
    )
    assert weighted.dtype == periodic.dtype == torch.float64
    assert torch.equal(weighted, periodic)
    assert bool(torch.isfinite(weighted).all())


def test_valid_hard_mask_matches_periodic_chain_and_fluid_weight() -> None:
    f = _state()
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    periodic = differentiable_step_gemm(f, TAU)
    from_mask = differentiable_step_gemm(f, TAU, mask=mask)
    from_weight = differentiable_step_gemm(
        f,
        TAU,
        weight=(~mask).to(torch.float64),
    )
    assert torch.equal(from_mask, periodic)
    assert torch.equal(from_mask, from_weight)


def test_valid_patterned_geometry_matches_hard_mask_result() -> None:
    f = _state()
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    mask[0, :, 0] = True
    mask[1, 1, 1] = True
    from_mask = differentiable_step_gemm(f, TAU, mask=mask)
    from_weight = differentiable_step_gemm(
        f,
        TAU,
        weight=(~mask).to(torch.float64),
    )
    assert torch.equal(from_mask, from_weight)
    assert bool(torch.isfinite(from_mask).all())
