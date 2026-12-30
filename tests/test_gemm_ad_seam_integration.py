"""Integration regressions for the GEMM AD validation seam."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SHAPE = (3, 3, 3)
TAU = 0.8


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1907)
    rho = torch.ones(SHAPE, dtype=dtype)
    ux = 0.01 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    uy = 0.005 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    uz = 0.002 * torch.rand(SHAPE, generator=generator, dtype=dtype)
    return equilibrium3d(rho, ux, uy, uz)


@pytest.mark.parametrize(
    ("collision", "key"),
    [("mrt", "s_e"), ("cumulant", "omega_b")],
)
@pytest.mark.parametrize("value", [0.2, 1.0, 1.8])
def test_valid_scalar_rates_step_and_match_tensor_rates(
    collision: str, key: str, value: float
) -> None:
    scalar = differentiable_step_gemm(
        _state(),
        TAU,
        collision=collision,
        collision_rates={key: value},
    )
    tensor = differentiable_step_gemm(
        _state(),
        TAU,
        collision=collision,
        collision_rates={key: torch.tensor(value, dtype=torch.float64)},
    )
    assert torch.isfinite(scalar).all()
    assert torch.equal(scalar, tensor)


@pytest.mark.parametrize("container", [list, tuple], ids=["list", "tuple"])
@pytest.mark.parametrize(
    "value",
    [-0.1, 0.0, 2.0, 2.1, float("inf"), float("nan"), True, 1.0 + 2.0j, 1.0],
    ids=["negative", "zero", "two", "above_two", "inf", "nan", "bool", "complex", "valid"],
)
def test_sequence_rate_values_fail_closed(container: type, value: object) -> None:
    with pytest.raises(ValueError, match="s_e"):
        differentiable_step_gemm(
            _state(),
            TAU,
            collision="mrt",
            collision_rates={"s_e": container([value])},
        )


@pytest.mark.parametrize("container", [list, tuple], ids=["list", "tuple"])
def test_sequence_rate_mappings_fail_closed(container: type) -> None:
    with pytest.raises(ValueError, match="collision_rates must be a dict"):
        differentiable_step_gemm(
            _state(),
            TAU,
            collision="mrt",
            collision_rates=container([("s_e", 1.0)]),
        )


@pytest.mark.parametrize("collision", ["bgk", "mrt", "cumulant"])
def test_valid_mask_matches_weight_and_preserves_float64_ad(collision: str) -> None:
    f = _state().requires_grad_()
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    mask[1:, 1:, 1:] = True
    out_mask = differentiable_step_gemm(f, TAU, mask, collision=collision)
    out_weight = differentiable_step_gemm(
        f,
        TAU,
        weight=(~mask).to(torch.float64),
        collision=collision,
    )
    assert out_mask.dtype == torch.float64
    assert torch.equal(out_mask, out_weight)
    (gradient,) = torch.autograd.grad(out_mask.sum(), f)
    assert gradient.dtype == torch.float64
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_valid_mask_preserves_population_dtype_and_gradient(dtype: torch.dtype) -> None:
    f = _state(dtype).requires_grad_()
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    out = differentiable_step_gemm(f, TAU, mask, backward_precision="float64")
    assert out.dtype == dtype
    (gradient,) = torch.autograd.grad(out.sum(), f)
    assert gradient.dtype == dtype
    assert torch.isfinite(gradient).all()
