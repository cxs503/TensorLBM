"""Regression coverage for the finalized GEMM AD robustness merge seam."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SHAPE = (3, 3, 3)
TAU = 0.8


def _state(dtype: torch.dtype) -> torch.Tensor:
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
@pytest.mark.parametrize("value", [-0.1, 0.0, 2.0, 2.1, float("nan"), float("inf")])
def test_invalid_scalar_rate_fails_closed(collision: str, key: str, value: float) -> None:
    with pytest.raises(
        ValueError,
        match=rf"{key} (?:must be finite|must be greater than 0 and less than 2)",
    ):
        differentiable_step_gemm(
            _state(torch.float64),
            TAU,
            collision=collision,
            collision_rates={key: value},
        )


@pytest.mark.parametrize(
    ("collision", "key"),
    [("mrt", "s_e"), ("cumulant", "omega_b")],
)
def test_non_scalar_tensor_rate_fails_closed(collision: str, key: str) -> None:
    rate = torch.tensor([1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match=rf"{key} must be a scalar tensor or float"):
        differentiable_step_gemm(
            _state(torch.float64),
            TAU,
            collision=collision,
            collision_rates={key: rate},
        )


@pytest.mark.parametrize(
    "mask",
    [
        [[[False for _ in range(3)] for _ in range(3)] for _ in range(3)],
        torch.zeros((2, 3, 3), dtype=torch.bool),
        torch.zeros((3, 1, 3), dtype=torch.bool),
    ],
    ids=["non_tensor", "wrong_z_shape", "wrong_y_shape"],
)
def test_invalid_hard_mask_fails_closed(mask: object) -> None:
    with pytest.raises(ValueError, match="mask"):
        differentiable_step_gemm(_state(torch.float64), TAU, mask)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_default_float64_backward_preserves_population_dtype(dtype: torch.dtype) -> None:
    f = _state(dtype).requires_grad_()
    out = differentiable_step_gemm(f, TAU, collision="bgk", backward_precision="float64")
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    (gradient,) = torch.autograd.grad(out.sum(), f)
    assert gradient.dtype == dtype
    assert torch.isfinite(gradient).all()


def test_float32_mixed_precision_bgk_backward_is_finite() -> None:
    f = _state(torch.float64).requires_grad_()
    out = differentiable_step_gemm(f, TAU, collision="bgk", backward_precision="float32")
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()
    (gradient,) = torch.autograd.grad(out.sum(), f)
    assert gradient.dtype == torch.float64
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("collision", ["mrt", "cumulant"])
@pytest.mark.parametrize("mode", ["float32", "bfloat16"])
def test_non_bgk_rejects_mixed_precision(collision: str, mode: str) -> None:
    with pytest.raises(ValueError, match="backward_precision must be 'float64'"):
        differentiable_step_gemm(
            _state(torch.float64),
            TAU,
            collision=collision,
            backward_precision=mode,
        )


@pytest.mark.parametrize("mode", ["float32", "bfloat16"])
def test_mixed_precision_rejects_float32_populations(mode: str) -> None:
    with pytest.raises(ValueError, match="requires float64 populations"):
        differentiable_step_gemm(
            _state(torch.float32),
            TAU,
            collision="bgk",
            backward_precision=mode,
        )
