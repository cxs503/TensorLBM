"""Regression tests for the roll-stream hard-mask input contract."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1230_0850_71_roll_step import differentiable_step_gemm_roll


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1711)
    return torch.randn(19, 4, 4, 4, generator=generator, dtype=torch.float64)


def _invalid_masks() -> dict[str, Any]:
    shape = (4, 4, 4)
    return {
        "float_zero": torch.zeros(shape, dtype=torch.float64),
        "float_nan": torch.full(shape, float("nan"), dtype=torch.float64),
        "integer": torch.zeros(shape, dtype=torch.int64),
        "broadcast_wrong_shape": torch.zeros((1, 4, 4), dtype=torch.bool),
        "wrong_ndim": torch.zeros((1, 4, 4, 4), dtype=torch.bool),
        "python_list": [[[False for _ in range(4)] for _ in range(4)] for _ in range(4)],
        "numpy_array": np.zeros(shape, dtype=np.bool_),
        "wrong_device_meta": torch.zeros(shape, dtype=torch.bool, device="meta"),
    }


def _valid_masks() -> dict[str, torch.Tensor]:
    empty = torch.zeros((4, 4, 4), dtype=torch.bool)
    interior = empty.clone()
    interior[2, 2, 2] = True
    boundary = empty.clone()
    boundary[0, 2, 2] = True
    return {"empty": empty, "interior": interior, "boundary": boundary}


def _loss(out: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (out.square().mean() + 0.25 * probe.square().mean()) / 19.0


def _forward_backward(fn: Any, f0: torch.Tensor, mask: torch.Tensor):
    f = f0.clone().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out, probe = fn(f, tau, mask=mask, return_probe=True)
    grads = torch.autograd.grad(_loss(out, probe), (f, tau))
    return out.detach(), probe.detach(), tuple(g.detach() for g in grads)


def _hvp(fn: Any, f0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    f = f0.clone().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out, probe = fn(f, tau, mask=mask, return_probe=True)
    grad = torch.autograd.grad(_loss(out, probe), f, create_graph=True)[0]
    generator = torch.Generator().manual_seed(1712)
    direction = torch.randn(f.shape, generator=generator, dtype=f.dtype)
    return torch.autograd.grad((grad * direction).sum(), f)[0].detach()


@pytest.mark.parametrize("name", sorted(_invalid_masks()))
def test_invalid_hard_mask_contract_matches_reference(name: str) -> None:
    f = _state()
    mask = _invalid_masks()[name]
    with pytest.raises(ValueError, match="mask"):
        differentiable_step_gemm(f, 0.8, mask=mask)
    with pytest.raises(ValueError, match="mask"):
        differentiable_step_gemm_roll(f, 0.8, mask=mask)


@pytest.mark.parametrize("name", sorted(_valid_masks()))
def test_valid_hard_mask_forward_and_vjp_are_bitwise(name: str) -> None:
    f = _state()
    mask = _valid_masks()[name]
    expected = _forward_backward(differentiable_step_gemm, f, mask)
    actual = _forward_backward(differentiable_step_gemm_roll, f, mask)
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])
    for left, right in zip(expected[2], actual[2], strict=True):
        assert torch.equal(left, right)


@pytest.mark.parametrize("name", sorted(_valid_masks()))
def test_valid_hard_mask_hvp_is_bitwise(name: str) -> None:
    f = _state()
    mask = _valid_masks()[name]
    expected = _hvp(differentiable_step_gemm, f, mask)
    actual = _hvp(differentiable_step_gemm_roll, f, mask)
    assert torch.equal(expected, actual)


def test_invalid_mask_is_rejected_before_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    import tensorlbm.theme_adapp_1230_0850_71_roll_step as roll_module

    def forbidden_collision(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("invalid mask must be rejected before collision")

    monkeypatch.setattr(roll_module._gs, "_collide_step", forbidden_collision)
    with pytest.raises(ValueError, match="mask must have dtype torch.bool"):
        differentiable_step_gemm_roll(
            _state(), 0.8, mask=torch.zeros((4, 4, 4), dtype=torch.float64)
        )
