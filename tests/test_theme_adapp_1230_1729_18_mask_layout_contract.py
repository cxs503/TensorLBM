"""Regression tests for the hard-mask tensor-layout contract."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1230_0850_71_roll_step import differentiable_step_gemm_roll


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1729)
    return torch.randn(19, 4, 4, 4, generator=generator, dtype=torch.float64)


def _invalid_masks() -> dict[str, torch.Tensor]:
    shape = (4, 4, 4)
    return {
        "sparse_coo": torch.sparse_coo_tensor(
            torch.tensor([[2], [2], [2]]), torch.tensor([True]), shape, dtype=torch.bool
        ),
        "sparse_csr": torch.sparse_csr_tensor(
            torch.tensor([0, 0, 0, 0, 1]),
            torch.tensor([2]),
            torch.tensor([True]),
            shape,
        ),
        "nested": torch.nested.nested_tensor(
            [torch.zeros((4, 4), dtype=torch.bool) for _ in range(4)]
        ),
    }


def _valid_mask() -> torch.Tensor:
    mask = torch.zeros((4, 4, 4), dtype=torch.bool)
    mask[2, 2, 2] = True
    mask[0, 1, 1] = True
    return mask


def _forward_backward_hvp(*, use_mask: bool) -> tuple[torch.Tensor, ...]:
    f = _state().requires_grad_(True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    mask = _valid_mask()
    kwargs = {"mask": mask} if use_mask else {"weight": (~mask).to(torch.float64)}
    out, probe = differentiable_step_gemm(f, tau, return_probe=True, **kwargs)
    loss = (out.square().mean() + 0.25 * probe.square().mean()) / 19.0
    grads = torch.autograd.grad(loss, (f, tau), create_graph=True)
    generator = torch.Generator().manual_seed(1730)
    direction = torch.randn(f.shape, generator=generator, dtype=f.dtype)
    hvp = torch.autograd.grad((grads[0] * direction).sum(), f)[0]
    return out.detach(), probe.detach(), grads[0].detach(), grads[1].detach(), hvp.detach()


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
@pytest.mark.filterwarnings("ignore:The PyTorch API for nested tensors is in prototype state")
@pytest.mark.parametrize(
    "entrypoint",
    [differentiable_step_gemm, differentiable_step_gemm_roll],
    ids=["reference", "roll"],
)
@pytest.mark.parametrize("collision", ["bgk", "mrt", "cumulant"])
@pytest.mark.parametrize("name", sorted(_invalid_masks()))
def test_non_strided_masks_raise_value_error(name: str, collision: str, entrypoint) -> None:
    mask = _invalid_masks()[name]
    with pytest.raises(ValueError, match="dense strided"):
        entrypoint(_state(), 0.8, mask=mask, collision=collision)


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
@pytest.mark.filterwarnings("ignore:The PyTorch API for nested tensors is in prototype state")
@pytest.mark.parametrize(
    "entrypoint",
    [differentiable_step_gemm, differentiable_step_gemm_roll],
    ids=["reference", "roll"],
)
@pytest.mark.parametrize("name", sorted(_invalid_masks()))
def test_non_strided_masks_are_rejected_before_collision(
    name: str, entrypoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_collision(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("collision reached before mask rejection")

    monkeypatch.setattr("tensorlbm.gemm_step._collide_step", forbidden_collision)
    with pytest.raises(ValueError, match="dense strided"):
        entrypoint(_state(), 0.8, mask=_invalid_masks()[name])


def test_valid_strided_mask_matches_weight_forward_vjp_hvp_bitwise() -> None:
    expected = _forward_backward_hvp(use_mask=False)
    actual = _forward_backward_hvp(use_mask=True)
    for left, right in zip(expected, actual, strict=True):
        assert torch.equal(left, right)


def test_mask_validation_does_not_mutate_state_or_mask() -> None:
    f = _state()
    mask = _valid_mask()
    f_before, mask_before = f.clone(), mask.clone()
    differentiable_step_gemm(f, 0.8, mask=mask)
    assert torch.equal(f, f_before)
    assert torch.equal(mask, mask_before)


def test_non_contiguous_strided_mask_remains_valid() -> None:
    f = _state()
    mask = _valid_mask().permute(1, 0, 2)
    assert mask.layout == torch.strided
    assert not mask.is_contiguous()
    actual = differentiable_step_gemm(f, 0.8, mask=mask)
    expected = differentiable_step_gemm(f, 0.8, mask=mask.contiguous())
    assert torch.equal(actual, expected)
