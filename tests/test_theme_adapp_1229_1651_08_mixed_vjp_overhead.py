"""Correctness and hot-path regressions for the mixed-precision VJP wrapper."""

from __future__ import annotations

import pytest
import torch

from tensorlbm.mixed_ad import mixed_mm


class _LegacyMixedMM(torch.autograd.Function):
    """Pre-optimization implementation retained as an independent A/B reference."""

    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        with torch.autocast(device_type=g.device.type, enabled=False):
            dx = torch.mm(a.T.float(), g.float())
        return None, dx.to(torch.float64), None


def _legacy_mixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _LegacyMixedMM.apply(a, x)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1651)
    a = torch.randn(4, 19, generator=generator, dtype=torch.float64)
    x = torch.randn(19, 64, generator=generator, dtype=torch.float64).requires_grad_()
    probe = torch.randn(4, 64, generator=generator, dtype=torch.float64)
    return a, x, probe


def _forward_and_grad(fn, a: torch.Tensor, x: torch.Tensor, probe: torch.Tensor):
    y = fn(a, x)
    (dx,) = torch.autograd.grad(y, x, probe)
    return y, dx


def test_non_autocast_forward_and_vjp_are_bitwise_identical() -> None:
    a, x, probe = _inputs()
    expected = _forward_and_grad(_legacy_mixed_mm, a, x, probe)
    actual = _forward_and_grad(lambda a, x: mixed_mm(a, x, "float32"), a, x, probe)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_non_autocast_hot_path_does_not_create_autocast_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_autocast(*args, **kwargs):
        raise AssertionError("non-autocast VJP must not construct an autocast context")

    monkeypatch.setattr(torch, "autocast", forbidden_autocast)
    a, x, probe = _inputs()
    y, dx = _forward_and_grad(lambda a, x: mixed_mm(a, x, "float32"), a, x, probe)
    assert y.dtype == torch.float64
    assert dx.dtype == torch.float64
    assert torch.isfinite(y).all()
    assert torch.isfinite(dx).all()


@pytest.mark.parametrize("backward_inside_autocast", [False, True])
def test_cpu_autocast_forward_and_vjp_are_bitwise_identical(
    backward_inside_autocast: bool,
) -> None:
    a, x, probe = _inputs()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        expected_y = _legacy_mixed_mm(a, x)
        actual_y = mixed_mm(a, x, "float32")
        assert expected_y.dtype == actual_y.dtype == torch.float64
        if backward_inside_autocast:
            expected_dx = torch.autograd.grad(expected_y, x, probe, retain_graph=True)[0]
            actual_dx = torch.autograd.grad(actual_y, x, probe)[0]
    if not backward_inside_autocast:
        expected_dx = torch.autograd.grad(expected_y, x, probe, retain_graph=True)[0]
        actual_dx = torch.autograd.grad(actual_y, x, probe)[0]
    assert torch.equal(actual_y, expected_y)
    assert torch.equal(actual_dx, expected_dx)
    assert actual_dx.dtype == torch.float64


def test_float64_mode_remains_the_plain_torch_path() -> None:
    a, x, probe = _inputs()
    expected_y = torch.mm(a, x)
    expected_dx = torch.autograd.grad(expected_y, x, probe)[0]
    actual = _forward_and_grad(lambda a, x: mixed_mm(a, x, "float64"), a, x, probe)
    assert torch.equal(actual[0], expected_y)
    assert torch.equal(actual[1], expected_dx)


@pytest.mark.parametrize(
    "shape",
    [(4, 19, 64), (4, 19, 4096), (19, 29, 1000), (19, 6, 4096), (3, 5, 7), (1, 1, 1)],
)
def test_linear_layout_vjp_is_bitwise_identical_across_shapes(
    shape: tuple[int, int, int],
) -> None:
    rows, inner, cols = shape
    generator = torch.Generator().manual_seed(rows * 1000 + inner * 10 + cols)
    a = torch.randn(rows, inner, generator=generator, dtype=torch.float64)
    x = torch.randn(inner, cols, generator=generator, dtype=torch.float64).requires_grad_()
    probe = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    expected = _forward_and_grad(_legacy_mixed_mm, a, x, probe)
    actual = _forward_and_grad(lambda a, x: mixed_mm(a, x, "float32"), a, x, probe)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_noncontiguous_inputs_remain_bitwise_identical() -> None:
    generator = torch.Generator().manual_seed(1652)
    a = torch.randn(19, 4, generator=generator, dtype=torch.float64).transpose(0, 1)
    x = (
        torch.randn(64, 19, generator=generator, dtype=torch.float64)
        .transpose(0, 1)
        .requires_grad_()
    )
    probe = torch.randn(64, 4, generator=generator, dtype=torch.float64).transpose(0, 1)
    assert not a.is_contiguous() and not x.is_contiguous() and not probe.is_contiguous()
    expected = _forward_and_grad(_legacy_mixed_mm, a, x, probe)
    actual = _forward_and_grad(lambda a, x: mixed_mm(a, x, "float32"), a, x, probe)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_forward_only_call_does_not_convert_the_left_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_float(self, *args, **kwargs):
        raise AssertionError("forward-only mixed VJP must not cast the left matrix")

    monkeypatch.setattr(torch.Tensor, "float", forbidden_float)
    a, x, _probe = _inputs()
    with torch.no_grad():
        y = mixed_mm(a, x.detach(), "float32")
    assert y.dtype == torch.float64
    assert torch.equal(y, torch.mm(a, x.detach()))


def test_mutating_the_left_matrix_before_backward_still_raises() -> None:
    a, x, probe = _inputs()
    y = mixed_mm(a, x, "float32")
    with torch.no_grad():
        a.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(y, x, probe)
