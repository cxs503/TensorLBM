"""Regression tests for single-launch small-K mixed dispatch and portable BF16 VJP."""

from __future__ import annotations

from typing import Callable

import pytest
import torch

from tensorlbm.kernels import small_k_gemm as sk
from tensorlbm.mixed_ad import mixed_mm

_LIB = sk.library()
requires_kernel = pytest.mark.skipif(
    _LIB is None, reason="small-K kernel unavailable: " + (sk.last_error() or "unknown")
)


def _legacy_mixed(a: torch.Tensor, x: torch.Tensor, mode: str = "float64") -> torch.Tensor:
    if sk.small_k_mm(a, x) is None:
        return mixed_mm(a, x, mode)
    if mode == "float64":
        return sk._SmallKMM.apply(a, x)
    if (
        mode not in ("float32", "bfloat16")
        or a.requires_grad
        or a.dtype != torch.float64
        or x.dtype != torch.float64
    ):
        return mixed_mm(a, x, mode)
    return sk._SmallKMixedMM.apply(a, x, mode)


def _counted(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, int]:
    original = sk._launch
    calls = 0

    def counted(a: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> bool:
        nonlocal calls
        calls += 1
        return original(a, x, out)

    sk._launch = counted
    try:
        value = fn()
    finally:
        sk._launch = original
    return value, calls


def _counted_error(fn: Callable[[], object]) -> tuple[Exception, int]:
    original = sk._launch
    calls = 0

    def counted(a: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> bool:
        nonlocal calls
        calls += 1
        return original(a, x, out)

    sk._launch = counted
    try:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - the exact public failure is under test
            return exc, calls
        raise AssertionError("expected the call to fail")
    finally:
        sk._launch = original


def _inputs(seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    return torch.randn(19, 19, dtype=torch.float64), torch.randn(19, 64, dtype=torch.float64)


@requires_kernel
@pytest.mark.parametrize("mode", ["float64", "float32", "bfloat16"])
def test_supported_dispatch_launches_kernel_once(mode: str) -> None:
    a, x = _inputs()
    got, calls = _counted(lambda: sk.small_k_mm_mixed(a, x, mode))
    expected, legacy_calls = _counted(lambda: _legacy_mixed(a, x, mode))
    assert calls == 1
    assert legacy_calls == 2
    assert torch.equal(got, expected)


@requires_kernel
@pytest.mark.parametrize("mode", ["float64", "float32"])
def test_gradient_is_bitwise_equal_to_legacy(mode: str) -> None:
    a, x = _inputs(11)
    x_current = x.clone().requires_grad_()
    x_legacy = x.clone().requires_grad_()
    probe = torch.randn_like(x_current)
    (grad_current,) = torch.autograd.grad(
        sk.small_k_mm_mixed(a, x_current, mode), x_current, probe
    )
    (grad_legacy,) = torch.autograd.grad(_legacy_mixed(a, x_legacy, mode), x_legacy, probe)
    assert torch.equal(grad_current, grad_legacy)


@requires_kernel
def test_bfloat16_gradient_matches_fp32_accumulation_reference() -> None:
    a, x = _inputs(13)
    x = x.requires_grad_()
    probe = torch.randn_like(x)
    (grad,) = torch.autograd.grad(sk.small_k_mm_mixed(a, x, "bfloat16"), x, probe)
    reference = torch.mm(a.t().bfloat16().float(), probe.bfloat16().float())
    assert grad.dtype == torch.float64
    assert torch.equal(grad, reference)


@requires_kernel
def test_unsupported_shape_falls_back_without_launch() -> None:
    torch.manual_seed(17)
    a = torch.randn(33, 19, dtype=torch.float64)
    x = torch.randn(19, 64, dtype=torch.float64)
    got, calls = _counted(lambda: sk.small_k_mm_mixed(a, x, "float64"))
    assert calls == 0
    assert torch.equal(got, mixed_mm(a, x, "float64"))


@requires_kernel
def test_invalid_mode_fails_closed_without_launch() -> None:
    a, x = _inputs(19)
    exc, calls = _counted_error(lambda: sk.small_k_mm_mixed(a, x, "invalid"))
    assert isinstance(exc, ValueError)
    assert str(exc) == "invalid"
    assert calls == 0


@requires_kernel
def test_learnable_left_matrix_falls_back_without_launch() -> None:
    a, x = _inputs(23)
    a.requires_grad_()
    exc, calls = _counted_error(lambda: sk.small_k_mm_mixed(a, x, "float32"))
    assert isinstance(exc, ValueError)
    assert "constant FP64" in str(exc)
    assert calls == 0


@requires_kernel
def test_noncontiguous_supported_inputs_launch_once() -> None:
    torch.manual_seed(29)
    a = torch.randn(19, 29, dtype=torch.float64)[:, :19]
    x = torch.randn(19, 64, 2, dtype=torch.float64)[:, :, 0]
    assert not a.is_contiguous() and not x.is_contiguous()
    got, calls = _counted(lambda: sk.small_k_mm_mixed(a, x, "float64"))
    assert calls == 1
    assert torch.equal(got, torch.mm(a, x))


@requires_kernel
def test_float32_input_contract_is_preserved() -> None:
    torch.manual_seed(31)
    a = torch.randn(19, 19, dtype=torch.float32)
    x = torch.randn(19, 64, dtype=torch.float32)
    got, calls = _counted(lambda: sk.small_k_mm_mixed(a, x, "float64"))
    assert calls == 1
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.mm(a, x))


@requires_kernel
def test_disabled_kernel_falls_back_without_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TENSORLBM_SMALL_K_GEMM", "0")
    monkeypatch.setattr(sk, "_lib", None)
    monkeypatch.setattr(sk, "_tried", False)
    monkeypatch.setattr(sk, "_error", None)
    a, x = _inputs(41)
    got, calls = _counted(lambda: sk.small_k_mm_mixed(a, x, "float64"))
    assert calls == 0
    assert torch.equal(got, mixed_mm(a, x, "float64"))


def test_portable_bf16_mm_fp32_matches_fp32_reference() -> None:
    from tensorlbm.mixed_ad import bf16_mm_fp32

    torch.manual_seed(37)
    a = torch.randn(19, 29, dtype=torch.bfloat16)
    b = torch.randn(29, 73, dtype=torch.bfloat16)
    got = bf16_mm_fp32(a, b)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.mm(a.float(), b.float()))


def test_portable_bf16_mm_fp32_rejects_non_tensors() -> None:
    from tensorlbm.mixed_ad import bf16_mm_fp32

    with pytest.raises(TypeError, match="bfloat16"):
        bf16_mm_fp32([[1.0]], torch.ones(1, 1, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_portable_bf16_mm_fp32_rejects_other_dtypes(dtype: torch.dtype) -> None:
    from tensorlbm.mixed_ad import bf16_mm_fp32

    with pytest.raises(TypeError, match="bfloat16"):
        bf16_mm_fp32(torch.ones(2, 3, dtype=dtype), torch.ones(3, 4, dtype=dtype))
