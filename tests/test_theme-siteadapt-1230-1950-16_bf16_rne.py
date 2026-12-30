"""Regression tests for exact FP64-to-BF16 round-half-even quantization."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorlbm.kernels.theme_siteadapt_1229_1646_02_bf16_fp64_gemm import (
    _quantize_bf16_rne,
    bf16_forward_fp64_mm,
    bf16_mm_fp64,
)

_AUDIT_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme-siteadapt-1230-1950-16_bf16_rne_audit.py"
)


def _load_audit():
    spec = importlib.util.spec_from_file_location("bf16_rne_audit", _AUDIT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit():
    return _load_audit()


def _bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.uint16).to(torch.int64)


@pytest.mark.parametrize(
    "probe",
    _load_audit()._known_probes(),
    ids=lambda probe: probe["name"],
)
def test_known_probes_match_exact_bits(probe: dict) -> None:
    value = torch.tensor([probe["source"]], dtype=torch.float64)
    got = int(_bits(_quantize_bf16_rne(value))[0])
    assert got == probe["expected_bits"]


def test_every_finite_bf16_pattern_is_idempotent(audit) -> None:
    value, expected = audit._all_finite_bf16()
    got = _bits(_quantize_bf16_rne(value))
    assert value.numel() == 65_280
    assert int((got != expected).sum()) == 0


def test_every_adjacent_bf16_midpoint_uses_ties_to_even(audit) -> None:
    value, expected = audit._all_midpoints()
    got = _bits(_quantize_bf16_rne(value))
    assert value.numel() == 65_278
    assert int((got != expected).sum()) == 0


def test_near_midpoint_band_matches_scalar_reference(audit) -> None:
    value = audit._midpoint_band(audit.MIDPOINT_BAND_COUNT)
    expected = torch.tensor(
        [audit.scalar_bf16_bits(float(item)) for item in value.tolist()],
        dtype=torch.int64,
    )
    got = _bits(_quantize_bf16_rne(value))
    assert int((got != expected).sum()) == 0


def test_random_fp64_bit_patterns_match_scalar_reference(audit) -> None:
    value = audit._random_fp64(audit.RANDOM_FP64_COUNT)
    expected = torch.tensor(
        [audit.scalar_bf16_bits(float(item)) for item in value.tolist()],
        dtype=torch.int64,
    )
    got = _bits(_quantize_bf16_rne(value))
    assert int((got != expected).sum()) == 0


def test_fp32_path_is_bitwise_unchanged(audit) -> None:
    value = audit._random_fp32(audit.RANDOM_FP32_COUNT)
    legacy = _bits(value.to(torch.bfloat16))
    fixed = _bits(_quantize_bf16_rne(value))
    assert int((fixed != legacy).sum()) == 0


def test_wrapper_known_source_and_gradients(audit) -> None:
    source = 1.0 + 3 * 2.0**-8 - 2.0**-30
    left = torch.tensor([[source]], dtype=torch.float64, requires_grad=True)
    right = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
    output = bf16_forward_fp64_mm(left, right)
    grad_left, grad_right = torch.autograd.grad(output.sum(), (left, right))
    expected = torch.tensor(
        audit.scalar_bf16_bits(source), dtype=torch.int16
    ).view(torch.bfloat16).to(torch.float64)
    assert float(output.item()) == float(expected.item())
    assert grad_left.dtype == torch.float64 and grad_right.dtype == torch.float64
    assert float(grad_left.item()) == 1.0
    assert float(grad_right.item()) == float(expected.item())


def test_wrapper_rejects_overflow_after_exact_rounding() -> None:
    source = 2.0**128 - 2.0**119
    with pytest.raises(ValueError, match="finite"):
        bf16_forward_fp64_mm(
            torch.tensor([[source]], dtype=torch.float64),
            torch.ones((1, 1), dtype=torch.float64),
        )


def test_wrapper_accepts_noncontiguous_inputs() -> None:
    generator = torch.Generator().manual_seed(17)
    left = torch.randn(19, 10, generator=generator, dtype=torch.float64)[:, ::2]
    right = torch.randn(10, 7, generator=generator, dtype=torch.float64)[::2, :]
    assert not left.is_contiguous() and not right.is_contiguous()
    got = bf16_forward_fp64_mm(left, right, k_chunk=2)
    expected = bf16_mm_fp64(
        _quantize_bf16_rne(left), _quantize_bf16_rne(right), k_chunk=2
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_fp32_wrapper_gradient_dtype_and_value() -> None:
    source = 1.0 + 3 * 2.0**-8
    left = torch.tensor([[source]], dtype=torch.float32, requires_grad=True)
    right = torch.ones((1, 1), dtype=torch.float32, requires_grad=True)
    output = bf16_forward_fp64_mm(left, right)
    grad_left, grad_right = torch.autograd.grad(output.sum(), (left, right))
    expected = left.detach().to(torch.bfloat16).to(torch.float32)
    assert grad_left.dtype == torch.float32 and grad_right.dtype == torch.float32
    assert float(grad_left.item()) == 1.0
    assert float(grad_right.item()) == float(expected.item())
