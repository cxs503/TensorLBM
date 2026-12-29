"""Tests for the portable BF16-to-FP64 accumulation reference operator."""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.kernels import theme_siteadapt_1229_1646_02_bf16_fp64_gemm as op

SHAPES = [
    (1, 1, 1),
    (3, 7, 5),
    (7, 19, 11),
    (19, 31, 13),
    (31, 128, 17),
    (33, 19, 7),
    (5, 129, 3),
    (8, 257, 4),
    (19, 19, 19),
    (2, 31, 1),
    (4, 128, 9),
    (6, 63, 8),
]


def _inputs(shape: tuple[int, int, int], seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    M, K, N = shape
    torch.manual_seed(seed + 1000 * M + 31 * K + N)
    A = torch.randn(M, K, dtype=torch.bfloat16)
    X = torch.randn(K, N, dtype=torch.bfloat16)
    return A, X


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_independent_fsum_reference(shape: tuple[int, int, int]) -> None:
    A, X = _inputs(shape)
    got = op.bf16_mm_fp64(A, X, k_chunk=17)
    ref = op.fsum_reference(A, X)
    assert got.dtype == torch.float64
    assert got.shape == (shape[0], shape[2])
    assert op.relative_max_error(got, ref) <= op.FP64_REL_TOL


def test_fsum_reference_matches_hand_computed_value() -> None:
    A = torch.tensor([[1.0, 2.0, -3.0]], dtype=torch.bfloat16)
    X = torch.tensor([[4.0], [5.0], [6.0]], dtype=torch.bfloat16)
    ref = op.fsum_reference(A, X)
    assert ref.tolist() == [[math.fsum([4.0, 10.0, -18.0])]]


def test_noncontiguous_inputs_are_accepted() -> None:
    torch.manual_seed(11)
    A = torch.randn(19, 58, dtype=torch.bfloat16)[:, ::2]
    X = torch.randn(58, 14, dtype=torch.bfloat16)[::2, :]
    assert not A.is_contiguous() and not X.is_contiguous()
    got = op.bf16_mm_fp64(A, X, k_chunk=7)
    assert op.relative_max_error(got, op.fsum_reference(A, X)) <= op.FP64_REL_TOL


@pytest.mark.parametrize("k_chunk", [1, 7, 32, 128, 1000])
def test_chunk_size_does_not_change_acceptance(k_chunk: int) -> None:
    A, X = _inputs((13, 257, 9))
    got = op.bf16_mm_fp64(A, X, k_chunk=k_chunk)
    assert op.relative_max_error(got, op.fsum_reference(A, X)) <= op.FP64_REL_TOL


def test_out_variant_matches_allocating_variant() -> None:
    A, X = _inputs((9, 63, 5))
    expected = op.bf16_mm_fp64(A, X, k_chunk=16)
    out = torch.full((9, 5), 123.0, dtype=torch.float64)
    returned = op.bf16_mm_fp64_out(A, X, out, k_chunk=16)
    assert returned is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_zero_product_is_exactly_zero() -> None:
    A = torch.zeros((3, 19), dtype=torch.bfloat16)
    X = torch.zeros((19, 4), dtype=torch.bfloat16)
    got = op.bf16_mm_fp64(A, X)
    assert torch.equal(got, torch.zeros((3, 4), dtype=torch.float64))
    assert op.relative_max_error(got, op.fsum_reference(A, X)) == 0.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_rejects_non_bf16_inputs(dtype: torch.dtype) -> None:
    A = torch.ones(2, 3, dtype=dtype)
    X = torch.ones(3, 4, dtype=dtype)
    with pytest.raises(TypeError, match="dtype torch.bfloat16"):
        op.bf16_mm_fp64(A, X)


def test_rejects_non_tensor_input() -> None:
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        op.bf16_mm_fp64([[1.0]], torch.ones(1, 1, dtype=torch.bfloat16))


@pytest.mark.parametrize("ndim", [1, 3])
def test_rejects_non_matrix_input(ndim: int) -> None:
    shape = (3,) * ndim
    with pytest.raises(ValueError, match="2-D matrix"):
        op.bf16_mm_fp64(
            torch.ones(shape, dtype=torch.bfloat16), torch.ones(3, 3, dtype=torch.bfloat16)
        )


def test_rejects_inner_dimension_mismatch() -> None:
    with pytest.raises(ValueError, match="incompatible inner dimensions"):
        op.bf16_mm_fp64(
            torch.ones(2, 3, dtype=torch.bfloat16),
            torch.ones(4, 5, dtype=torch.bfloat16),
        )


@pytest.mark.parametrize("shape", [(0, 3, 4), (2, 0, 4), (2, 3, 0)])
def test_rejects_empty_dimensions(shape: tuple[int, int, int]) -> None:
    M, K, N = shape
    with pytest.raises(ValueError, match="positive"):
        op.bf16_mm_fp64(
            torch.ones(M, K, dtype=torch.bfloat16),
            torch.ones(K, N, dtype=torch.bfloat16),
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_rejects_non_finite_inputs(value: float) -> None:
    A = torch.ones(2, 3, dtype=torch.bfloat16)
    A[0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        op.bf16_mm_fp64(A, torch.ones(3, 4, dtype=torch.bfloat16))


@pytest.mark.parametrize("k_chunk", [0, -1, 1.5, True])
def test_rejects_invalid_chunk_size(k_chunk: object) -> None:
    A, X = _inputs((2, 3, 4))
    with pytest.raises(ValueError, match="positive integer"):
        op.bf16_mm_fp64(A, X, k_chunk=k_chunk)  # type: ignore[arg-type]


def test_rejects_non_cpu_input() -> None:
    A = torch.empty(2, 3, dtype=torch.bfloat16, device="meta")
    X = torch.empty(3, 4, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="CPU"):
        op.bf16_mm_fp64(A, X)


@pytest.mark.parametrize(
    "out",
    [
        torch.empty(2, 4, dtype=torch.float32),
        torch.empty(3, 4, dtype=torch.float64),
        torch.empty(4, 2, dtype=torch.float64).t(),
    ],
    ids=["wrong-dtype", "wrong-shape", "noncontiguous"],
)
def test_out_variant_rejects_invalid_output(out: torch.Tensor) -> None:
    A, X = _inputs((2, 3, 4))
    with pytest.raises((TypeError, ValueError)):
        op.bf16_mm_fp64_out(A, X, out)


def test_out_variant_rejects_non_tensor_output() -> None:
    A, X = _inputs((2, 3, 4))
    with pytest.raises(TypeError, match="out must be a torch.Tensor"):
        op.bf16_mm_fp64_out(A, X, None)  # type: ignore[arg-type]


def test_gradients_are_finite_and_match_fp64_reference() -> None:
    A, X = _inputs((3, 7, 5))
    A.requires_grad_()
    X.requires_grad_()
    probe = torch.randn(3, 5, dtype=torch.float64)
    got = op.bf16_mm_fp64(A, X, k_chunk=3)
    ref = torch.mm(A.to(torch.float64), X.to(torch.float64))
    got_grads = torch.autograd.grad((got * probe).sum(), (A, X))
    ref_grads = torch.autograd.grad((ref * probe).sum(), (A, X))
    for actual, expected in zip(got_grads, ref_grads):
        assert actual.dtype == torch.bfloat16
        assert bool(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_bf16_forward_error_against_unquantized_fp64(shape: tuple[int, int, int]) -> None:
    M, K, N = shape
    torch.manual_seed(101 + 1000 * M + 31 * K + N)
    A64 = torch.randn(M, K, dtype=torch.float64)
    X64 = torch.randn(K, N, dtype=torch.float64)
    got = op.bf16_forward_fp64_mm(A64, X64, k_chunk=17)
    ref = torch.mm(A64, X64)
    assert op.relative_max_error(got, ref) <= op.BF16_FORWARD_REL_TOL


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int64])
def test_forward_wrapper_rejects_unsupported_source_dtype(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match="float32 or torch.float64"):
        op.bf16_forward_fp64_mm(
            torch.ones(2, 3, dtype=dtype),
            torch.ones(3, 4, dtype=torch.float64),
        )


def test_forward_wrapper_rejects_nonfinite_source() -> None:
    A = torch.ones(2, 3, dtype=torch.float64)
    A[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        op.bf16_forward_fp64_mm(A, torch.ones(3, 4, dtype=torch.float64))


def test_forward_wrapper_rejects_bf16_overflow() -> None:
    A = torch.full((1, 1), 1e300, dtype=torch.float64)
    X = torch.ones(1, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite"):
        op.bf16_forward_fp64_mm(A, X)


def test_fsum_gate_detects_ill_conditioned_chunk_cancellation() -> None:
    A = torch.ones(1, 4, dtype=torch.bfloat16)
    X = torch.tensor([[1e16], [1.0], [-1e16], [1.0]], dtype=torch.bfloat16)
    ref = op.fsum_reference(A, X)
    got = op.bf16_mm_fp64(A, X, k_chunk=2)
    assert op.relative_max_error(got, ref) > op.FP64_REL_TOL


def test_relative_error_rejects_non_finite_reference() -> None:
    with pytest.raises(ValueError, match="finite"):
        op.relative_max_error(torch.zeros(1), torch.tensor([float("nan")], dtype=torch.float64))
