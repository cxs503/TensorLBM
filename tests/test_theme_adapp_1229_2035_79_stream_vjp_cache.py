"""Regression tests for cached differentiable streaming metadata."""

from __future__ import annotations

import copy

import pytest
import torch

import tensorlbm._lattice3d_primitives as primitives
import tensorlbm.gemm_step as gemm_step
from tensorlbm.gemm_step import SHIFTS
from tools.theme_adapp_1229_2035_79_stream_vjp_cache import (
    MAX_FD_REL,
    MIN_REDUCTION,
    _legacy_gemm_tables,
    render_markdown,
    run_benchmark,
    verify_payload,
)

SHIFT_KEY = tuple(tuple(int(v) for v in shift) for shift in SHIFTS)


@pytest.fixture(autouse=True)
def _clear_stream_caches():
    primitives.stream_shift_pieces_cached.cache_clear()
    primitives._stream_tables_cached.cache_clear()
    yield
    primitives.stream_shift_pieces_cached.cache_clear()
    primitives._stream_tables_cached.cache_clear()


def _legacy_stream(f: torch.Tensor):
    tables = primitives.stream_shift_pieces(tuple(f.shape[1:]), SHIFT_KEY)
    return primitives._StreamPermute.apply(f, tables, primitives._inverse(tables))


def _assert_no_tensor(value) -> None:
    assert not isinstance(value, torch.Tensor)
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_tensor(item)


def test_cached_forward_tables_reuse_equal_keys():
    first = primitives.stream_shift_pieces_cached((4, 5, 6), SHIFT_KEY)
    second = primitives.stream_shift_pieces_cached((4, 5, 6), SHIFT_KEY)
    assert first is second
    assert primitives.stream_shift_pieces_cached.cache_info().hits == 1


def test_cached_forward_and_inverse_tables_are_metadata_only():
    tables, inverse = primitives._stream_tables_cached((4, 5, 6), SHIFT_KEY)
    _assert_no_tensor(tables)
    _assert_no_tensor(inverse)
    assert primitives._stream_tables_cached.cache_info().maxsize == 128


@pytest.mark.parametrize("shape", [(3, 3, 3), (4, 5, 6), (6, 6, 6)])
def test_stream_permute_matches_legacy_bitwise(shape):
    generator = torch.Generator().manual_seed(100 + shape[0])
    f = torch.rand((19, *shape), generator=generator, dtype=torch.float64)
    expected = _legacy_stream(f)
    actual = primitives.stream_permute(f, SHIFTS)
    assert torch.equal(actual, expected)
    assert primitives._stream_tables_cached.cache_info().misses == 1


@pytest.mark.parametrize("shape", [(4, 5, 6), (6, 6, 6)])
def test_stream_vjp_matches_legacy_bitwise(shape):
    generator = torch.Generator().manual_seed(200 + shape[0])
    f = torch.rand((19, *shape), generator=generator, dtype=torch.float64, requires_grad=True)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    expected = _legacy_stream(f)
    actual = primitives.stream_permute(f, SHIFTS)
    (expected_grad,) = torch.autograd.grad(expected, f, cotangent)
    (actual_grad,) = torch.autograd.grad(actual, f, cotangent)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)


@pytest.mark.parametrize("shape", [(4, 5, 6), (6, 6, 6)])
def test_stream_double_backward_matches_legacy_bitwise(shape):
    generator = torch.Generator().manual_seed(300 + shape[0])
    f = torch.rand((19, *shape), generator=generator, dtype=torch.float64)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)

    def second_order(fn):
        x = f.clone().requires_grad_(True)
        w = cotangent.clone().requires_grad_(True)
        gx, _ = torch.autograd.grad((fn(x) * w).sum(), (x, w), create_graph=True)
        (second,) = torch.autograd.grad((gx * f).sum(), (w,))
        return second

    assert torch.equal(
        second_order(lambda x: primitives.stream_permute(x, SHIFTS)),
        second_order(_legacy_stream),
    )


def test_stream_permute_supports_noncontiguous_input():
    generator = torch.Generator().manual_seed(401)
    f = torch.rand((19, 4, 6, 8), generator=generator, dtype=torch.float64).transpose(1, 2)
    assert not f.is_contiguous()
    f.requires_grad_(True)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    expected = _legacy_stream(f)
    actual = primitives.stream_permute(f, SHIFTS)
    (expected_grad,) = torch.autograd.grad(expected, f, cotangent)
    (actual_grad,) = torch.autograd.grad(actual, f, cotangent)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)


def test_stream_permute_reuses_cache_for_equal_shift_sequences():
    f = torch.rand((19, 4, 5, 6), dtype=torch.float64)
    first = primitives.stream_permute(f, SHIFT_KEY)
    second = primitives.stream_permute(f, list(SHIFT_KEY))
    assert torch.equal(first, second)
    info = primitives._stream_tables_cached.cache_info()
    assert info.misses == 1
    assert info.hits == 1


def test_stream_cache_is_bounded():
    for n in range(1, 130):
        primitives.stream_shift_pieces_cached((n, 1, 1), SHIFT_KEY)
    info = primitives.stream_shift_pieces_cached.cache_info()
    assert info.maxsize == 128
    assert info.currsize <= 128


def test_stream_does_not_mutate_cached_tables():
    tables, inverse = primitives._stream_tables_cached((4, 5, 6), SHIFT_KEY)
    before = (repr(tables), repr(inverse))
    f = torch.rand((19, 4, 5, 6), dtype=torch.float64)
    primitives.stream_permute(f, SHIFTS)
    assert (repr(tables), repr(inverse)) == before


def test_stream_zero_cotangent_has_zero_gradient():
    f = torch.rand((19, 4, 5, 6), dtype=torch.float64, requires_grad=True)
    out = primitives.stream_permute(f, SHIFTS)
    (grad,) = torch.autograd.grad(out, f, torch.zeros_like(out))
    assert torch.equal(grad, torch.zeros_like(grad))


def test_stream_directional_derivative_matches_central_difference():
    generator = torch.Generator().manual_seed(501)
    f = torch.rand((19, 4, 5, 6), generator=generator, dtype=torch.float64)
    direction = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    x = f.clone().requires_grad_(True)
    out = primitives.stream_permute(x, SHIFTS)
    cotangent = torch.randn(out.shape, generator=generator, dtype=torch.float64)
    (grad,) = torch.autograd.grad(out, x, cotangent)
    ad = float((grad * direction).sum())
    h = 1e-6
    with torch.no_grad():
        plus = primitives.stream_permute(f + h * direction, SHIFTS)
        minus = primitives.stream_permute(f - h * direction, SHIFTS)
        fd = float(((plus - minus) * cotangent).sum()) / (2.0 * h)
    assert abs(ad - fd) / max(abs(ad), abs(fd), 1e-30) <= MAX_FD_REL


def test_soft_gemm_step_reuses_cached_tables_across_calls():
    n = 6
    f = torch.rand((19, n, n, n), dtype=torch.float64) + 1.0
    weight = torch.ones((n, n, n), dtype=torch.float64)
    weight[1:-1, 1:-1, 1:-1] = 0.7
    first, _ = gemm_step.differentiable_step_gemm(
        f, 0.8, weight=weight, return_probe=True
    )
    second, _ = gemm_step.differentiable_step_gemm(
        f, 0.8, weight=weight, return_probe=True
    )
    assert torch.equal(first, second)
    assert primitives.stream_shift_pieces_cached.cache_info().hits >= 1


def test_legacy_context_restores_module_helpers():
    original_tables = gemm_step.stream_shift_pieces_cached
    original_stream = gemm_step.stream_permute
    with _legacy_gemm_tables():
        assert gemm_step.stream_shift_pieces_cached is not original_tables
        assert gemm_step.stream_permute is not original_stream
    assert gemm_step.stream_shift_pieces_cached is original_tables
    assert gemm_step.stream_permute is original_stream


def test_benchmark_payload_is_self_consistent_and_renderable():
    payload = run_benchmark(iterations=1, repeats=1)
    summary = verify_payload(payload)
    assert summary["cases"] == 2
    markdown = render_markdown(payload)
    assert "Cases: 2" in markdown
    assert "Independent review is pending" in markdown
    for row in payload["rows"]:
        assert f"{row['scopes']['cached_gemm']['median_us']:.3f}" in markdown


def test_verify_payload_rejects_threshold_tampering():
    payload = run_benchmark(iterations=1, repeats=1)
    payload["config"]["min_reduction"] = MIN_REDUCTION / 2.0
    with pytest.raises(ValueError, match="reduction threshold"):
        verify_payload(payload)


def test_verify_payload_rejects_summary_tampering():
    payload = run_benchmark(iterations=1, repeats=1)
    payload["summary"]["passed"] += 1
    with pytest.raises(ValueError, match="summary mismatch"):
        verify_payload(payload)


def test_verify_payload_rejects_row_gate_tampering():
    payload = copy.deepcopy(run_benchmark(iterations=1, repeats=1))
    payload["rows"][0]["gate"]["pass"] = not payload["rows"][0]["gate"]["pass"]
    with pytest.raises(ValueError, match="row gate mismatch"):
        verify_payload(payload)
