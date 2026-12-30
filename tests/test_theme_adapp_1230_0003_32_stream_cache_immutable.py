"""Regression tests for immutable differentiable-streaming cache metadata."""

from __future__ import annotations

import copy

import pytest
import torch

import tensorlbm._lattice3d_primitives as primitives
from tools.theme_adapp_1230_0003_32_stream_cache_immutable import (
    FD_LIMIT,
    INV_SHIFT_KEY,
    MUTATION_NAMES,
    SHIFT_KEY,
    VALID_CASES,
    _apply_mutation,
    _fd_evidence,
    _gemm_integration_evidence,
    _mutable_inverse,
    _roll_reference,
    _valid_case_evidence,
    _vjp,
    render_markdown,
    run_check,
    verify_payload,
)


@pytest.fixture(autouse=True)
def _clear_stream_caches():
    primitives.stream_shift_pieces_cached.cache_clear()
    primitives._stream_tables_cached.cache_clear()
    yield
    primitives.stream_shift_pieces_cached.cache_clear()
    primitives._stream_tables_cached.cache_clear()


def _state():
    generator = torch.Generator().manual_seed(3101)
    f = torch.rand((19, 4, 5, 6), generator=generator, dtype=torch.float64)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    return f, cotangent


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_cached_mutation_is_rejected_without_poisoning_production(name: str) -> None:
    f, cotangent = _state()
    tables, inverse = primitives._stream_tables_cached((4, 5, 6), SHIFT_KEY)
    before = (repr(tables), repr(inverse))
    with pytest.raises(TypeError):
        _apply_mutation(name, tables, inverse)
    assert (repr(tables), repr(inverse)) == before
    assert torch.equal(primitives.stream_permute(f, SHIFT_KEY), _roll_reference(f, SHIFT_KEY))
    assert torch.equal(_vjp(f, SHIFT_KEY, cotangent), _roll_reference(cotangent, INV_SHIFT_KEY))


@pytest.mark.parametrize("case", VALID_CASES)
def test_valid_stream_forward_vjp_and_double_backward_are_bitwise(case) -> None:
    row = _valid_case_evidence(*case)
    assert row["pass"]
    assert row["forward_max_abs_diff"] == 0.0
    assert row["vjp_max_abs_diff"] == 0.0
    assert row["double_backward_max_abs_diff"] == 0.0


@pytest.mark.parametrize("shape", [(2, 3, 4), (3, 4, 5), (4, 5, 6)])
def test_directional_derivative_matches_centered_difference(shape) -> None:
    row = _fd_evidence(shape)
    assert row["pass"]
    assert row["relative_error"] <= FD_LIMIT


def test_gemm_step_integration_keeps_tau_gradient_fd_contract() -> None:
    row = _gemm_integration_evidence()
    assert row["pass"]
    assert row["finite_output"]
    assert row["relative_error"] <= FD_LIMIT


def test_mutable_control_reproduces_all_six_corruptions() -> None:
    payload = run_check()
    for row in payload["mutations"]:
        assert row["legacy_mutable_control_changed"]
        assert row["legacy_nonzero_count"] > 0
        assert row["legacy_max_abs_diff"] > 0.0


def test_public_cache_object_is_the_protected_production_object() -> None:
    f, _ = _state()
    public = primitives.stream_shift_pieces_cached((4, 5, 6), SHIFT_KEY)
    tables, _ = primitives._stream_tables_cached((4, 5, 6), SHIFT_KEY)
    assert public is tables
    with pytest.raises(TypeError):
        public[0] = public[1]
    assert torch.equal(primitives.stream_permute(f, SHIFT_KEY), _roll_reference(f, SHIFT_KEY))


def test_cached_tables_are_deep_tuples() -> None:
    tables, inverse = primitives._stream_tables_cached((4, 5, 6), SHIFT_KEY)
    for metadata in (tables, inverse):
        assert isinstance(metadata, tuple)
        assert all(isinstance(direction, tuple) for direction in metadata)
        assert all(isinstance(piece, tuple) and len(piece) == 2 for direction in metadata for piece in direction)
        assert all(isinstance(part, tuple) for direction in metadata for piece in direction for part in piece)


def test_uncached_table_api_still_returns_mutable_lists() -> None:
    tables = primitives.stream_shift_pieces((4, 5, 6), SHIFT_KEY)
    assert isinstance(tables, list)
    assert isinstance(tables[0], list)
    tables[0], tables[1] = tables[1], tables[0]
    fresh = primitives.stream_shift_pieces((4, 5, 6), SHIFT_KEY)
    assert tables[0] == fresh[1]
    assert tables[0] != fresh[0]


def test_cache_reuse_and_bound_are_preserved() -> None:
    first = primitives.stream_shift_pieces_cached((4, 5, 6), SHIFT_KEY)
    second = primitives.stream_shift_pieces_cached((4, 5, 6), SHIFT_KEY)
    assert first is second
    assert primitives.stream_shift_pieces_cached.cache_info().hits == 1
    for size in range(1, 131):
        primitives.stream_shift_pieces_cached((size, 1, 1), SHIFT_KEY)
    info = primitives.stream_shift_pieces_cached.cache_info()
    assert info.maxsize == 128
    assert info.currsize <= 128


def test_one_shot_payload_is_self_consistent() -> None:
    payload = run_check()
    summary = verify_payload(payload)
    assert summary["all_pass"]
    assert summary["mutations"] == 6
    assert summary["valid_cases"] == 12
    assert summary["fd_cases"] == 3


def test_report_is_rendered_from_payload() -> None:
    payload = run_check()
    markdown = render_markdown(payload)
    assert "Mutation gates: 6/6 passed" in markdown
    assert "Valid cases: 12/12 passed" in markdown
    assert f"{payload['summary']['max_fd_relative_error']:.6e}" in markdown


def test_verifier_rejects_schema_tampering() -> None:
    payload = run_check()
    payload["schema"] = "wrong"
    with pytest.raises(ValueError, match="schema"):
        verify_payload(payload)


def test_verifier_rejects_mutation_gate_tampering() -> None:
    payload = run_check()
    payload["mutations"][0]["pass"] = False
    with pytest.raises(ValueError, match="mutation gate"):
        verify_payload(payload)


def test_verifier_rejects_valid_case_tampering() -> None:
    payload = run_check()
    payload["valid_cases"][0]["forward_bitwise"] = False
    with pytest.raises(ValueError, match="valid-case gate"):
        verify_payload(payload)


def test_verifier_rejects_summary_tampering() -> None:
    payload = copy.deepcopy(run_check())
    payload["summary"]["max_fd_relative_error"] = 0.0
    with pytest.raises(ValueError, match="summary mismatch"):
        verify_payload(payload)
