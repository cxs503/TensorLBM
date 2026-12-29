"""Regression tests for the small-K direct-output fail-closed contract."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm.kernels import small_k_gemm as sk

_TOOL_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "theme_siteadapt_1229_1959_55_out_contract.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "theme_siteadapt_1229_1959_55_out_contract", _TOOL_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)

_KERNEL_AVAILABLE = sk.library() is not None


@pytest.mark.parametrize("dtype", _TOOL.DTYPES)
@pytest.mark.parametrize("kind", _TOOL.INVALID_KINDS)
def test_invalid_output_returns_false_without_touching_inputs(
    dtype: torch.dtype, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _TOOL.DTYPES.index(dtype) * len(_TOOL.INVALID_KINDS) + _TOOL.INVALID_KINDS.index(kind)
    a, x, out = _TOOL._invalid_case(kind, dtype, index)
    a_before = a.clone()
    x_before = x.clone()
    original_library = sk.library
    library_calls = 0

    def counted_library():
        nonlocal library_calls
        library_calls += 1
        return original_library()

    monkeypatch.setattr(sk, "library", counted_library)
    assert sk.small_k_mm_out(a, x, out) is False
    assert library_calls == 0
    assert torch.equal(a, a_before)
    assert torch.equal(x, x_before)


@pytest.mark.skipif(not _KERNEL_AVAILABLE, reason="small-K kernel unavailable")
@pytest.mark.parametrize("dtype", _TOOL.DTYPES)
@pytest.mark.parametrize("shape", _TOOL.VALID_SHAPES)
def test_legal_output_remains_bitwise_equal(
    dtype: torch.dtype, shape: tuple[int, int, int]
) -> None:
    r, k, n = shape
    torch.manual_seed(_TOOL.SEED + 100 + _TOOL.VALID_SHAPES.index(shape))
    a = torch.randn(r, k, dtype=dtype)
    x = torch.randn(k, n, dtype=dtype)
    out = torch.empty(r, n, dtype=dtype)
    assert sk.small_k_mm_out(a, x, out) is True
    assert torch.equal(out, torch.mm(a, x))


def test_before_evidence_reproduces_declared_vulnerability() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "theme_siteadapt_1229_1959_55"
        / "before.json"
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == _TOOL.SCHEMA
    assert _TOOL.evaluate(report, "vulnerable") is True
    assert report["gate"]["exact_alias_corrupted"] == 4
    assert report["gate"]["non_tensor_attribute_errors"] == 2


def test_after_evidence_passes_fixed_contract() -> None:
    path = (
        Path(__file__).resolve().parents[1] / "docs" / "theme_siteadapt_1229_1959_55" / "after.json"
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == _TOOL.SCHEMA
    assert _TOOL.evaluate(report, "fixed") is True
    assert report["gate"]["invalid_fail_closed"] == 12
    assert report["gate"]["valid_bitwise_equal"] == 4
