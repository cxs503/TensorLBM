"""Regression tests for BF16/FP64 direct-output storage aliasing."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme_siteadapt_1230_1044_19_bf16_out_alias.py"
)
_SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1230_1044_19_bf16_out_alias", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)

_DOCS = Path(__file__).resolve().parents[1] / "docs" / "theme_siteadapt_1230_1044_19"


@pytest.mark.parametrize("kind", _TOOL.ALIAS_KINDS)
@pytest.mark.parametrize("layout", _TOOL.ALIAS_LAYOUTS)
def test_alias_is_rejected_before_writing(kind: str, layout: str) -> None:
    index = _TOOL.ALIAS_KINDS.index(kind) * len(_TOOL.ALIAS_LAYOUTS) + _TOOL.ALIAS_LAYOUTS.index(layout)
    row = _TOOL.run_alias_case(kind, layout, index)
    assert row["exception"] == "ValueError"
    assert row["returned_is_out"] is False
    assert row["input_a_unchanged"] is True
    assert row["input_x_unchanged"] is True
    assert row["out_bitwise_unchanged"] is True


@pytest.mark.parametrize("shape", _TOOL.VALID_SHAPES)
@pytest.mark.parametrize("k_chunk", _TOOL.VALID_CHUNKS)
def test_legal_output_is_bitwise_equal(shape: tuple[int, int, int], k_chunk: int) -> None:
    index = _TOOL.VALID_SHAPES.index(shape) * len(_TOOL.VALID_CHUNKS) + _TOOL.VALID_CHUNKS.index(k_chunk)
    row = _TOOL.run_valid_case(shape, k_chunk, index)
    assert row["returned_is_out"] is True
    assert row["bitwise_equal"] is True
    assert row["max_abs_error"] == 0.0
    assert row["input_a_unchanged"] is True
    assert row["input_x_unchanged"] is True


def test_before_evidence_reproduces_declared_vulnerability() -> None:
    report = json.loads((_DOCS / "before.json").read_text(encoding="utf-8"))
    assert report["schema"] == _TOOL.SCHEMA
    assert _TOOL.evaluate(report, "vulnerable") is True
    assert report["gate"]["exact_alias_corrupted"] == 2


def test_after_evidence_satisfies_fixed_contract() -> None:
    report = json.loads((_DOCS / "after.json").read_text(encoding="utf-8"))
    assert report["schema"] == _TOOL.SCHEMA
    assert _TOOL.evaluate(report, "fixed") is True
    assert report["gate"]["alias_fail_closed"] == 6
    assert report["gate"]["valid_bitwise_equal"] == 12


def test_fixed_validator_rejects_alias_false_accept() -> None:
    report = json.loads((_DOCS / "after.json").read_text(encoding="utf-8"))
    tampered = copy.deepcopy(report)
    tampered["alias_cases"][0]["exception"] = None
    assert _TOOL.evaluate(tampered, "fixed") is False


def test_fixed_validator_rejects_valid_path_mismatch() -> None:
    report = json.loads((_DOCS / "after.json").read_text(encoding="utf-8"))
    tampered = copy.deepcopy(report)
    tampered["valid_cases"][0]["bitwise_equal"] = False
    assert _TOOL.evaluate(tampered, "fixed") is False
