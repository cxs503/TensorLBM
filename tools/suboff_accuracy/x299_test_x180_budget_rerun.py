#!/usr/bin/env python3
"""X299 tests — verification debt: X180 rerun on current main."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path("src").resolve()))
sys.path.insert(0, str(Path(".").resolve()))

X180_JSON = Path("docs/suboff_accuracy/X180_confirm_budget_repair.json")
X299_JSON = Path("docs/suboff_accuracy/X299_x180_budget_rerun.json")
X299_MD = Path("docs/suboff_accuracy/X299_x180_budget_rerun.md")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def x299_findings():
    return _load_json(X299_JSON)


def test_x299_json_exists():
    assert X299_JSON.is_file(), "X299 JSON not found"


def test_x299_md_exists():
    assert X299_MD.is_file(), "X299 MD not found"


def test_check_returns_pass(x299_findings):
    # X180 --check should pass on current main (source hash drift fixed)
    assert x299_findings["check_rc"] == 0


def test_x299_schema():
    findings = _load_json(X299_JSON)
    assert findings.get("schema") == "x299-x180-budget-rerun/v1"


def test_x299_tool():
    findings = _load_json(X299_JSON)
    assert findings.get("tool") == "X299"


def test_site_gate_x299_files():
    """Site gate check for X299 output files."""
    try:
        from site_gate import scan_strict
    except ImportError:
        pytest.skip("site_gate not available")
    for path in [X299_JSON, X299_MD]:
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            result = scan_strict(content)
            assert result == [], f"site_gate failed for {path}: {result}"


def test_x299_md_content():
    md = X299_MD.read_text(encoding="utf-8")
    assert "X299" in md


def test_x299_findings_keys():
    findings = _load_json(X299_JSON)
    required_keys = ["tool", "schema", "check_rc", "check_output", "test_rc", "test_output", "summary"]
    for key in required_keys:
        assert key in findings, f"Missing key: {key}"


def test_x299_summary_keys():
    findings = _load_json(X299_JSON)
    required_summary_keys = ["check_passed", "test_passed", "x180_eligible", "x180_cheapest"]
    for key in required_summary_keys:
        assert key in findings["summary"], f"Missing summary key: {key}"


def test_x180_eligible_rows_zero(x299_findings):
    assert x299_findings["x180_eligible_rows"] == 0


def test_x180_validated_cheapest_null(x299_findings):
    assert x299_findings["x180_validated_cheapest"] is None
