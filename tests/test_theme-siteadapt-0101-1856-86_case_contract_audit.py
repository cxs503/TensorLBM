"""Synthetic-tree tests for the LBM case four-file contract audit tool.

The tool under test lives in tools/ under a hyphenated filename, so it is
loaded by file path (importlib) rather than by package import.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme-siteadapt-0101-1856-86_case_contract_audit.py"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("case_contract_audit", _TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit_mod = _load_tool()

VALID_FILES = {
    "case.json": json.dumps({"name": "synthetic-case", "description": "d"}),
    "run.py": "print('run')\n",
    "results.json": json.dumps({"cd": 1.0}),
    "verdict.json": json.dumps({"verdict": "PASS"}),
}


def _make_case(root: Path, name: str, files: dict[str, str]) -> Path:
    case_dir = root / name
    case_dir.mkdir(parents=True)
    for fname, content in files.items():
        (case_dir / fname).write_text(content, encoding="utf-8")
    return case_dir


def test_complete_case(tmp_path):
    _make_case(tmp_path, "LBM-SYN-COMPLETE", VALID_FILES)
    report = audit_mod.audit(tmp_path)
    assert report["n_cases"] == 1
    assert report["n_complete"] == 1
    case = report["cases"][0]
    assert case["status"] == "complete"
    assert case["missing"] == []
    assert case["parse_errors"] == {}
    assert case["verdict_value"] == "PASS"
    assert case["case_json_keys"] == ["description", "name"]
    assert case["verdict_json_keys"] == ["verdict"]


def test_missing_files_reported(tmp_path):
    files = dict(VALID_FILES)
    del files["results.json"]
    del files["verdict.json"]
    _make_case(tmp_path, "LBM-SYN-MISSING", files)
    report = audit_mod.audit(tmp_path)
    case = report["cases"][0]
    assert case["status"] == "incomplete"
    assert case["missing"] == ["results.json", "verdict.json"]
    assert report["missing_file_counts"] == {"results.json": 1, "verdict.json": 1}
    assert report["n_complete"] == 0


def test_invalid_json_reported(tmp_path):
    files = dict(VALID_FILES)
    files["case.json"] = "{not valid json"
    _make_case(tmp_path, "LBM-SYN-BADJSON", files)
    report = audit_mod.audit(tmp_path)
    case = report["cases"][0]
    assert case["status"] == "invalid_json"
    assert "case.json" in case["parse_errors"]
    assert case["missing"] == []


def test_incomplete_and_invalid_json(tmp_path):
    files = dict(VALID_FILES)
    del files["run.py"]
    files["results.json"] = "[1, 2"  # truncated
    _make_case(tmp_path, "LBM-SYN-BOTH", files)
    report = audit_mod.audit(tmp_path)
    case = report["cases"][0]
    assert case["status"] == "incomplete_and_invalid_json"
    assert case["missing"] == ["run.py"]
    assert "results.json" in case["parse_errors"]


def test_no_case_dirs(tmp_path):
    (tmp_path / "NOTLBM-x").mkdir()
    (tmp_path / "LBM-nodir").write_text("file, not dir\n")
    report = audit_mod.audit(tmp_path)
    assert report["n_cases"] == 0
    assert report["cases"] == []
    assert report["by_status"] == {}


def test_non_lbm_dirs_ignored(tmp_path):
    _make_case(tmp_path, "LBM-SYN-A", VALID_FILES)
    _make_case(tmp_path, "OTHER-B", VALID_FILES)
    report = audit_mod.audit(tmp_path)
    assert report["n_cases"] == 1
    assert report["cases"][0]["dir"] == "LBM-SYN-A"


def test_verdict_status_fallback(tmp_path):
    files = dict(VALID_FILES)
    files["verdict.json"] = json.dumps({"status": "FAIL"})
    _make_case(tmp_path, "LBM-SYN-STATUS", files)
    report = audit_mod.audit(tmp_path)
    assert report["cases"][0]["verdict_value"] == "FAIL"


def test_unlisted_verdict_field_visible_via_keys(tmp_path):
    # A verdict file whose field name is outside the audited set must not
    # be silently swallowed: verdict_value stays None but the keys are
    # reported so the mismatch is visible to a reviewer.
    files = dict(VALID_FILES)
    files["verdict.json"] = json.dumps({"overall": "PASS"})
    _make_case(tmp_path, "LBM-SYN-OTHERFIELD", files)
    report = audit_mod.audit(tmp_path)
    case = report["cases"][0]
    assert case["verdict_value"] is None
    assert case["verdict_json_keys"] == ["overall"]


def test_case_json_non_object_gives_none_keys(tmp_path):
    files = dict(VALID_FILES)
    files["case.json"] = json.dumps([1, 2, 3])
    _make_case(tmp_path, "LBM-SYN-LIST", files)
    report = audit_mod.audit(tmp_path)
    case = report["cases"][0]
    assert case["status"] == "complete"
    assert case["case_json_keys"] is None


def test_report_deterministic(tmp_path):
    _make_case(tmp_path, "LBM-SYN-A", VALID_FILES)
    files = dict(VALID_FILES)
    del files["verdict.json"]
    _make_case(tmp_path, "LBM-SYN-B", files)
    first = audit_mod.render(audit_mod.audit(tmp_path))
    second = audit_mod.render(audit_mod.audit(tmp_path))
    assert first == second
    # round-trips as JSON
    json.loads(first)


def test_missing_root_is_empty_report(tmp_path):
    report = audit_mod.audit(tmp_path / "does-not-exist")
    assert report["n_cases"] == 0
