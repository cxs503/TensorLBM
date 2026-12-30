"""Contract and adversarial tests for the strict T08 evidence gate."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO / "tools" / "theme-siteadapt-1230-0824-47_t08_strict_evidence_gate.py"
ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"
EVIDENCE = REPO / "docs" / "theme-siteadapt-1230-0824-47"


def _load_tool():
    spec = importlib.util.spec_from_file_location("t08_strict_gate_under_test", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load_tool()


def _clean_text() -> str:
    return ARCHIVE.read_text(encoding="utf-8")


def _clean() -> dict:
    return GATE.load_report_strict(ARCHIVE)


def _mutations() -> list[dict[str, str]]:
    return GATE._mutation_payloads(_clean(), _clean_text())


def _controls() -> list[dict[str, str]]:
    return GATE._control_payloads(_clean(), _clean_text())


def test_clean_archive_loads_and_validates() -> None:
    report = _clean()
    assert GATE.validate_report_strict(report) == []


def test_clean_self_comparison_passes() -> None:
    result = GATE.evaluate_strict(_clean(), _clean())
    assert result["summary"]["status"] == GATE.LEGACY.STATUS_PASS
    assert result["summary"]["compared_count"] == 12
    assert result["summary"]["regressed_count"] == 0


@pytest.mark.parametrize("control", _controls(), ids=lambda row: row["id"])
def test_legal_controls_are_accepted(control: dict[str, str], tmp_path: Path) -> None:
    legacy = GATE._legacy_outcome(control["raw"], tmp_path)
    strict = GATE._strict_outcome(control["raw"], tmp_path)
    assert legacy["status"] == "ACCEPT"
    assert strict["status"] == "ACCEPT"


@pytest.mark.parametrize("mutation", _mutations(), ids=lambda row: row["id"])
def test_predeclared_mutation_is_legacy_false_accept_and_strict_reject(
    mutation: dict[str, str], tmp_path: Path
) -> None:
    legacy = GATE._legacy_outcome(mutation["raw"], tmp_path)
    strict = GATE._strict_outcome(mutation["raw"], tmp_path)
    assert legacy["status"] == "ACCEPT"
    assert strict["status"] == "REJECT"


def test_mutation_battery_has_exact_predeclared_size() -> None:
    mutations = _mutations()
    assert len(mutations) == GATE.MUTATION_COUNT == 16
    assert len({row["id"] for row in mutations}) == 16
    assert sum(row["class"] == "duplicate_key" for row in mutations) == 11
    assert sum(row["class"] == "type_coercion" for row in mutations) == 5


def test_duplicate_top_key_is_rejected_even_when_last_value_is_valid(tmp_path: Path) -> None:
    raw = GATE._duplicate_top(_clean_text(), "kind", json.dumps("invalid.kind"))
    path = tmp_path / "duplicate.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(GATE.StrictReportError, match="duplicate JSON key"):
        GATE.load_report_strict(path)


def test_duplicate_nested_key_is_rejected(tmp_path: Path) -> None:
    raw = _clean_text().replace('"threads": 1', '"threads": 0, "threads": 1', 1)
    path = tmp_path / "duplicate_nested.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(GATE.StrictReportError, match="duplicate JSON key"):
        GATE.load_report_strict(path)


def test_nonfinite_constant_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(GATE.StrictReportError, match="non-finite"):
        GATE.load_report_strict(path)


def test_overflow_exponent_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "overflow_exponent.json"
    path.write_text('{"value": 1e999}', encoding="utf-8")
    with pytest.raises(GATE.StrictReportError, match="non-finite JSON number"):
        GATE.load_report_strict(path)


def test_invalid_utf8_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid_utf8.json"
    path.write_bytes(b'{"kind":"\xff"}')
    with pytest.raises(GATE.StrictReportError, match="UTF-8"):
        GATE.load_report_strict(path)


def test_oversized_input_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "oversized.json"
    path.write_bytes(b"{}" + b" " * 64)
    with pytest.raises(GATE.StrictReportError, match="exceeding max_bytes"):
        GATE.load_report_strict(path, max_bytes=32)


@pytest.mark.parametrize(
    "field", ["row_count", "available_count", "unavailable_count"]
)
def test_summary_count_float_is_rejected(field: str) -> None:
    report = _clean()
    report["summary"][field] = float(report["summary"][field])
    problems = GATE.validate_report_strict(report)
    assert any(f"summary.{field} must be an exact JSON integer" in p for p in problems)


def test_control_shape_float_is_rejected() -> None:
    report = _clean()
    report["control_table"][0]["shape"] = [
        float(value) for value in report["control_table"][0]["shape"]
    ]
    problems = GATE.validate_report_strict(report)
    assert any("control_table[0].shape" in p for p in problems)


def test_control_available_int_is_rejected() -> None:
    report = _clean()
    report["control_table"][0]["available"] = int(
        report["control_table"][0]["available"]
    )
    problems = GATE.validate_report_strict(report)
    assert any("control_table[0].available must be a JSON boolean" in p for p in problems)


def test_strict_evaluate_returns_invalid_for_type_coercion() -> None:
    clean = _clean()
    candidate = copy.deepcopy(clean)
    candidate["summary"]["row_count"] = float(candidate["summary"]["row_count"])
    result = GATE.evaluate_strict(clean, candidate)
    assert result["summary"]["status"] == GATE.LEGACY.STATUS_INVALID
    assert result["validation"]["candidate_problems"]


def test_unhashable_output_dtype_fails_closed_without_crashing() -> None:
    report = _clean()
    report["rows"][0]["output_dtype"] = []
    problems = GATE.validate_report_strict(report)
    assert problems
    assert any("legacy validator raised" in problem for problem in problems)


def test_huge_integer_duration_fails_closed_without_crashing() -> None:
    report = _clean()
    report["config"]["max_duration_s"] = 10**1000
    problems = GATE.validate_report_strict(report)
    assert problems
    assert any("legacy validator raised" in problem for problem in problems)


def test_check_writes_zero_handcopy_results_and_verdict(tmp_path: Path) -> None:
    result = GATE.run_check(ARCHIVE, tmp_path)
    assert result["verdict"] == "PASS"
    assert json.loads((tmp_path / "results.json").read_text(encoding="utf-8")) == result
    verdict = json.loads((tmp_path / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["verdict"] == "PASS"
    assert verdict["legacy_false_accept_count"] == 16
    assert verdict["strict_reject_count"] == 16
    assert verdict["strict_control_accept_count"] == 4


def test_committed_results_contract() -> None:
    result = json.loads((EVIDENCE / "results.json").read_text(encoding="utf-8"))
    assert result["task_key"] == "theme-siteadapt-1230-0824-47"
    assert result["predeclared"]["mutation_count"] == 16
    assert result["predeclared"]["control_count"] == 4
    assert result["summary"] == {
        "mutation_count": 16,
        "legacy_false_accept_count": 16,
        "strict_reject_count": 16,
        "control_count": 4,
        "strict_control_accept_count": 4,
        "unexpected": [],
    }
    assert result["verdict"] == "PASS"


def test_committed_verdict_contract() -> None:
    verdict = json.loads((EVIDENCE / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["verdict"] == "PASS"
    assert verdict["mutation_count"] == 16
    assert verdict["legacy_false_accept_count"] == 16
    assert verdict["strict_reject_count"] == 16
    assert verdict["control_count"] == 4
    assert verdict["strict_control_accept_count"] == 4
    assert verdict["unexpected"] == []


def test_committed_results_bind_archive_and_tool_hashes() -> None:
    result = json.loads((EVIDENCE / "results.json").read_text(encoding="utf-8"))
    assert result["archive"]["sha256"] == hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert result["archive"]["bytes"] == ARCHIVE.stat().st_size
    assert result["strict_gate"]["sha256"] == hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest()
    legacy_path = REPO / result["legacy_gate"]["path"]
    assert result["legacy_gate"]["sha256"] == hashlib.sha256(legacy_path.read_bytes()).hexdigest()


def test_cli_clean_self_comparison_returns_zero(tmp_path: Path) -> None:
    out = tmp_path / "self.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--baseline",
            str(ARCHIVE),
            "--candidate",
            str(ARCHIVE),
            "--out-json",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["summary"]["status"] == "PASS"


def test_cli_duplicate_key_returns_two_and_writes_invalid_result(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(
        GATE._duplicate_top(_clean_text(), "kind", json.dumps("invalid.kind")),
        encoding="utf-8",
    )
    out = tmp_path / "invalid.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--baseline",
            str(bad),
            "--candidate",
            str(ARCHIVE),
            "--out-json",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["summary"]["status"] == "INVALID"
    assert "duplicate JSON key" in result["validation"]["load_error"]


def test_cli_check_returns_zero(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--check",
            "--archive",
            str(ARCHIVE),
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    verdict = json.loads((tmp_path / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["verdict"] == "PASS"


def test_tool_does_not_import_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util,sys;"
                f"s=importlib.util.spec_from_file_location('g',{str(TOOL_PATH)!r});"
                "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
