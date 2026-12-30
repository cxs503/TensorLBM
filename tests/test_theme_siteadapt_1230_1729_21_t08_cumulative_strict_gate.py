"""Contract tests for the cumulative T08 raw-JSON and semantic evidence gate."""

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
TOOL_PATH = REPO / "tools" / "theme_siteadapt_1230_1729_21_t08_cumulative_strict_gate.py"
ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("t08_cumulative_gate_under_test", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load_tool()


@pytest.fixture()
def clean_report() -> dict:
    return json.loads(ARCHIVE.read_text(encoding="utf-8"))


def _apply(spec: dict, report: dict) -> dict:
    mutated = copy.deepcopy(report)
    spec["mutate"](mutated)
    return mutated


def test_canonical_report_passes_cumulative_contract(clean_report) -> None:
    assert GATE.validate_report_cumulative(clean_report) == []
    assert GATE._outcome(clean_report, cumulative=True)["status"] == "ACCEPT"


@pytest.mark.parametrize(
    "spec",
    GATE._mutations(),
    ids=[spec["id"] for spec in GATE._mutations()],
)
def test_predeclared_semantic_mutation_is_strict_false_accept_and_cumulative_reject(
    spec: dict, clean_report: dict
) -> None:
    mutated = _apply(spec, clean_report)
    assert GATE.STRICT.validate_report_strict(mutated) == []
    assert GATE._outcome(mutated, cumulative=False)["status"] == "ACCEPT"
    assert GATE.validate_report_cumulative(mutated)
    assert GATE._outcome(mutated, cumulative=True)["status"] == "REJECT"


@pytest.mark.parametrize(
    "spec",
    GATE._legal_controls(),
    ids=[spec["id"] for spec in GATE._legal_controls()],
)
def test_legal_control_is_accepted(spec: dict, clean_report: dict) -> None:
    control = _apply(spec, clean_report)
    assert GATE.STRICT.validate_report_strict(control) == []
    assert GATE.validate_report_cumulative(control) == []
    assert GATE._outcome(control, cumulative=True)["status"] == "ACCEPT"


def test_mutation_battery_has_exact_predeclared_size_and_unique_ids() -> None:
    mutations = GATE._mutations()
    controls = GATE._legal_controls()
    assert len(mutations) == GATE.MUTATION_COUNT == 16
    assert len(controls) == GATE.CONTROL_COUNT == 4
    assert len({spec["id"] for spec in mutations}) == 16
    assert len({spec["id"] for spec in controls}) == 4


def test_cumulative_loader_rejects_duplicate_top_level_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version":"bad","schema_version":"good"}', encoding="utf-8")
    with pytest.raises(GATE.STRICT.StrictReportError, match="duplicate JSON key"):
        GATE.STRICT.load_report_strict(path)


def test_cumulative_loader_rejects_nested_duplicate_key(tmp_path: Path) -> None:
    path = tmp_path / "nested_duplicate.json"
    path.write_text('{"outer":{"value":1,"value":2}}', encoding="utf-8")
    with pytest.raises(GATE.STRICT.StrictReportError, match="duplicate JSON key"):
        GATE.STRICT.load_report_strict(path)


def test_cumulative_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value":NaN}', encoding="utf-8")
    with pytest.raises(GATE.STRICT.StrictReportError, match="non-finite JSON constant"):
        GATE.STRICT.load_report_strict(path)


def test_evaluate_cumulative_fails_closed_on_semantic_mutation(clean_report) -> None:
    mutated = _apply(GATE._mutations()[7], clean_report)
    result = GATE.evaluate_cumulative(clean_report, mutated)
    assert result["summary"]["status"] == GATE.STRICT.LEGACY.STATUS_INVALID
    assert result["validation"]["candidate_problems"]
    assert result["tool"] == GATE.TOOL_NAME


def test_check_cli_writes_zero_handcopy_results_and_verdict(tmp_path: Path) -> None:
    before = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    out_dir = tmp_path / "audit"
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", "--out-dir", str(out_dir)],
        cwd=REPO,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["overall"] == "PASS"
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == before
    result = json.loads(
        (out_dir / "theme_siteadapt_1230_1729_21_results.json").read_text(encoding="utf-8")
    )
    verdict = json.loads(
        (out_dir / "theme_siteadapt_1230_1729_21_verdict.json").read_text(encoding="utf-8")
    )
    assert result["mutation_summary"] == {
        "total": 16,
        "preceding_strict_false_accepts": 16,
        "cumulative_rejects": 16,
    }
    assert result["control_summary"] == {"total": 4, "cumulative_accepts": 4}
    assert verdict["status"] == "PASS"
    assert verdict["disposition"] == "pending independent review"
    for source in result["sources"].values():
        assert len(source["sha256"]) == 64
        int(source["sha256"], 16)


def test_compare_cli_accepts_canonical_pair(tmp_path: Path) -> None:
    out = tmp_path / "comparison.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--baseline",
            str(ARCHIVE),
            "--candidate",
            str(ARCHIVE),
            "--out",
            str(out),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["summary"]["status"] == GATE.STRICT.LEGACY.STATUS_PASS
    assert result["tool"] == GATE.TOOL_NAME


def test_compare_cli_rejects_semantically_invalid_candidate(tmp_path: Path, clean_report) -> None:
    candidate = tmp_path / "candidate.json"
    mutated = _apply(GATE._mutations()[10], clean_report)
    candidate.write_text(json.dumps(mutated, allow_nan=False), encoding="utf-8")
    out = tmp_path / "comparison.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--baseline",
            str(ARCHIVE),
            "--candidate",
            str(candidate),
            "--out",
            str(out),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["summary"]["status"] == GATE.STRICT.LEGACY.STATUS_INVALID
    assert result["validation"]["candidate_problems"]


def test_python_optimized_mode_still_rejects_semantic_mutation(tmp_path: Path, clean_report) -> None:
    mutated = _apply(GATE._mutations()[6], clean_report)
    path = tmp_path / "theme_siteadapt_1230_1729_21_optimized_probe.json"
    path.write_text(json.dumps(mutated, allow_nan=False), encoding="utf-8")
    out = path.with_name("theme_siteadapt_1230_1729_21_optimized_result.json")
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(TOOL_PATH),
            "--baseline",
            str(ARCHIVE),
            "--candidate",
            str(path),
            "--out",
            str(out),
        ],
        cwd=REPO,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["summary"]["status"] == GATE.STRICT.LEGACY.STATUS_INVALID
