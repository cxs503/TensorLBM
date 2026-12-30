"""Regression tests for the T14 residual evidence semantic gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools/theme-siteadapt-1230-1806-44_t14_residual_gate.py"
AUDIT_PATH = ROOT / "tools/theme-siteadapt-1230-1806-44_t14_residual_audit.py"
HISTORICAL = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load("t14_residual_gate_test", GATE_PATH)
AUDIT = _load("t14_residual_audit_test", AUDIT_PATH)


def _data(path: Path = HISTORICAL[0]) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _codes(result: dict) -> set[str]:
    return {finding["code"] for finding in result["findings"] if finding["severity"] == "ERROR"}


@pytest.mark.parametrize("path", HISTORICAL, ids=lambda path: path.stem)
def test_historical_evidence_passes(path: Path) -> None:
    result = GATE.validate_file(path)
    assert result["passed"], result["findings"]
    assert result["schema"] == GATE.SCHEMA
    assert len(result["source_sha256"]) == 64


@pytest.mark.parametrize("spec", AUDIT.MUTATIONS, ids=[spec["name"] for spec in AUDIT.MUTATIONS])
def test_predeclared_mutation_is_a_baseline_false_accept_and_strict_reject(spec: dict) -> None:
    data = _data()
    spec["apply"](data)
    baseline = GATE.BASE.validate_metrics(data, spec["name"])
    strict = GATE.validate_metrics(data, spec["name"])
    assert baseline["passed"], baseline["findings"]
    assert strict["passed"] is False
    assert spec["expected_code"] in _codes(strict)


def test_canonical_controls_pass() -> None:
    controls = AUDIT._canonical_controls(GATE)
    assert len(controls) == 6
    assert all(control["passed"] for control in controls), controls


def test_source_hash_pin_accepts_exact_bytes_and_rejects_mismatch() -> None:
    path = HISTORICAL[0]
    digest = AUDIT._sha256(path)
    assert GATE.validate_file(path, digest)["passed"]
    wrong = GATE.validate_file(path, "0" * 64)
    assert wrong["passed"] is False
    assert "source_hash_mismatch" in _codes(wrong)


def test_missing_file_is_rejected_without_crashing(tmp_path: Path) -> None:
    result = GATE.validate_file(tmp_path / "missing.json")
    assert result["passed"] is False
    assert "invalid_json" in _codes(result)
    assert result["source_sha256"] is None


def test_naive_timestamp_is_rejected() -> None:
    data = _data()
    data["generated_utc"] = data["generated_utc"].removesuffix("Z")
    result = GATE.validate_metrics(data, "naive.json")
    assert "non_utc_timestamp" in _codes(result)


def test_declared_excluded_round_is_accepted() -> None:
    data = _data()
    extra = copy.deepcopy(data["rounds"][0])
    extra["round"] = 3
    extra["budget_truncated"] = True
    data["rounds"].append(extra)
    data["ledger_counted"]["n_rounds_excluded"] = 1
    data["ledger_counted"]["excluded_rounds"] = [3]
    result = GATE.validate_metrics(data, "excluded.json")
    assert result["passed"], result["findings"]


def test_undeclared_excluded_round_is_rejected() -> None:
    data = _data()
    extra = copy.deepcopy(data["rounds"][0])
    extra["round"] = 3
    extra["budget_truncated"] = True
    data["rounds"].append(extra)
    result = GATE.validate_metrics(data, "undeclared.json")
    assert "excluded_rounds_mismatch" in _codes(result)


def test_cli_check_accepts_historical_and_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    md = tmp_path / "check.md"
    proc = subprocess.run(
        [sys.executable, str(GATE_PATH), "check", "--metrics", str(HISTORICAL[0]), "--out", str(out), "--md", str(md)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert "# T14 residual strict evidence check" in md.read_text(encoding="utf-8")


def test_cli_check_rejects_hash_mismatch(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(GATE_PATH),
            "check",
            "--metrics",
            str(HISTORICAL[0]),
            "--expected-sha256",
            "0" * 64,
            "--out",
            str(out),
            "--md",
            str(tmp_path / "check.md"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    assert "source_hash_mismatch" in _codes(json.loads(out.read_text(encoding="utf-8")))


def test_one_click_audit_contract() -> None:
    report = AUDIT.run_audit()
    assert report["baseline_history"]["passed"] is True
    assert report["current_history"]["passed"] is True
    assert report["baseline_false_passes"] == 16
    assert report["current_rejected"] == report["n_mutations"] == 16
    assert report["current_crashed"] == 0
    assert report["canonical_passed"] == report["n_canonical"] == 6
    assert report["provenance_ok"] is True
    assert report["ok"] is True
    assert all(row["expected_code_present"] for row in report["mutations"])
    assert all(row["severity"] in {"HIGH", "MEDIUM", "LOW"} for row in report["mutations"])


def test_audit_cli_writes_machine_checkable_report(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    md = tmp_path / "audit.md"
    proc = subprocess.run(
        [sys.executable, str(AUDIT_PATH), "--out", str(out), "--md", str(md)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == AUDIT.SCHEMA
    assert report["ok"] is True
    assert "Independent review remains pending" in md.read_text(encoding="utf-8")
