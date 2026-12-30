from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools/theme-siteadapt-1230-1929-02_t14_snapshot_gate.py"
AUDIT_PATH = ROOT / "tools/theme-siteadapt-1230-1929-02_t14_snapshot_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load("t14_snapshot_gate_test", GATE_PATH)
AUDIT = _load("t14_snapshot_audit_test", AUDIT_PATH)


def _codes(result: dict) -> set[str]:
    return {finding["code"] for finding in result["findings"] if finding["severity"] == "ERROR"}


@pytest.mark.parametrize("path", AUDIT.HISTORICAL, ids=lambda path: path.stem)
def test_historical_evidence_passes_snapshot_gate(path: Path) -> None:
    result = GATE.validate_file(path)
    assert result["passed"], result["findings"]
    assert result["schema"] == GATE.SCHEMA
    assert result["snapshot_policy"] == "single-link-no-follow-single-read"
    assert result["source_snapshot"]["n_link"] == 1
    assert len(result["source_sha256"]) == 64


@pytest.mark.parametrize("spec", AUDIT.MUTATIONS, ids=[spec["name"] for spec in AUDIT.MUTATIONS])
def test_predeclared_filesystem_mutation_is_baseline_false_accept_and_snapshot_reject(spec: dict) -> None:
    original = AUDIT.HISTORICAL[0].read_bytes()
    baseline = AUDIT._run_case(spec, original, AUDIT.BASELINE)
    current = AUDIT._run_case(spec, original, AUDIT.GATE)
    assert baseline["passed"], baseline
    assert current["passed"] is False
    assert current["outcome"] == "rejected"
    assert spec["expected_code"] in current["error_codes"]


def test_canonical_controls_pass() -> None:
    controls = AUDIT._canonical_controls()
    assert len(controls) == 6
    assert all(control["passed"] for control in controls), controls


def test_source_hash_pin_accepts_exact_bytes_and_rejects_mismatch() -> None:
    path = AUDIT.HISTORICAL[0]
    digest = AUDIT._sha256(path.read_bytes())
    assert GATE.validate_file(path, digest)["passed"]
    wrong = GATE.validate_file(path, "0" * 64)
    assert wrong["passed"] is False
    assert "source_hash_mismatch" in _codes(wrong)


def test_missing_file_is_rejected_without_crashing(tmp_path: Path) -> None:
    result = GATE.validate_file(tmp_path / "missing.json")
    assert result["passed"] is False
    assert "snapshot_open_failed" in _codes(result)
    assert result["source_sha256"] is None


def test_directory_is_rejected_as_non_regular(tmp_path: Path) -> None:
    result = GATE.validate_file(tmp_path)
    assert result["passed"] is False
    assert "source_not_regular" in _codes(result)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO support")
def test_fifo_is_rejected_without_opening_or_blocking(tmp_path: Path) -> None:
    path = tmp_path / "metrics.fifo"
    os.mkfifo(path)
    result = GATE.validate_file(path)
    assert result["passed"] is False
    assert "source_not_regular" in _codes(result)


def test_duplicate_json_key_is_rejected(tmp_path: Path) -> None:
    raw = AUDIT.HISTORICAL[0].read_bytes()
    text = raw.decode("utf-8")
    path = tmp_path / "duplicate.json"
    path.write_text(text.replace('"rc": 0', '"rc": 0, "rc": 0', 1), encoding="utf-8")
    result = GATE.validate_file(path)
    assert result["passed"] is False
    assert "invalid_json" in _codes(result)


def test_nonfinite_json_constant_is_rejected(tmp_path: Path) -> None:
    raw = AUDIT.HISTORICAL[0].read_bytes()
    text = raw.decode("utf-8")
    path = tmp_path / "nonfinite.json"
    path.write_text(text.replace('"rc": 0', '"rc": NaN', 1), encoding="utf-8")
    result = GATE.validate_file(path)
    assert result["passed"] is False
    assert "invalid_json" in _codes(result)


def test_in_memory_validation_delegates_to_residual_semantics() -> None:
    data = json.loads(AUDIT.HISTORICAL[0].read_text(encoding="utf-8"))
    result = GATE.validate_metrics(data, "memory.json")
    assert result["passed"], result["findings"]
    assert result["schema"] == GATE.SCHEMA


def test_cli_check_accepts_historical_and_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    md = tmp_path / "check.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(GATE_PATH),
            "check",
            "--metrics",
            str(AUDIT.HISTORICAL[0]),
            "--out",
            str(out),
            "--md",
            str(md),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert "# T14 snapshot strict evidence check" in md.read_text(encoding="utf-8")


def test_cli_check_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_bytes(AUDIT.HISTORICAL[0].read_bytes())
    link = tmp_path / "link.json"
    link.symlink_to(target)
    out = tmp_path / "check.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(GATE_PATH),
            "check",
            "--metrics",
            str(link),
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
    assert "source_symlink" in _codes(json.loads(out.read_text(encoding="utf-8")))


def test_one_click_audit_contract() -> None:
    report = AUDIT.run_audit()
    assert report["baseline_false_passes"] == 12
    assert report["current_rejected"] == report["n_mutations"] == 12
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
    assert "independent review remains pending" in md.read_text(encoding="utf-8")
