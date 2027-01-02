"""Strict JSON evidence parsing regressions for the T14 retest gate and ledger."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
RETEST_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
LEDGER_REL = Path("tools/theme-siteadapt-1230-0416-37_three_col_ledger.py")
AUDIT_REL = Path("tools/theme-siteadapt-1230-1627-76_strict_json_audit.py")
METRICS = ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json"
RECEIPT = ROOT / "docs/evidence/theme-siteadapt-1229-1820-70/lbm_smoke/receipt.json"


def _load_module(name: str, rel: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RETEST = _load_module("t14_strict_json_retest", RETEST_REL)
LEDGER = _load_module("t14_strict_json_ledger", LEDGER_REL)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def _duplicate_line(text: str, key: str) -> str:
    needle = f'"{key}":'
    position = text.index(needle) + len(needle)
    return text[:position] + f' null, "{key}":' + text[position:]


def _ledger_record() -> dict[str, Any]:
    return {
        "schema": "tensorlbm.three-col-ledger/v1",
        "task_key": "theme-siteadapt-1230-0416-37",
        "requested_cores": 4,
        "waited_s": 0.0,
        "wall_s": 100.0,
        "useful_s": 50.0,
        "useful_core_s": 200.0,
        "utilization": 0.5,
        "effective_efficiency": 0.5,
        "waste": 0.5,
        "calibration_s": None,
        "useful_steps_equiv": None,
    }


def _write_ledger(path: Path, record: dict[str, Any]) -> None:
    path.write_text(json.dumps(record), encoding="utf-8")


def _check_metrics(
    tmp_path: Path, *paths: Path
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    proc = _run(
        str(RETEST_REL),
        "check",
        *(item for path in paths for item in ("--metrics", str(path))),
        "--out",
        str(out),
        "--md",
        str(md),
    )
    return proc, json.loads(out.read_text(encoding="utf-8"))


def _check_receipt(
    tmp_path: Path, path: Path
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    proc = _run(
        str(RETEST_REL),
        "check",
        "--receipt",
        str(path),
        "--out",
        str(out),
        "--md",
        str(md),
    )
    return proc, json.loads(out.read_text(encoding="utf-8"))


def test_retest_loader_rejects_duplicate_top_level_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(_duplicate_line(METRICS.read_text(encoding="utf-8"), "job"), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: job"):
        RETEST._load_json_strict(path)


def test_retest_loader_rejects_duplicate_nested_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(
        _duplicate_line(METRICS.read_text(encoding="utf-8"), "cores_per_domain"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key: cores_per_domain"):
        RETEST._load_json_strict(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_retest_loader_rejects_nonfinite_constants(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"extra": ' + constant + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        RETEST._load_json_strict(path)


def test_retest_check_accepts_canonical_metrics_and_receipt(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    proc = _run(
        str(RETEST_REL),
        "check",
        "--metrics",
        str(METRICS),
        "--receipt",
        str(RECEIPT),
        "--out",
        str(out),
        "--md",
        str(md),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert len(report["files"]) == 2
    assert all(item["passed"] for item in report["files"])


def test_retest_check_rejects_duplicate_metrics_with_report(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(_duplicate_line(METRICS.read_text(encoding="utf-8"), "job"), encoding="utf-8")
    proc, report = _check_metrics(tmp_path, path)
    assert proc.returncode == 1
    assert report["passed"] is False
    assert report["files"][0]["findings"][0]["code"] == "invalid_json"
    assert "duplicate JSON key: job" in report["files"][0]["findings"][0]["message"]


def test_retest_check_rejects_duplicate_receipt_with_report(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(
        _duplicate_line(RECEIPT.read_text(encoding="utf-8"), "schema_version"),
        encoding="utf-8",
    )
    proc, report = _check_receipt(tmp_path, path)
    assert proc.returncode == 1
    assert report["files"][0]["findings"][0]["code"] == "invalid_json"
    assert "duplicate JSON key: schema_version" in report["files"][0]["findings"][0]["message"]


def test_retest_check_rejects_nonfinite_metrics_with_report(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"extra": NaN}', encoding="utf-8")
    proc, report = _check_metrics(tmp_path, path)
    assert proc.returncode == 1
    assert report["files"][0]["findings"][0]["code"] == "invalid_json"
    assert "non-finite JSON constant: NaN" in report["files"][0]["findings"][0]["message"]


def test_retest_check_rejects_malformed_receipt_with_report(tmp_path: Path) -> None:
    path = tmp_path / "malformed.json"
    path.write_text('{"schema_version":', encoding="utf-8")
    proc, report = _check_receipt(tmp_path, path)
    assert proc.returncode == 1
    assert report["files"][0]["findings"][0]["code"] == "invalid_json"


def test_retest_check_rejects_invalid_utf8_with_report(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_bytes(b'{"extra": "\xff"}')
    proc, report = _check_metrics(tmp_path, path)
    assert proc.returncode == 1
    assert report["files"][0]["findings"][0]["code"] == "invalid_json"
    assert "UnicodeDecodeError" in report["files"][0]["findings"][0]["message"]


def test_retest_check_rejects_missing_file_with_report(tmp_path: Path) -> None:
    proc, report = _check_metrics(tmp_path, tmp_path / "missing.json")
    assert proc.returncode == 1
    assert report["files"][0]["findings"][0]["code"] == "invalid_json"
    assert "FileNotFoundError" in report["files"][0]["findings"][0]["message"]


def test_retest_check_mixed_valid_and_invalid_files_fails_closed(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"extra": Infinity}', encoding="utf-8")
    proc, report = _check_metrics(tmp_path, METRICS, invalid)
    assert proc.returncode == 1
    assert len(report["files"]) == 2
    assert [item["passed"] for item in report["files"]] == [True, False]


def test_retest_audit_mutations_rejects_duplicate_input_with_report(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(_duplicate_line(METRICS.read_text(encoding="utf-8"), "job"), encoding="utf-8")
    out = tmp_path / "audit.json"
    md = tmp_path / "audit.md"
    proc = _run(
        str(RETEST_REL),
        "audit-mutations",
        "--metrics",
        str(path),
        "--out",
        str(out),
        "--md",
        str(md),
    )
    assert proc.returncode == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["all_detected"] is False
    assert "duplicate JSON key: job" in report["parse_error"]


def test_retest_audit_mutations_accepts_canonical_input(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    md = tmp_path / "audit.md"
    proc = _run(
        str(RETEST_REL),
        "audit-mutations",
        "--metrics",
        str(METRICS),
        "--out",
        str(out),
        "--md",
        str(md),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["all_detected"] is True


def test_ledger_loader_rejects_duplicate_key(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    _write_ledger(path, _ledger_record())
    path.write_text(_duplicate_line(path.read_text(encoding="utf-8"), "wall_s"), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: wall_s"):
        LEDGER._load_json_strict(str(path))


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_ledger_loader_rejects_nonfinite_constants(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"extra": ' + constant + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        LEDGER._load_json_strict(str(path))


def test_ledger_check_accepts_canonical_record(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    _write_ledger(path, _ledger_record())
    proc = _run(str(LEDGER_REL), "--check", str(path))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


def test_ledger_check_rejects_duplicate_key(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    _write_ledger(path, _ledger_record())
    path.write_text(
        _duplicate_line(path.read_text(encoding="utf-8"), "requested_cores"), encoding="utf-8"
    )
    proc = _run(str(LEDGER_REL), "--check", str(path))
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert payload["reasons"][0].startswith("INVALID_JSON:")
    assert "duplicate JSON key: requested_cores" in payload["reasons"][0]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_ledger_check_rejects_nonfinite_constants(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "ledger.json"
    path.write_text('{"extra": ' + constant + "}", encoding="utf-8")
    proc = _run(str(LEDGER_REL), "--check", str(path))
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert "non-finite JSON constant" in payload["reasons"][0]


def test_ledger_check_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    path.write_text('{"schema":', encoding="utf-8")
    proc = _run(str(LEDGER_REL), "--check", str(path))
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert payload["reasons"][0].startswith("INVALID_JSON:")


def test_ledger_check_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    path.write_bytes(b'{"extra": "\xff"}')
    proc = _run(str(LEDGER_REL), "--check", str(path))
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert "UnicodeDecodeError" in payload["reasons"][0]


def test_one_click_audit_reproduces_baseline_and_current(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    md = tmp_path / "audit.md"
    proc = _run(
        str(AUDIT_REL),
        "--baseline-ref",
        "ea45115d9",
        "--out",
        str(out),
        "--md",
        str(md),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["baseline_ambiguous_accepted"] == 9
    assert report["baseline_malformed_crashed"] == 4
    assert report["current_rejected"] == 13
    assert report["canonical_accepted"] == 4
    assert report["remote_jobs"] == 0
