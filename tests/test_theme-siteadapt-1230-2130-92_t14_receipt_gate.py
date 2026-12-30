"""Regression tests for the strict T14 receipt evidence gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-2130-92_t14_receipt_gate.py"
AUDIT_PATH = ROOT / "tools" / "theme-siteadapt-1230-2130-92_t14_receipt_audit.py"
RECEIPT = ROOT / "docs/evidence/theme-siteadapt-1229-1820-70/lbm_smoke/receipt.json"
RECEIPT_DIR = RECEIPT.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load("t14_strict_receipt_gate_test", GATE_PATH)
AUDIT = _load("t14_strict_receipt_audit_test", AUDIT_PATH)


def _codes(result: dict) -> set[str]:
    return {
        finding["code"]
        for finding in result["findings"]
        if finding.get("severity") == "ERROR"
    }


def test_historical_receipt_passes_strict_gate() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    result = GATE.validate_receipt(receipt, RECEIPT_DIR)
    assert result["passed"], result["findings"]
    assert result["schema"] == GATE.SCHEMA
    assert set(result["stream_snapshots"]) == {"stdout", "stderr"}
    assert all(snapshot["n_link"] == 1 for snapshot in result["stream_snapshots"].values())


@pytest.mark.parametrize("spec", AUDIT.MUTATIONS, ids=[spec["name"] for spec in AUDIT.MUTATIONS])
def test_predeclared_receipt_mutation_is_base_false_accept_and_strict_reject(spec: dict) -> None:
    row = AUDIT._run_case(spec)
    assert row["baseline"]["passed"], row["baseline"]
    assert row["current"]["passed"] is False, row["current"]
    assert row["current"]["outcome"] == "rejected"
    assert spec["expected_code"] in row["current"]["error_codes"]


def test_one_click_audit_contract() -> None:
    report = AUDIT.run_audit()
    assert report["baseline_false_passes"] == report["n_mutations"] == 12
    assert report["current_rejected"] == report["n_mutations"] == 12
    assert report["current_crashed"] == 0
    assert report["expected_codes_present"] == report["n_mutations"] == 12
    assert report["canonical_passed"] == report["n_canonical"] == 1
    assert report["controls_passed"] == report["n_controls"] == 6
    assert report["ok"] is True
    assert all(row["severity"] in {"HIGH", "MEDIUM", "LOW"} for row in report["mutations"])


def test_fresh_generated_receipt_passes_strict_gate(tmp_path: Path) -> None:
    receipt, rc = GATE.BASE.run_command(
        [sys.executable, "-c", "print('fresh')"],
        tmp_path / "run",
    )
    assert rc == 0
    result = GATE.validate_receipt(receipt, tmp_path / "run")
    assert result["passed"], result["findings"]


def test_metadata_only_validation_does_not_require_stream_files() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    result = GATE.validate_receipt(receipt, None)
    assert result["passed"], result["findings"]
    assert result["stream_snapshots"] == {}


def test_receipt_file_hash_pin_accepts_exact_bytes_and_rejects_mismatch() -> None:
    digest = AUDIT._sha256(RECEIPT.read_bytes())
    assert GATE.validate_receipt_file(RECEIPT, RECEIPT_DIR, digest)["passed"]
    wrong = GATE.validate_receipt_file(RECEIPT, RECEIPT_DIR, "0" * 64)
    assert wrong["passed"] is False
    assert "source_hash_mismatch" in _codes(wrong)


def test_receipt_file_duplicate_key_is_rejected(tmp_path: Path) -> None:
    text = RECEIPT.read_text(encoding="utf-8")
    path = tmp_path / "duplicate_receipt.json"
    path.write_text(text.replace('"rc": 0', '"rc": 0, "rc": 0', 1), encoding="utf-8")
    result = GATE.validate_receipt_file(path, None)
    assert result["passed"] is False
    assert "invalid_json" in _codes(result)


def test_receipt_file_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target_receipt.json"
    target.write_bytes(RECEIPT.read_bytes())
    link = tmp_path / "link_receipt.json"
    link.symlink_to(target)
    result = GATE.validate_receipt_file(link, None)
    assert result["passed"] is False
    assert "receipt snapshot rejected: source_symlink" in result["findings"][0]["message"]


def test_cli_check_accepts_historical_and_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "check.json"
    markdown = tmp_path / "check.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(GATE_PATH),
            "check",
            "--receipt",
            str(RECEIPT),
            "--receipt-dir",
            str(RECEIPT_DIR),
            "--out",
            str(output),
            "--md",
            str(markdown),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert "# T14 strict receipt evidence check" in markdown.read_text(encoding="utf-8")


def test_cli_check_rejects_float_rc(tmp_path: Path) -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    receipt["rc"] = 0.0
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    output = tmp_path / "check.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(GATE_PATH),
            "check",
            "--receipt",
            str(path),
            "--out",
            str(output),
            "--md",
            str(tmp_path / "check.md"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    assert "rc_type" in _codes(json.loads(output.read_text(encoding="utf-8")))


def test_audit_cli_writes_machine_checkable_report(tmp_path: Path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    proc = subprocess.run(
        [sys.executable, str(AUDIT_PATH), "--out", str(output), "--md", str(markdown)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == AUDIT.SCHEMA
    assert report["ok"] is True
    assert "independent review remains pending" in markdown.read_text(encoding="utf-8").lower()


def test_audit_does_not_mutate_canonical_receipt() -> None:
    before = RECEIPT.read_bytes()
    AUDIT.run_audit()
    assert RECEIPT.read_bytes() == before


def test_unknown_cleanup_field_is_rejected() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    receipt["descendant_cleanup"] = {
        "subreaper_enabled": False,
        "remaining_new_children": None,
        "unexpected": True,
    }
    result = GATE.validate_receipt(receipt, RECEIPT_DIR)
    assert result["passed"] is False
    assert "unknown_cleanup_field" in _codes(result)


def test_stream_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    for name in ("stdout.txt", "stderr.txt"):
        (tmp_path / name).write_bytes((RECEIPT_DIR / name).read_bytes())
    receipt["stdout"]["sha256"] = "0" * 64
    result = GATE.validate_receipt(receipt, tmp_path)
    assert result["passed"] is False
    assert "stream_hash_mismatch" in _codes(result)



def test_stream_read_oserror_is_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    for name in ("stdout.txt", "stderr.txt"):
        (tmp_path / name).write_bytes((RECEIPT_DIR / name).read_bytes())

    def fail_read(_fd: int) -> bytes:
        raise OSError("injected read failure")

    monkeypatch.setattr(GATE.SNAPSHOT, "_read_once", fail_read)
    result = GATE.validate_receipt(receipt, tmp_path)
    assert result["passed"] is False
    assert "stream_snapshot_invalid" in _codes(result)


def test_stream_change_during_read_is_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    for name in ("stdout.txt", "stderr.txt"):
        (tmp_path / name).write_bytes((RECEIPT_DIR / name).read_bytes())
    original_read = GATE.SNAPSHOT._read_once

    def read_then_append(fd: int) -> bytes:
        raw = original_read(fd)
        with (tmp_path / "stdout.txt").open("ab") as handle:
            handle.write(b"x")
        return raw

    monkeypatch.setattr(GATE.SNAPSHOT, "_read_once", read_then_append)
    result = GATE.validate_receipt(receipt, tmp_path)
    assert result["passed"] is False
    assert "stream_snapshot_invalid" in _codes(result)


def test_deepcopy_of_receipt_is_independent() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    cloned = copy.deepcopy(receipt)
    cloned["stdout"]["bytes"] = -1
    assert receipt["stdout"]["bytes"] >= 0
