"""Adversarial regression tests for the rank-boundary evidence auditor."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-1718-08_rank_evidence_audit.py"
SPEC = importlib.util.spec_from_file_location("rank_evidence_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def canonical_report() -> dict[str, object]:
    report = audit.benchmark.build_report(50)
    return audit.strict_json_loads(
        json.dumps(report, ensure_ascii=False, allow_nan=False)
    )


def test_strict_json_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"same": 1, "same": 2}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(constant: str) -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"value": ' + constant + "}")


def test_strict_json_rejects_overflowing_float() -> None:
    with pytest.raises(ValueError, match="non-finite JSON number"):
        audit.strict_json_loads('{"value": 1e9999}')


def test_canonical_report_is_accepted(canonical_report: dict[str, object]) -> None:
    result = audit.validate_report_strict(canonical_report, expected=canonical_report)
    assert result["valid"] is True
    assert result["mismatch_count"] == 0
    assert result["report_sha256"] == result["expected_sha256"]


@pytest.mark.parametrize(
    "name,mutate",
    audit.MUTATIONS,
    ids=[name for name, _ in audit.MUTATIONS],
)
def test_predeclared_mutation_is_legacy_accepted_and_strictly_rejected(
    canonical_report: dict[str, object],
    name: str,
    mutate: object,
) -> None:
    changed = copy.deepcopy(canonical_report)
    mutate(changed)
    audit.benchmark.validate_report(changed)
    result = audit.validate_report_strict(changed, expected=canonical_report)
    assert result["valid"] is False, name
    assert result["mismatch_count"] >= 1
    assert result["mismatches"][0]["path"] != "$.runtime_seconds"


def test_diff_is_type_sensitive() -> None:
    differences = audit._diff({"value": 1}, {"value": True})
    assert differences[0]["path"] == "$.value"
    assert differences[0]["expected_type"] == "int"
    assert differences[0]["actual_type"] == "bool"


def test_diff_detects_missing_and_unexpected_keys() -> None:
    differences = audit._diff({"left": 1}, {"right": 2})
    assert {row["kind"] for row in differences} == {"missing", "unexpected"}


def test_runtime_is_ignored_by_strict_comparison(
    canonical_report: dict[str, object],
) -> None:
    changed = copy.deepcopy(canonical_report)
    changed["runtime_seconds"] = 0.0
    result = audit.validate_report_strict(changed, expected=canonical_report)
    assert result["valid"] is True


def test_canonical_hash_ignores_runtime(canonical_report: dict[str, object]) -> None:
    changed = copy.deepcopy(canonical_report)
    changed["runtime_seconds"] = 12345.0
    assert audit._sha256_bytes(audit._canonical_bytes(changed)) == audit._sha256_bytes(
        audit._canonical_bytes(canonical_report)
    )


def test_strict_validator_preserves_legacy_source_binding(
    canonical_report: dict[str, object],
) -> None:
    changed = copy.deepcopy(canonical_report)
    changed["sources"]["production_module_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source hash mismatch"):
        audit.validate_report_strict(changed, expected=canonical_report)


def test_mutation_audit_reports_twelve_false_accepts(
    canonical_report: dict[str, object],
) -> None:
    rows = audit.run_mutation_audit(canonical_report, canonical_report)
    assert len(rows) == 12
    assert sum(row["legacy_accept"] for row in rows) == 12
    assert sum(not row["strict_accept"] for row in rows) == 12


def test_cli_audit_end_to_end(
    canonical_report: dict[str, object], tmp_path: Path
) -> None:
    report_path = tmp_path / "canonical.json"
    output_path = tmp_path / "audit.json"
    report_path.write_text(json.dumps(canonical_report), encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--report",
            str(report_path),
            "--audit",
            "--output",
            str(output_path),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["passed"] is True
    assert result["canonical"]["valid"] is True
    assert result["mutation_count"] == 12
    assert result["legacy_false_accepts"] == 12
    assert result["strict_rejections"] == 12


def test_cli_rejects_duplicate_key_report(tmp_path: Path) -> None:
    report_path = tmp_path / "duplicate.json"
    report_path.write_text('{"schema": 1, "schema": 2}', encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--report", str(report_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 1
    assert "duplicate JSON key" in completed.stdout
