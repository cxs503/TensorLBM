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
AUDIT_SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-1924-93_t12_witness_report_audit.py"
REPORT_PATH = ROOT / "docs" / "theme-siteadapt-1230-1924-93" / "report.json"

SPEC = importlib.util.spec_from_file_location("t12_witness_report_audit", AUDIT_SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)
LEGACY_VALIDATOR, LEGACY_SHA = AUDIT._load_legacy_validator(AUDIT.DEFAULT_BENCHMARK)


@pytest.fixture(scope="module")
def baseline() -> dict[str, object]:
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def full_audit(baseline: dict[str, object]) -> dict[str, object]:
    return AUDIT.audit_report(baseline, run_mutations=True)


def test_baseline_metrics_are_independently_recomputed(baseline: dict[str, object]) -> None:
    metrics = AUDIT.validate_report(baseline)
    assert metrics == {
        "workload_count": 4,
        "row_count": 8,
        "sample_count": 24,
        "witness_count": 8,
        "witness_field_count": 52,
        "minimum_duration_s": metrics["minimum_duration_s"],
        "max_recompute_relative_error": 0.0,
    }
    assert metrics["minimum_duration_s"] > 0.0


def test_mutation_catalogue_is_predeclared_and_unique() -> None:
    names = [mutation[0] for mutation in AUDIT.MUTATIONS]
    assert len(names) == len(set(names)) == 16
    assert all(mutation[3] is True for mutation in AUDIT.MUTATIONS)


@pytest.mark.parametrize(
    "name,description,mutator,legacy_expected",
    AUDIT.MUTATIONS,
    ids=[mutation[0] for mutation in AUDIT.MUTATIONS],
)
def test_every_witness_mutation_is_rejected_strictly_and_accepted_legacy(
    baseline: dict[str, object],
    name: str,
    description: str,
    mutator,
    legacy_expected: bool,
) -> None:
    broken = copy.deepcopy(baseline)
    mutator(broken)
    with pytest.raises(AUDIT.ContractError):
        AUDIT.validate_report(broken)
    LEGACY_VALIDATOR(broken)
    assert legacy_expected is True
    assert description


def test_full_audit_summary_matches_predeclared_contract(
    full_audit: dict[str, object],
) -> None:
    assert full_audit["overall"] == "PASS"
    assert full_audit["baseline"]["status"] == "PASS"
    assert full_audit["mutation_summary"] == {
        "total": 16,
        "caught": 16,
        "survived": 0,
        "crashes": 0,
        "legacy_false_passes": 16,
        "legacy_mismatches": 0,
        "serialization_controls_accepted": 6,
    }
    assert full_audit["legacy_probe"]["status"] == "PASS"


def test_older_strict_auditor_rejects_current_witness_schema(
    full_audit: dict[str, object],
) -> None:
    stale = full_audit["stale_auditor"]
    assert stale["baseline_status"] == "REJECTED"
    assert stale["error_type"] == "ContractError"
    assert "witness" in stale["error"]


def test_six_legal_serialization_controls_are_accepted(
    baseline: dict[str, object], full_audit: dict[str, object]
) -> None:
    controls = full_audit["serialization_controls"]
    assert [row["status"] for row in controls] == ["ACCEPTED"] * 6
    assert len(AUDIT.serialization_controls(baseline)) == 6


def test_check_audit_accepts_exact_evidence_and_rejects_tampering(
    baseline: dict[str, object], full_audit: dict[str, object]
) -> None:
    assert AUDIT.check_audit(full_audit, baseline) is True
    broken = copy.deepcopy(full_audit)
    broken["report_sha256"] = "0" * 64
    assert AUDIT.check_audit(broken, baseline) is False


def test_source_and_probe_hashes_are_bound(full_audit: dict[str, object]) -> None:
    assert full_audit["benchmark"]["sha256"] == AUDIT._sha256_file(AUDIT.DEFAULT_BENCHMARK)
    assert full_audit["probe"]["sha256"] == AUDIT._sha256_file(AUDIT_SCRIPT)
    assert full_audit["legacy_probe"]["source_sha256"] == LEGACY_SHA
    assert len(full_audit["report_sha256"]) == 64


def test_strict_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"value": 1, "value": 2}', encoding="utf-8")
    with pytest.raises(AUDIT.ContractError, match="duplicate JSON key"):
        AUDIT.load_report(path)


def test_strict_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nan.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(AUDIT.ContractError, match="non-finite"):
        AUDIT.load_report(path)


def test_step_output_index_out_of_bounds_is_rejected(baseline: dict[str, object]) -> None:
    broken = copy.deepcopy(baseline)
    row = broken["step"][0]["rows"][0]
    row["witness"]["output_index"] = 19 * int(row["cells"])
    with pytest.raises(AUDIT.ContractError, match="outside the distribution field"):
        AUDIT.validate_report(broken)


def test_extra_witness_key_is_rejected(baseline: dict[str, object]) -> None:
    broken = copy.deepcopy(baseline)
    broken["gemm"][0]["rows"][0]["witness"]["unexpected"] = True
    with pytest.raises(AUDIT.ContractError, match="unexpected key set"):
        AUDIT.validate_report(broken)


def test_no_mutations_mode_is_baseline_only(baseline: dict[str, object]) -> None:
    result = AUDIT.audit_report(baseline, run_mutations=False)
    assert result["overall"] == "PASS"
    assert result["mutation_summary"]["total"] == 0
    assert result["legacy_probe"]["status"] == "NOT_RUN"


def _cli_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def test_cli_check_accepts_exact_evidence(
    baseline: dict[str, object], tmp_path: Path
) -> None:
    report_path = tmp_path / "report.json"
    audit_path = tmp_path / "audit.json"
    report_path.write_text(json.dumps(baseline, allow_nan=False), encoding="utf-8")
    audit_path.write_text(
        json.dumps(AUDIT.audit_report(baseline, run_mutations=True), allow_nan=False),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--report",
            str(report_path),
            "--check",
            str(audit_path),
        ],
        cwd=ROOT,
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    assert proc.stdout.strip().startswith("PASS:")


def test_cli_check_rejects_tampered_report(
    baseline: dict[str, object], full_audit: dict[str, object], tmp_path: Path
) -> None:
    report_path = tmp_path / "report.json"
    audit_path = tmp_path / "audit.json"
    broken = copy.deepcopy(baseline)
    broken["gemm"][0]["rows"][0]["witness"]["calls"] = 999
    report_path.write_text(json.dumps(broken, allow_nan=False), encoding="utf-8")
    audit_path.write_text(json.dumps(full_audit, allow_nan=False), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--report",
            str(report_path),
            "--check",
            str(audit_path),
        ],
        cwd=ROOT,
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 1
    assert proc.stdout.strip().startswith("FAIL:")
