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
SCRIPT = ROOT / "tools" / "theme_siteadapt_1229_1809_61_wheel_smoke_audit.py"

SPEC = importlib.util.spec_from_file_location(
    "theme_siteadapt_1229_1809_61_wheel_smoke_audit", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


@pytest.fixture(scope="module")
def evidence() -> dict[str, object]:
    return AUDIT.run_audit()


def _row(report: dict[str, object], name: str) -> dict[str, object]:
    return next(item for item in report["checks"] if item["name"] == name)


def _import_failure_report(baseline: dict[str, object]) -> dict[str, object]:
    report = copy.deepcopy(baseline)
    import_duration = report["checks"][0]["duration_s"]
    report["checks"][0] = {
        "name": "import",
        "status": "FAIL",
        "duration_s": import_duration,
        "error": {"type": "RuntimeError", "message": "candidate import failed"},
    }
    for name, row in zip(AUDIT.SUBJECT.CHECK_NAMES[1:], report["checks"][1:], strict=True):
        row.clear()
        row.update(
            name=name,
            status="SKIP",
            duration_s=0.0,
            reason="import check failed",
        )
    report["environment"] = {
        "python_version": None,
        "torch_version": None,
        "numpy_version": None,
        "tensorlbm_version": None,
        "torch_num_threads": None,
    }
    report["summary"] = AUDIT.SUBJECT.summarize(report["checks"])
    return report


def test_real_baseline_passes_strict_contract(evidence):
    assert evidence["summary"]["baseline_overall"] == "PASS"
    assert evidence["summary"]["baseline_passed"] == 4
    assert [row["name"] for row in evidence["baseline"]["checks"]] == list(
        AUDIT.SUBJECT.CHECK_NAMES
    )
    AUDIT.validate_report_strict(evidence["baseline"])


def test_predeclared_mutation_count_and_order(evidence):
    assert evidence["summary"]["mutation_count"] == AUDIT.MUTATION_COUNT == 24
    assert [row["id"] for row in evidence["mutations"]] == [
        item.identifier for item in AUDIT.MUTATIONS
    ]
    assert len({row["id"] for row in evidence["mutations"]}) == 24
    assert {row["severity"] for row in evidence["mutations"]} == {"high", "medium"}


def test_old_validator_acceptance_demonstrates_the_debt(evidence):
    assert evidence["summary"]["old_accepted_count"] >= 16
    assert evidence["summary"]["old_acceptance_rate"] == pytest.approx(
        evidence["summary"]["old_accepted_count"] / 24
    )


def test_strict_validator_rejects_all_mutations(evidence):
    assert evidence["summary"]["strict_rejected_count"] == 24
    assert evidence["summary"]["all_strict_rejected"] is True
    assert all(row["strict_validator_accepted"] is False for row in evidence["mutations"])
    assert all(row["strict_validator_error"] for row in evidence["mutations"])


@pytest.mark.parametrize("mutation_id", [item.identifier for item in AUDIT.MUTATIONS])
def test_each_mutation_is_rejected_with_a_reason(evidence, mutation_id):
    row = next(item for item in evidence["mutations"] if item["id"] == mutation_id)
    assert row["old_validator_accepted"] is True
    assert row["strict_validator_accepted"] is False
    assert row["strict_validator_error"].startswith("ValueError:")


def test_strict_rejects_extra_metric_field(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    _row(changed, "gemm")["metrics"]["unexpected"] = "value"
    with pytest.raises(ValueError, match="gemm metrics fields"):
        AUDIT.validate_report_strict(changed)


def test_strict_rejects_missing_metric_field(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    _row(changed, "import")["metrics"].pop("torch_version")
    with pytest.raises(ValueError, match="import metrics fields"):
        AUDIT.validate_report_strict(changed)


def test_strict_accepts_well_formed_import_failure(evidence):
    failed = _import_failure_report(evidence["baseline"])
    AUDIT.validate_report_strict(failed)
    assert failed["summary"]["overall"] == "FAIL"
    assert [row["status"] for row in failed["checks"]] == ["FAIL", "SKIP", "SKIP", "SKIP"]


def test_strict_rejects_unredacted_failure_path(evidence):
    failed = _import_failure_report(evidence["baseline"])
    failed["checks"][0]["error"]["message"] = "cannot import /root/private/module.py"
    with pytest.raises(ValueError, match="unredacted path"):
        AUDIT.validate_report_strict(failed)


def test_strict_rejects_environment_after_import_failure(evidence):
    failed = _import_failure_report(evidence["baseline"])
    failed["environment"]["torch_version"] = "2.7.1"
    with pytest.raises(ValueError, match="environment must be empty"):
        AUDIT.validate_report_strict(failed)


def test_strict_rejects_boolean_environment_thread_count(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    changed["environment"]["torch_num_threads"] = True
    with pytest.raises(ValueError, match="environment.torch_num_threads type"):
        AUDIT.validate_report_strict(changed)


def test_strict_rejects_inconsistent_mass_accounting(evidence):
    changed = copy.deepcopy(evidence["baseline"])
    metrics = _row(changed, "single_step")["metrics"]
    metrics["mass_before"] = 1.0
    metrics["mass_after"] = 2.0
    metrics["mass_relative_drift"] = 0.0
    with pytest.raises(ValueError, match="mass_relative_drift consistency"):
        AUDIT.validate_report_strict(changed)


def test_evidence_validator_rejects_summary_drift(evidence):
    changed = copy.deepcopy(evidence)
    changed["summary"]["strict_rejected_count"] -= 1
    with pytest.raises(ValueError, match="summary"):
        AUDIT.validate_evidence(changed)


def test_subject_identity_is_bound_to_commit_and_files(evidence):
    subject = evidence["subject"]
    assert len(subject["commit"]) == 40
    assert set(subject["files"]) == {
        "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
        "tests/test_theme_siteadapt_1229_1625_80_wheel_smoke.py",
        "docs/theme_siteadapt_1229_1625_80_wheel_smoke.md",
    }
    assert all(len(value) == 64 for value in subject["files"].values())


def test_cli_writes_and_checks_reproducible_evidence(evidence, tmp_path):
    output = tmp_path / "audit.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    generated = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr[-1000:]
    AUDIT.validate_evidence(json.loads(output.read_text(encoding="utf-8")))
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr[-1000:]
    result = json.loads(checked.stdout)
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["checked_mutations"] == 24
