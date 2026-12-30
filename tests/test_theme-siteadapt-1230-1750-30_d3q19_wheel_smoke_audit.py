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
SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-1750-30_d3q19_wheel_smoke_audit.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1750_30_test_tool", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = _load_tool()


@pytest.fixture(scope="module")
def baseline():
    report = MODULE.SUBJECT.run_suite(threads=1)
    bundle = MODULE.make_bundle(report)
    MODULE.validate_bundle_strict(bundle, require_pass=True)
    return bundle


def test_real_suite_passes_five_checks(baseline):
    assert baseline["report"]["summary"]["overall"] == "PASS"
    assert baseline["report"]["summary"]["passed"] == 5
    assert baseline["report"]["summary"]["total"] == 5
    assert baseline["report"]["summary"]["failed"] == 0
    assert baseline["report"]["summary"]["skipped"] == 0


def test_strict_gate_accepts_canonical_bundle(baseline):
    MODULE.validate_bundle_strict(baseline, require_pass=True)


def test_manifest_binds_subject_and_runtime_sources(baseline):
    files = baseline["source_manifest"]["files"]
    assert "tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py" in files
    assert "src/tensorlbm/solver3d.py" in files
    assert "src/tensorlbm/d3q19.py" in files
    assert "src/tensorlbm/linalg_safe.py" in files
    assert len(files) > 1000


def test_strict_json_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        MODULE.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_rejects_nonfinite_constants():
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        MODULE.strict_json_loads('{"a": NaN}')


@pytest.mark.parametrize(
    "mutation",
    MODULE.MUTATIONS,
    ids=[item.identifier for item in MODULE.MUTATIONS],
)
def test_predeclared_mutation_is_old_accepted_and_strict_rejected(baseline, mutation):
    row = MODULE._run_mutation(baseline, mutation)
    assert row["old_accepted"] is True, row
    assert row["strict_accepted"] is False, row


@pytest.mark.parametrize(
    "control",
    MODULE.CONTROLS,
    ids=[item[0] for item in MODULE.CONTROLS],
)
def test_legal_control_remains_accepted(baseline, control):
    identifier, builder = control
    text = builder(copy.deepcopy(baseline))
    accepted, error = MODULE._strict_accepts(text)
    assert accepted is True, (identifier, error)


def test_recomputed_metrics_match_real_report(baseline):
    metrics = MODULE.recompute_baseline_metrics(baseline["report"])
    assert metrics["base_check_count"] == 4
    assert metrics["base_metrics_match"] is True
    assert metrics["input_sha256_match"] is True
    assert metrics["output_sha256_match"] is True
    assert metrics["summary_matches"] is True
    assert metrics["mass_relative_drift"] <= MODULE.SUBJECT.NUMERICAL_TOLERANCE
    assert metrics["reference_max_abs_error"] <= MODULE.SUBJECT.NUMERICAL_TOLERANCE
    assert metrics["stream_roll_max_abs_error"] <= MODULE.SUBJECT.NUMERICAL_TOLERANCE


def test_check_bundle_evidence_accepts_canonical(baseline, tmp_path):
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    result = MODULE.check_bundle_evidence(path, threads=1, require_pass=True)
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["checked_checks"] == 5
    assert result["saved_overall"] == "PASS"
    assert result["fresh_overall"] == "PASS"


def test_check_bundle_evidence_rejects_reproducible_failure(baseline, tmp_path):
    changed = copy.deepcopy(baseline)
    MODULE._coherent_failure(changed["report"])
    path = tmp_path / "failure-bundle.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="smoke suite did not pass"):
        MODULE.check_bundle_evidence(path, threads=1, require_pass=True)


def test_source_drift_witness_reproduces_old_false_accept():
    witness = MODULE.run_source_drift_witness()
    assert witness["solver_hash_changed"] is True
    assert witness["run_returncode"] == 0
    assert witness["check_returncode"] == 0
    assert witness["old_check_ok"] is True
    assert witness["source_identity_equal_to_canonical"] is True


def test_import_failure_witness_reproduces_missing_structured_report():
    witness = MODULE.run_import_failure_crash_witness()
    assert witness["returncode"] == 1
    assert witness["structured_report_written"] is False
    assert witness["environment_error_reproduced"] is True


def test_cli_audit_returns_zero_and_reports_predeclared_counts(tmp_path):
    output = tmp_path / "audit.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--audit", "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
    summary = json.loads(completed.stdout)
    assert summary["all_expected"] is True
    assert summary["baseline_passed"] == 5
    assert summary["mutation_count"] == 16
    assert summary["old_accepted_count"] == 16
    assert summary["strict_rejected_count"] == 16
    assert summary["controls_accepted_count"] == 6
    assert output.is_file()
