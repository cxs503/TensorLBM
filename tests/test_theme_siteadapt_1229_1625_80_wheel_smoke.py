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
SCRIPT = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"

SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1229_1625_80_wheel_smoke", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return MODULE.run_suite()


def test_current_wheel_passes_all_four_checks(report):
    assert report["summary"] == {
        "total": 4,
        "passed": 4,
        "failed": 0,
        "skipped": 0,
        "overall": "PASS",
    }
    assert [row["name"] for row in report["checks"]] == list(MODULE.CHECK_NAMES)
    assert all(row["status"] == "PASS" for row in report["checks"])
    MODULE.validate_report(report)


def test_import_check_exposes_versions_and_public_api(report):
    metrics = report["checks"][0]["metrics"]
    assert metrics["public_api_ok"] is True
    assert metrics["public_api_symbols"] == [
        "equilibrium",
        "macroscopic",
        "collide_bgk",
        "stream",
    ]
    assert metrics["torch_num_threads"] == MODULE.SMOKE_THREADS
    assert report["environment"]["torch_version"] == metrics["torch_version"]
    assert report["environment"]["tensorlbm_version"] == metrics["tensorlbm_version"]


def test_linalg_check_meets_residual_and_rank_gate(report):
    metrics = report["checks"][1]["metrics"]
    assert metrics["rank"] == metrics["matrix_size"] == 8
    assert metrics["inverse_residual_max"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["tolerance"] == MODULE.NUMERICAL_TOLERANCE


def test_gemm_check_matches_independent_scalar_reference(report):
    metrics = report["checks"][2]["metrics"]
    assert metrics["shape"] == [16, 19, 13]
    assert metrics["dtype"] == "float64"
    assert metrics["finite"] is True
    assert metrics["relative_max_error"] <= MODULE.NUMERICAL_TOLERANCE
    assert MODULE._python_gemm_reference([[1, 2], [3, 4]], [[5], [6]]) == [[17], [39]]


def test_single_step_conserves_mass_and_matches_independent_reference(report):
    metrics = report["checks"][3]["metrics"]
    assert metrics["grid"] == [16, 16]
    assert metrics["finite"] is True
    assert metrics["mass_relative_drift"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["reference_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["min_population"] > 0.0


def test_validator_rejects_summary_count_drift(report):
    broken = copy.deepcopy(report)
    broken["summary"]["passed"] += 1
    with pytest.raises(ValueError, match="summary"):
        MODULE.validate_report(broken)


def test_validator_rejects_nonfinite_metric(report):
    broken = copy.deepcopy(report)
    broken["checks"][2]["metrics"]["relative_max_error"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        MODULE.validate_report(broken)


def test_validator_rejects_missing_check(report):
    broken = copy.deepcopy(report)
    broken["checks"].pop()
    with pytest.raises(ValueError, match="checks length"):
        MODULE.validate_report(broken)


def test_validator_rejects_pass_that_violates_numerical_gate(report):
    broken = copy.deepcopy(report)
    broken["checks"][2]["metrics"]["relative_max_error"] = 2e-12
    with pytest.raises(ValueError, match="gemm.relative_max_error"):
        MODULE.validate_report(broken)


def test_validator_rejects_skip_without_import_failure(report):
    broken = copy.deepcopy(report)
    broken["checks"][1] = {
        "name": "linalg",
        "status": "SKIP",
        "duration_s": 0.0,
        "reason": "not allowed here",
    }
    broken["summary"] = MODULE.summarize(broken["checks"])
    with pytest.raises(ValueError, match="cannot skip"):
        MODULE.validate_report(broken)


def test_validator_rejects_environment_field_drift(report):
    broken = copy.deepcopy(report)
    broken["environment"]["unexpected"] = "value"
    with pytest.raises(ValueError, match="environment fields"):
        MODULE.validate_report(broken)


def test_run_check_records_exception_as_failure():
    def broken() -> dict[str, object]:
        raise RuntimeError("deliberate failure")

    row = MODULE.run_check("gemm", broken)
    assert row["status"] == "FAIL"
    assert row["error"]["type"] == "RuntimeError"
    assert row["error"]["message"] == "deliberate failure"
    assert "metrics" not in row


def test_run_check_rejects_nonfinite_check_output():
    row = MODULE.run_check("gemm", lambda: {"relative_max_error": float("inf")})
    assert row["status"] == "FAIL"
    assert row["error"]["type"] == "ValueError"
    assert "finite" in row["error"]["message"]


def test_import_failure_skips_dependent_checks():
    def broken_import() -> dict[str, object]:
        raise RuntimeError("candidate import failed")

    def must_not_run() -> dict[str, object]:
        raise AssertionError("dependent check ran after import failure")

    failed = MODULE.run_suite(
        checks=(
            ("import", broken_import),
            ("linalg", must_not_run),
            ("gemm", must_not_run),
            ("single_step", must_not_run),
        )
    )
    assert [row["status"] for row in failed["checks"]] == ["FAIL", "SKIP", "SKIP", "SKIP"]
    assert failed["summary"]["overall"] == "FAIL"
    assert failed["summary"]["failed"] == 1
    assert failed["summary"]["skipped"] == 3
    MODULE.validate_report(failed)


def test_safe_error_redacts_paths_and_flattens_lines():
    home = str(Path.home())
    error = MODULE._safe_error(RuntimeError(f"bad {home}/private\nsecond line"))
    assert home not in error["message"]
    assert "\n" not in error["message"]
    assert len(error["message"]) <= 300


def test_cli_writes_valid_json_and_exits_zero(tmp_path):
    output = tmp_path / "wheel-smoke.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    from_stdout = json.loads(completed.stdout)
    from_file = json.loads(output.read_text(encoding="utf-8"))
    assert from_file == from_stdout
    assert from_stdout["summary"]["overall"] == "PASS"
    MODULE.validate_report(from_stdout)


def test_cli_rejects_nonpositive_thread_count():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--threads", "0"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 2
    assert "must be positive" in completed.stderr
