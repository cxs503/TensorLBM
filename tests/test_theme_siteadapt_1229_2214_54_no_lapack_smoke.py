from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_siteadapt_1229_2214_54_no_lapack_smoke.py"
SPEC = importlib.util.spec_from_file_location("no_lapack_smoke_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = smoke
SPEC.loader.exec_module(smoke)


@pytest.fixture(scope="module")
def suite_report() -> dict[str, object]:
    return smoke.run_suite(threads=1)


def _row(report: dict[str, object], mode: str, name: str) -> dict[str, object]:
    worker = report[mode]
    return next(row for row in worker["checks"] if row["name"] == name)  # type: ignore[index]


def _set_top_overall(report: dict[str, object]) -> None:
    report["summary"]["overall"] = "FAIL"  # type: ignore[index]


def _relax_numerical_tolerance(report: dict[str, object]) -> None:
    report["config"]["numerical_tolerance"] = 1e-6  # type: ignore[index]


def _disable_injection(report: dict[str, object]) -> None:
    report["no_lapack"]["injection"]["enabled"] = False  # type: ignore[index]


def _drift_probe_count(report: dict[str, object]) -> None:
    calls = report["no_lapack"]["injection"]["probe_calls"]  # type: ignore[index]
    calls["torch.linalg.inv"] = 0


def _zero_runtime_fallback(report: dict[str, object]) -> None:
    calls = report["no_lapack"]["injection"]["runtime_calls"]  # type: ignore[index]
    calls["torch.linalg.inv"] = 0


def _false_comparison(report: dict[str, object]) -> None:
    report["comparison"]["passed"] = False  # type: ignore[index]


def _drift_comparison(report: dict[str, object]) -> None:
    report["comparison"]["linalg_inverse_relative_difference"] = 0.5  # type: ignore[index]


def _nonfinite_metric(report: dict[str, object]) -> None:
    _row(report, "no_lapack", "gemm")["metrics"]["relative_max_error"] = float("nan")


def _swap_checks(report: dict[str, object]) -> None:
    checks = report["no_lapack"]["checks"]  # type: ignore[index]
    checks[1], checks[2] = checks[2], checks[1]


def _illegal_skip(report: dict[str, object]) -> None:
    row = _row(report, "no_lapack", "linalg")
    row.clear()
    row.update({"name": "linalg", "status": "SKIP", "duration_s": 0.0, "reason": "bypass"})


def _drift_summary(report: dict[str, object]) -> None:
    report["summary"]["checks_passed"] = 9  # type: ignore[index]


def _wrong_worker_mode(report: dict[str, object]) -> None:
    report["no_lapack"]["mode"] = "control"  # type: ignore[index]


def _thread_drift(report: dict[str, object]) -> None:
    report["no_lapack"]["environment"]["torch_num_threads"] = 2  # type: ignore[index]


def _bad_hash(report: dict[str, object]) -> None:
    _row(report, "no_lapack", "d2q9_step")["metrics"]["output_sha256"] = "not-a-hash"


def _bad_matrix_shape(report: dict[str, object]) -> None:
    _row(report, "no_lapack", "linalg")["metrics"]["inverse_values"].pop()


def _extra_top_field(report: dict[str, object]) -> None:
    report["unexpected"] = True


MUTATIONS = (
    _set_top_overall,
    _relax_numerical_tolerance,
    _disable_injection,
    _drift_probe_count,
    _zero_runtime_fallback,
    _false_comparison,
    _drift_comparison,
    _nonfinite_metric,
    _swap_checks,
    _illegal_skip,
    _drift_summary,
    _wrong_worker_mode,
    _thread_drift,
    _bad_hash,
    _bad_matrix_shape,
    _extra_top_field,
)


def test_suite_passes_all_ten_checks(suite_report: dict[str, object]) -> None:
    assert suite_report["summary"]["overall"] == "PASS"
    assert suite_report["summary"]["checks_passed"] == 10
    assert suite_report["summary"]["checks_failed"] == 0
    assert suite_report["summary"]["checks_skipped"] == 0
    smoke.validate_report(suite_report)


def test_control_and_no_lapack_each_pass_five_checks(
    suite_report: dict[str, object],
) -> None:
    for mode in ("control", "no_lapack"):
        worker = suite_report[mode]
        assert worker["summary"] == {
            "overall": "PASS",
            "passed": 5,
            "failed": 0,
            "skipped": 0,
        }
        assert [row["name"] for row in worker["checks"]] == list(smoke.CHECK_NAMES)


def test_all_thirty_lapack_entry_points_are_probed(
    suite_report: dict[str, object],
) -> None:
    injection = suite_report["no_lapack"]["injection"]
    assert len(smoke.LAPACK_TARGETS) == 30
    assert injection["patched_functions"] == list(smoke.LAPACK_LABELS)
    assert injection["probe_calls"] == {label: 1 for label in smoke.LAPACK_LABELS}
    assert injection["probe_passed"] is True


def test_no_lapack_runtime_really_exercises_fallbacks(
    suite_report: dict[str, object],
) -> None:
    calls = suite_report["no_lapack"]["injection"]["runtime_calls"]
    assert calls["torch.linalg.inv"] >= 2
    assert calls["torch.linalg.matrix_rank"] >= 2
    assert calls["numpy.linalg.inv"] >= 2


def test_control_has_no_fault_injection(suite_report: dict[str, object]) -> None:
    assert suite_report["control"]["injection"] == {
        "enabled": False,
        "patched_functions": [],
        "probe_calls": {},
        "runtime_calls": {},
        "probe_passed": None,
    }


def test_numerical_metrics_meet_predeclared_tolerances(
    suite_report: dict[str, object],
) -> None:
    for mode in ("control", "no_lapack"):
        linalg = _row(suite_report, mode, "linalg")["metrics"]
        mrt = _row(suite_report, mode, "d3q19_mrt")["metrics"]
        gemm = _row(suite_report, mode, "gemm")["metrics"]
        step = _row(suite_report, mode, "d2q9_step")["metrics"]
        assert linalg["rank"] == 8
        assert linalg["inverse_residual_max"] <= smoke.NUMERICAL_TOLERANCE
        assert mrt["rank"] == 19
        assert mrt["two_sided_residual_max"] <= smoke.NUMERICAL_TOLERANCE
        assert gemm["relative_max_error"] <= smoke.NUMERICAL_TOLERANCE
        assert step["mass_relative_drift"] <= smoke.NUMERICAL_TOLERANCE
        assert step["reference_max_abs_error"] <= smoke.NUMERICAL_TOLERANCE


def test_control_and_no_lapack_outputs_agree(
    suite_report: dict[str, object],
) -> None:
    comparison = suite_report["comparison"]
    assert comparison["passed"] is True
    assert comparison["gemm_bitwise_equal"] is True
    assert comparison["d2q9_step_bitwise_equal"] is True
    assert comparison["linalg_inverse_relative_difference"] <= smoke.COMPARISON_TOLERANCE
    assert comparison["d3q19_inverse_relative_difference"] <= smoke.COMPARISON_TOLERANCE


@pytest.mark.parametrize(
    "mutate",
    MUTATIONS,
    ids=[mutate.__name__ for mutate in MUTATIONS],
)
def test_validator_rejects_material_mutations(
    suite_report: dict[str, object], mutate
) -> None:
    changed = copy.deepcopy(suite_report)
    mutate(changed)
    with pytest.raises(ValueError):
        smoke.validate_report(changed)


def test_validator_accepts_coherent_honest_failure(
    suite_report: dict[str, object],
) -> None:
    changed = copy.deepcopy(suite_report)
    worker = changed["no_lapack"]
    worker["environment"]["tensorlbm_version"] = None
    worker["injection"]["runtime_calls"] = {label: 0 for label in smoke.LAPACK_LABELS}
    worker["checks"] = [
        {
            "name": "import",
            "status": "FAIL",
            "duration_s": 0.0,
            "error": {"type": "RuntimeError", "message": "candidate import failed"},
        },
        *[
            {
                "name": name,
                "status": "SKIP",
                "duration_s": 0.0,
                "reason": "import check failed",
            }
            for name in smoke.CHECK_NAMES[1:]
        ],
    ]
    worker["summary"] = smoke._summarize_checks(worker["checks"])
    changed["comparison"] = smoke._build_comparison(changed["control"], worker)
    checks = changed["control"]["checks"] + worker["checks"]
    changed["summary"] = {
        "overall": "FAIL",
        "control_overall": "PASS",
        "no_lapack_overall": "FAIL",
        "comparison_passed": False,
        "checks_passed": sum(row["status"] == "PASS" for row in checks),
        "checks_failed": sum(row["status"] == "FAIL" for row in checks),
        "checks_skipped": sum(row["status"] == "SKIP" for row in checks),
    }
    smoke.validate_report(changed)
    assert changed["summary"]["overall"] == "FAIL"


def test_legacy_d2q9_inverse_reproduces_original_no_lapack_failure() -> None:
    import numpy as np
    from tensorlbm import solver

    blocker = smoke.LapackBlocker.install()
    try:
        blocker.probe()
        blocker.reset_runtime_calls()
        matrix = np.asarray(solver._M_D2Q9_DATA, dtype=np.float64)
        with pytest.raises(smoke.LapackDisabled, match="numpy.linalg.inv"):
            np.linalg.inv(matrix)
        inverse = np.asarray(solver._invert_d2q9(), dtype=np.float64)
        residual = max(
            float(np.max(np.abs(matrix @ inverse - np.eye(9)))),
            float(np.max(np.abs(inverse @ matrix - np.eye(9)))),
        )
        assert residual <= smoke.NUMERICAL_TOLERANCE
        assert blocker.snapshot()["numpy.linalg.inv"] >= 1
        assert blocker.snapshot()["torch.linalg.inv"] >= 1
    finally:
        blocker.restore()


def test_blocker_probes_counts_and_restores() -> None:
    import numpy as np

    torch_original = torch.linalg.inv
    numpy_original = np.linalg.inv
    blocker = smoke.LapackBlocker.install()
    try:
        probes = blocker.probe()
        assert probes == {label: 1 for label in smoke.LAPACK_LABELS}
        blocker.reset_runtime_calls()
        with pytest.raises(smoke.LapackDisabled, match="torch.linalg.inv"):
            torch.linalg.inv(None)
        assert blocker.snapshot()["torch.linalg.inv"] == 1
    finally:
        blocker.restore()
    assert torch.linalg.inv is torch_original
    assert np.linalg.inv is numpy_original


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_worker_rejects_invalid_thread_counts(threads) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        smoke.run_worker("control", threads)


def test_worker_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        smoke.run_worker("invalid", 1)


def test_serialization_rejects_nonfinite_numbers() -> None:
    with pytest.raises(ValueError):
        smoke._serialize({"value": float("nan")})


def test_error_redaction_removes_workspace_path() -> None:
    error = smoke._redact_error(RuntimeError(f"failure at {ROOT / 'private.py'}"))
    assert str(ROOT) not in error["message"]
    assert "private.py" in error["message"]


def test_cli_writes_byte_identical_json(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--threads", "1", "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    assert completed.stdout == output.read_bytes()
    report = json.loads(completed.stdout)
    smoke.validate_report(report)
    assert report["summary"]["overall"] == "PASS"


def test_cli_rejects_nonpositive_threads() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--threads", "0"],
        cwd=ROOT,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 2
    assert b"--threads must be positive" in completed.stderr
