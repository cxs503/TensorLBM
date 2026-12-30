from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1249_77_test_tool", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = _load_tool()


@pytest.fixture(scope="module")
def report():
    return MODULE.run_suite(threads=1)


def _step(report):
    return report["d3q19_step"]


def _base_row(report, name):
    return next(row for row in report["base"]["checks"] if row["name"] == name)


def _flip_hash(value):
    return ("0" if value[0] != "0" else "1") + value[1:]


def _set_summary_drift(report):
    report["summary"]["passed"] += 1


def _set_nonfinite(report):
    _step(report)["metrics"]["reference_max_abs_error"] = float("nan")


def _set_tolerance_inflation(report):
    _step(report)["metrics"]["tolerance"] = 1.0


def _set_wrong_grid(report):
    _step(report)["metrics"]["grid"] = [5, 5, 4]


def _set_wrong_dtype(report):
    _step(report)["metrics"]["dtype"] = "float32"


def _set_wrong_tau(report):
    _step(report)["metrics"]["tau"] = 0.7


def _set_mass_inconsistency(report):
    _step(report)["metrics"]["mass_after"] *= 2.0


def _set_negative_population(report):
    _step(report)["metrics"]["min_population"] = -1.0


def _set_reference_error_above_gate(report):
    _step(report)["metrics"]["reference_max_abs_error"] = 2e-12


def _set_stream_error_above_gate(report):
    _step(report)["metrics"]["stream_roll_max_abs_error"] = 2e-12


def _set_bad_hash(report):
    _step(report)["metrics"]["output_sha256"] = "not-a-hash"


def _set_extra_metric(report):
    _step(report)["metrics"]["unexpected"] = 1


def _set_boolean_duration(report):
    _step(report)["duration_s"] = True


def _set_invalid_timestamp(report):
    report["started_at"] = "not-a-time"


def _set_short_total_duration(report):
    report["duration_s"] = 0.0


def _set_illegal_skip(report):
    report["d3q19_step"] = {
        "name": MODULE.D3Q19_NAME,
        "status": "SKIP",
        "duration_s": 0.0,
        "reason": "not allowed here",
    }
    report["summary"] = MODULE._expected_summary(report["base"], report["d3q19_step"])


def _set_base_mutation(report):
    _base_row(report, "gemm")["metrics"]["relative_max_error"] = 2e-12


def _set_source_drift(report):
    report["source"]["tool_sha256"] = _flip_hash(report["source"]["tool_sha256"])


INVALID_MUTATIONS = (
    _set_summary_drift,
    _set_nonfinite,
    _set_tolerance_inflation,
    _set_wrong_grid,
    _set_wrong_dtype,
    _set_wrong_tau,
    _set_mass_inconsistency,
    _set_negative_population,
    _set_reference_error_above_gate,
    _set_stream_error_above_gate,
    _set_bad_hash,
    _set_extra_metric,
    _set_boolean_duration,
    _set_invalid_timestamp,
    _set_short_total_duration,
    _set_illegal_skip,
    _set_base_mutation,
    _set_source_drift,
)


def _coherent_version(report, key, value):
    report["base"]["environment"][key] = value
    _base_row(report, "import")["metrics"][key] = value


def _forge_python_version(report):
    _coherent_version(report, "python_version", "0.0.0")


def _forge_torch_version(report):
    _coherent_version(report, "torch_version", "0.0.0")


def _forge_numpy_version(report):
    _coherent_version(report, "numpy_version", "0.0.0")


def _forge_tensorlbm_version(report):
    _coherent_version(report, "tensorlbm_version", "0.0.0")


def _forge_thread_count(report):
    report["base"]["environment"]["torch_num_threads"] = 2
    _base_row(report, "import")["metrics"]["torch_num_threads"] = 2


def _forge_linalg_residual(report):
    _base_row(report, "linalg")["metrics"]["inverse_residual_max"] = 5e-13


def _forge_linalg_backend(report):
    key = "torch_linalg_inv_available"
    _base_row(report, "linalg")["metrics"][key] = not _base_row(report, "linalg")["metrics"][key]


def _forge_gemm_absolute_error(report):
    _base_row(report, "gemm")["metrics"]["absolute_max_error"] = 1.0


def _forge_base_mass_scale(report):
    metrics = _base_row(report, "single_step")["metrics"]
    metrics["mass_before"] *= 2.0
    metrics["mass_after"] *= 2.0


def _forge_base_reference_error(report):
    _base_row(report, "single_step")["metrics"]["reference_max_abs_error"] = 5e-13


def _forge_d3q19_mass_scale(report):
    metrics = _step(report)["metrics"]
    metrics["mass_before"] *= 2.0
    metrics["mass_after"] *= 2.0


def _forge_d3q19_output_hash(report):
    metrics = _step(report)["metrics"]
    metrics["output_sha256"] = _flip_hash(metrics["output_sha256"])


def _forge_d3q19_reference_error(report):
    _step(report)["metrics"]["reference_max_abs_error"] = 5e-13


def _forge_coherent_import_failure(report):
    base = report["base"]
    base["environment"] = {key: None for key in base["environment"]}
    base["checks"] = [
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
            for name in MODULE.BASE.CHECK_NAMES[1:]
        ],
    ]
    base["duration_s"] = 0.0
    base["summary"] = MODULE.BASE.summarize(base["checks"])
    report["d3q19_step"] = MODULE._skipped_step()
    report["duration_s"] = 0.0
    report["summary"] = MODULE._expected_summary(base, report["d3q19_step"])


REPLAY_MUTATIONS = (
    _forge_python_version,
    _forge_torch_version,
    _forge_numpy_version,
    _forge_tensorlbm_version,
    _forge_thread_count,
    _forge_linalg_residual,
    _forge_linalg_backend,
    _forge_gemm_absolute_error,
    _forge_base_mass_scale,
    _forge_base_reference_error,
    _forge_d3q19_mass_scale,
    _forge_d3q19_output_hash,
    _forge_d3q19_reference_error,
    _forge_coherent_import_failure,
)


def test_real_suite_reports_five_passes(report):
    assert report["summary"] == {
        "total": 5,
        "passed": 5,
        "failed": 0,
        "skipped": 0,
        "overall": "PASS",
        "base_overall": "PASS",
        "d3q19_overall": "PASS",
    }
    assert [row["name"] for row in report["base"]["checks"]] == list(MODULE.BASE.CHECK_NAMES)
    assert _step(report)["name"] == MODULE.D3Q19_NAME


def test_base_suite_keeps_four_check_contract(report):
    assert report["base"]["summary"]["passed"] == 4
    assert report["base"]["summary"]["total"] == 4
    MODULE.BASE.validate_report(report["base"])


def test_d3q19_metrics_meet_predeclared_gates(report):
    metrics = _step(report)["metrics"]
    assert metrics["grid"] == [6, 5, 4]
    assert metrics["dtype"] == "float64"
    assert metrics["tau"] == 0.8
    assert metrics["directions"] == 19
    assert metrics["mass_relative_drift"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["moment_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["equilibrium_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["reference_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["stream_roll_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
    assert metrics["min_population"] > 0.0
    assert metrics["finite"] is True


def test_independent_reference_is_stationary_for_uniform_equilibrium():
    initial = MODULE._equilibrium_numpy(
        np.ones(MODULE.GRID, dtype=np.float64),
        np.zeros(MODULE.GRID, dtype=np.float64),
        np.zeros(MODULE.GRID, dtype=np.float64),
        np.zeros(MODULE.GRID, dtype=np.float64),
    )
    reference = MODULE._reference_step(initial, MODULE.TAU)
    assert float(np.max(np.abs(reference - initial))) <= MODULE.NUMERICAL_TOLERANCE


def test_independent_lattice_table_matches_production_order():
    from tensorlbm.d3q19 import C, W_EXACT64

    np.testing.assert_array_equal(np.asarray(MODULE.D3Q19_C), C.numpy())
    np.testing.assert_array_equal(np.asarray(MODULE.D3Q19_W), W_EXACT64.numpy())


def test_output_hash_binds_production_output(report):
    initial = MODULE._initial_populations()
    got, _ = MODULE._production_step(initial, MODULE.TAU)
    assert MODULE._sha256_array(initial) == _step(report)["metrics"]["input_sha256"]
    assert MODULE._sha256_array(got) == _step(report)["metrics"]["output_sha256"]


def test_validator_accepts_real_report(report):
    MODULE.validate_report(report)


@pytest.mark.parametrize("mutate", INVALID_MUTATIONS, ids=[item.__name__ for item in INVALID_MUTATIONS])
def test_validator_rejects_material_mutations(report, mutate):
    changed = copy.deepcopy(report)
    mutate(changed)
    with pytest.raises(ValueError):
        MODULE.validate_report(changed)


def test_validator_accepts_coherent_honest_failure(report):
    changed = copy.deepcopy(report)
    _forge_coherent_import_failure(changed)
    MODULE.validate_report(changed)
    assert changed["summary"]["overall"] == "FAIL"
    assert changed["summary"]["failed"] == 1
    assert changed["summary"]["skipped"] == 4


def test_stable_report_ignores_only_wall_clock_fields(report):
    changed = copy.deepcopy(report)
    changed["started_at"] = "2000-01-01T00:00:00+00:00"
    changed["finished_at"] = "2000-01-01T00:00:01+00:00"
    changed["duration_s"] = 123.0
    changed["base"]["started_at"] = "2000-01-01T00:00:00+00:00"
    changed["base"]["finished_at"] = "2000-01-01T00:00:01+00:00"
    changed["base"]["duration_s"] = 122.0
    for row in changed["base"]["checks"]:
        row["duration_s"] = 1.0
    changed["d3q19_step"]["duration_s"] = 1.0
    assert MODULE._diff(MODULE._stable_report(report), MODULE._stable_report(changed)) == []


def test_check_evidence_accepts_real_report(report, tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    result = MODULE.check_evidence(path, threads=1)
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["checked_checks"] == 5


@pytest.mark.parametrize("mutate", REPLAY_MUTATIONS, ids=[item.__name__ for item in REPLAY_MUTATIONS])
def test_replay_rejects_coherent_semantic_forgeries(report, tmp_path, mutate):
    changed = copy.deepcopy(report)
    mutate(changed)
    # The mutation must be internally valid; rejection therefore comes from
    # fresh execution binding rather than from the structural validator.
    MODULE.validate_report(changed)
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    result = MODULE.check_evidence(path, threads=1)
    assert result["ok"] is False
    assert result["mismatches"]


def _cli_environment():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    return environment


def test_cli_writes_valid_json_and_exits_zero(tmp_path):
    output = tmp_path / "report.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--threads", "1", "--output", str(output)],
        cwd=ROOT,
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    from_stdout = json.loads(completed.stdout)
    from_file = json.loads(output.read_text(encoding="utf-8"))
    assert from_file == from_stdout
    assert from_file["summary"]["overall"] == "PASS"
    MODULE.validate_report(from_file)


def test_cli_check_accepts_real_and_rejects_mutation(report, tmp_path):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(report), encoding="utf-8")
    accepted = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(real), "--threads", "1"],
        cwd=ROOT,
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert accepted.returncode == 0, accepted.stderr
    assert json.loads(accepted.stdout)["ok"] is True

    forged = copy.deepcopy(report)
    _forge_d3q19_output_hash(forged)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(forged), encoding="utf-8")
    rejected = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(bad), "--threads", "1"],
        cwd=ROOT,
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert rejected.returncode == 1
    assert json.loads(rejected.stdout)["ok"] is False


def test_cli_rejects_nonpositive_thread_count():
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--threads", "0"],
        cwd=ROOT,
        env=_cli_environment(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 2
    assert "must be positive" in completed.stderr


def test_run_suite_rejects_nonpositive_thread_count():
    with pytest.raises(ValueError, match="positive integer"):
        MODULE.run_suite(threads=0)



def test_two_thread_run_and_replay(tmp_path):
    report = MODULE.run_suite(threads=2)
    assert report["base"]["environment"]["torch_num_threads"] == 2
    assert report["summary"]["overall"] == "PASS"
    path = tmp_path / "two-thread.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert MODULE.check_evidence(path, threads=2)["ok"] is True

def test_d3q19_check_is_deterministic(report):
    repeated = MODULE.check_d3q19_step()
    assert repeated == _step(report)["metrics"]
