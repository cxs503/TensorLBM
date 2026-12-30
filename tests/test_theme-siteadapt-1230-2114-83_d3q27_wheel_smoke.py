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
SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_2114_83_test_tool", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = _load_tool()


@pytest.fixture(scope="session")
def report():
    return MODULE.run_suite(threads=1)


def _step(report, mode="control"):
    return report[mode]["d3q27_step"]


def _flip_hash(value):
    return ("0" if value[0] != "0" else "1") + value[1:]


def _mutate_summary(report):
    report["summary"]["passed"] = 5


def _mutate_source(report):
    key = "src/tensorlbm/d3q27.py"
    report["source"][key] = _flip_hash(report["source"][key])


def _mutate_control_mode(report):
    report["control"]["mode"] = "no_lapack"


def _mutate_injection_disabled(report):
    report["no_lapack"]["injection"]["enabled"] = False


def _mutate_probe_failed(report):
    report["no_lapack"]["injection"]["probe_passed"] = False


def _mutate_runtime_rank(report):
    report["no_lapack"]["injection"]["runtime_calls"]["torch.linalg.matrix_rank"] = 0


def _mutate_d3q27_fallback(report):
    report["no_lapack"]["injection"]["d3q27_runtime_calls"]["torch.linalg.svdvals"] = 0


def _mutate_d3q27_unexpected_lapack(report):
    report["no_lapack"]["injection"]["d3q27_runtime_calls"]["torch.linalg.inv"] = 1


def _mutate_grid(report):
    _step(report)["metrics"]["grid"] = [5, 5, 4]


def _mutate_directions(report):
    _step(report)["metrics"]["directions"] = 19


def _mutate_dtype(report):
    _step(report)["metrics"]["dtype"] = "float32"


def _mutate_tolerance(report):
    _step(report)["metrics"]["tolerance"] = 1.0


def _mutate_mass(report):
    _step(report)["metrics"]["mass_after"] *= 2.0


def _mutate_momentum(report):
    _step(report)["metrics"]["momentum_relative_drift"] = 2e-12


def _mutate_collision_mass(report):
    _step(report)["metrics"]["collision_mass_relative_drift"] = 2e-12


def _mutate_reference_error(report):
    _step(report)["metrics"]["reference_max_abs_error"] = 2e-12


def _mutate_inplace_error(report):
    _step(report)["metrics"]["stream_inplace_max_abs_error"] = 2e-12


def _mutate_negative_population(report):
    _step(report)["metrics"]["min_population"] = -1.0


def _mutate_hash(report):
    _step(report)["metrics"]["output_sha256"] = "not-a-hash"


def _mutate_output_value(report):
    _step(report)["metrics"]["output_values"][0] += 1e-3


def _mutate_output_length(report):
    _step(report)["metrics"]["output_values"].pop()


def _mutate_nonfinite(report):
    _step(report)["metrics"]["output_values"][0] = float("nan")


def _mutate_extra_metric(report):
    _step(report)["metrics"]["unexpected"] = 1


def _mutate_illegal_skip(report):
    report["control"]["d3q27_step"] = {
        "name": MODULE.D3Q27_NAME,
        "status": "SKIP",
        "duration_s": 0.0,
        "reason": "not allowed here",
    }


def _mutate_comparison(report):
    report["comparison"]["passed"] = False


def _mutate_comparison_value(report):
    report["comparison"]["d3q27_output_relative_difference"] = 2e-12


def _mutate_duration(report):
    report["duration_s"] = -1.0


def _mutate_timestamp(report):
    report["started_at"] = "not-a-time"


def _mutate_extra_top(report):
    report["unexpected"] = 1


def _mutate_d3q19_base(report):
    row = next(item for item in report["control"]["d3q19"]["base"]["checks"] if item["name"] == "gemm")
    row["metrics"]["relative_max_error"] = 2e-12


MUTATIONS = (
    _mutate_summary,
    _mutate_source,
    _mutate_control_mode,
    _mutate_injection_disabled,
    _mutate_probe_failed,
    _mutate_runtime_rank,
    _mutate_d3q27_fallback,
    _mutate_d3q27_unexpected_lapack,
    _mutate_grid,
    _mutate_directions,
    _mutate_dtype,
    _mutate_tolerance,
    _mutate_mass,
    _mutate_momentum,
    _mutate_collision_mass,
    _mutate_reference_error,
    _mutate_inplace_error,
    _mutate_negative_population,
    _mutate_hash,
    _mutate_output_value,
    _mutate_output_length,
    _mutate_nonfinite,
    _mutate_extra_metric,
    _mutate_illegal_skip,
    _mutate_comparison,
    _mutate_comparison_value,
    _mutate_duration,
    _mutate_timestamp,
    _mutate_extra_top,
    _mutate_d3q19_base,
)


def test_real_suite_passes_six_checks_per_mode(report):
    assert report["summary"]["overall"] == "PASS"
    assert report["summary"]["passed"] == report["summary"]["total"] == 6
    assert report["summary"]["failed"] == report["summary"]["skipped"] == 0
    for mode in MODULE.MODES:
        assert report[mode]["summary"] == {
            "total": 6,
            "passed": 6,
            "failed": 0,
            "skipped": 0,
            "overall": "PASS",
        }


def test_d3q27_metrics_are_within_predeclared_tolerance(report):
    for mode in MODULE.MODES:
        metrics = _step(report, mode)["metrics"]
        assert metrics["reference_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["stream_inplace_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["mass_relative_drift"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["momentum_relative_drift"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["collision_mass_relative_drift"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["moment_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["equilibrium_max_abs_error"] <= MODULE.NUMERICAL_TOLERANCE
        assert metrics["min_population"] > 0.0


def test_no_lapack_worker_exercises_rank_and_inverse_fallbacks(report):
    injection = report["no_lapack"]["injection"]
    assert injection["enabled"] is True
    assert injection["probe_passed"] is True
    assert injection["runtime_calls"]["torch.linalg.matrix_rank"] >= 1
    assert injection["runtime_calls"]["torch.linalg.inv"] >= 1
    assert injection["runtime_calls"]["numpy.linalg.matrix_rank"] == 0
    assert injection["d3q27_runtime_calls"]["torch.linalg.svdvals"] >= 1
    assert sum(
        value for key, value in injection["d3q27_runtime_calls"].items()
        if key != "torch.linalg.svdvals"
    ) == 0


def test_control_and_no_lapack_d3q27_outputs_are_identical(report):
    assert report["comparison"]["passed"] is True
    assert report["comparison"]["d3q27_output_relative_difference"] == 0.0
    assert report["comparison"]["d3q27_input_sha256_equal"] is True
    assert report["comparison"]["d3q27_output_sha256_equal"] is True
    assert report["comparison"]["d3q19_output_sha256_equal"] is True


def test_source_identity_binds_tools_and_runtime_kernels(report):
    files = report["source"]
    assert "tools/theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py" in files
    assert "tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py" in files
    assert "src/tensorlbm/d3q27.py" in files
    assert "src/tensorlbm/solver3d.py" in files
    assert "src/tensorlbm/linalg_safe.py" in files
    assert "src/tensorlbm/perf_solver.py" in files
    assert len(files) > 1000
    assert all(len(value) == 64 for value in files.values())


def test_strict_json_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        MODULE._strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_rejects_nonfinite_constants():
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        MODULE._strict_json_loads('{"a": NaN}')


@pytest.mark.parametrize("mutation", MUTATIONS, ids=[item.__name__ for item in MUTATIONS])
def test_predeclared_mutation_is_rejected(report, mutation):
    changed = copy.deepcopy(report)
    mutation(changed)
    with pytest.raises((ValueError, AssertionError)):
        MODULE.validate_report(changed)


def test_output_hash_is_recomputed_from_raw_values(report):
    metrics = _step(report)["metrics"]
    assert MODULE._sha256_array(metrics["output_values"]) == metrics["output_sha256"]


def test_reference_error_is_independently_recomputable(report):
    import numpy as np

    metrics = _step(report)["metrics"]
    initial = MODULE._initial_populations()
    reference = MODULE._reference_step(initial, MODULE.TAU)
    output = np.asarray(metrics["output_values"], dtype=np.float64).reshape(
        (27, *MODULE.GRID)
    )
    assert float(np.max(np.abs(output - reference))) == metrics["reference_max_abs_error"]


def test_check_evidence_accepts_canonical(report, tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    result = MODULE.check_evidence(path, threads=1)
    assert result["ok"] is True
    assert result["mismatches"] == []
    assert result["checked_checks_per_mode"] == 6
    assert result["checked_worker_runs"] == 2


def test_check_evidence_rejects_mutated_report(report, tmp_path):
    changed = copy.deepcopy(report)
    _mutate_reference_error(changed)
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="reference_max_abs_error"):
        MODULE.check_evidence(path, threads=1)


def _run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_cli_check_accepts_canonical(report, tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    completed = _run_cli("--check", str(path))
    assert completed.returncode == 0, completed.stderr[-1000:]
    result = json.loads(completed.stdout)
    assert result["ok"] is True
    assert result["saved_overall"] == result["fresh_overall"] == "PASS"


def test_cli_check_rejects_predeclared_mutation(report, tmp_path):
    changed = copy.deepcopy(report)
    _mutate_inplace_error(changed)
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    completed = _run_cli("--check", str(path))
    assert completed.returncode == 1
    assert "stream_inplace_max_abs_error" in completed.stderr
