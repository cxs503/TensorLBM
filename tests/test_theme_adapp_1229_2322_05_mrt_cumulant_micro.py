"""Adversarial and regression tests for the MRT/cumulant AD microbenchmark."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_adapp_1229_2322_05_mrt_cumulant_micro.py"
SCHEMA = ROOT / "tools" / "theme_adapp_1229_2322_05_mrt_cumulant_micro.schema.json"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_2322_05_micro", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return MODULE.run_benchmark(grid=4, repeats=3, warmup=1, git_sha="a" * 40)


@pytest.fixture(scope="module")
def regression_report(report: dict[str, object]) -> dict[str, object]:
    value = copy.deepcopy(report)
    value["regression"] = MODULE.compare_to_baseline(value, report, max_ratio=1.35)
    value["summary"]["all_gates_passed"] = bool(
        value["summary"]["all_gates_passed"] and value["regression"]["passed"]
    )
    MODULE.validate_report(value)
    return value


def _scale_timings(report: dict[str, object], factor: float) -> dict[str, object]:
    value = copy.deepcopy(report)
    for row in value["workloads"]:
        for phase in MODULE.PHASES:
            row["samples_ms"][phase] = [sample * factor for sample in row["samples_ms"][phase]]
            for key in ("median_ms", "min_ms", "max_ms"):
                row[f"{phase}_ms"][key] *= factor
            row[f"{phase}_mlups"] /= factor
    MODULE.validate_report(value)
    return value


def test_real_report_validates(report: dict[str, object]) -> None:
    MODULE.validate_report(report)
    assert report["summary"]["workload_count"] == 8
    assert report["summary"]["gemm_workload_count"] == 4
    assert report["summary"]["all_gates_passed"] is True


def test_json_schema_accepts_real_report(report: dict[str, object]) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(report, schema)


def test_correctness_coverage_and_nonzero_rate_directions(report: dict[str, object]) -> None:
    rows = report["correctness"]
    assert len(rows) == 8
    assert sum(len(row["directions"]) for row in rows) == 20
    assert sum(row["forward_relative_max_error"] is not None for row in rows) == 4
    for row in rows:
        rate = next(item for item in row["directions"] if item["direction"] == "rate")
        assert abs(rate["ad"]) > 0.0
        assert abs(rate["fd"]) > 0.0
        assert rate["relative_error"] <= MODULE.FD_TOLERANCE
        assert row["negative_control_relative_difference"] > MODULE.NEGATIVE_CONTROL_TOLERANCE


def test_default_configuration_meets_ten_second_budget() -> None:
    value = MODULE.run_benchmark(git_sha="b" * 40)
    assert value["config"]["grid"] == 8
    assert value["config"]["repeats"] == 5
    assert value["summary"]["duration_s"] <= 10.0
    assert value["summary"]["all_gates_passed"] is True


def test_markdown_is_generated_from_report(report: dict[str, object]) -> None:
    text = MODULE.render_markdown(report)
    assert text.startswith("# tensorlbm.adapp.t13.mrt_cumulant_micro.v1")
    for row in report["workloads"]:
        assert str(row["workload_id"]) in text
    assert "| workload | direction | AD | FD | relative error | pass |" in text
    assert f"{float(report['summary']['duration_s']):.6f}" in text


def test_cli_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--markdown-out", str(markdown),
         "--grid", "4", "--repeats", "3", "--warmup", "1", "--git-sha", "c" * 40],
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    result = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_report(result)
    assert result["summary"]["all_gates_passed"] is True
    assert markdown.read_text(encoding="utf-8").startswith("# tensorlbm.adapp.t13.mrt_cumulant_micro.v1")


def test_identical_baseline_passes(report: dict[str, object]) -> None:
    gate = MODULE.compare_to_baseline(report, copy.deepcopy(report), max_ratio=1.35)
    assert gate["compatible"] is True
    assert gate["passed"] is True
    assert len(gate["rows"]) == 24
    assert all(row["ratio"] == pytest.approx(1.0) for row in gate["rows"])


def test_baseline_detects_timing_regression(report: dict[str, object]) -> None:
    faster_baseline = _scale_timings(report, 0.5)
    gate = MODULE.compare_to_baseline(report, faster_baseline, max_ratio=1.35)
    assert gate["compatible"] is True
    assert gate["passed"] is False
    assert len(gate["rows"]) == 24
    assert all(row["ratio"] == pytest.approx(2.0) for row in gate["rows"])


def test_baseline_rejects_environment_mismatch(report: dict[str, object]) -> None:
    baseline = copy.deepcopy(report)
    baseline["environment"]["torch"] = "different-runtime"
    gate = MODULE.compare_to_baseline(report, baseline, max_ratio=1.35)
    assert gate["compatible"] is False
    assert gate["passed"] is False
    assert gate["rows"] == []
    assert gate["reason"]


def test_cli_returns_nonzero_on_baseline_regression(tmp_path: Path, report: dict[str, object]) -> None:
    baseline = _scale_timings(report, 0.5)
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline, allow_nan=False), encoding="utf-8")
    out = tmp_path / "candidate.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--grid", "4", "--repeats", "3",
         "--warmup", "1", "--git-sha", "d" * 40, "--baseline", str(baseline_path)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 1, proc.stderr[-800:]
    result = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_report(result)
    assert result["regression"]["passed"] is False
    assert result["summary"]["all_gates_passed"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid": 3}, {"grid": True}, {"repeats": 2}, {"warmup": -1}, {"threads": 0},
        {"max_duration_s": 0.0}, {"max_duration_s": float("nan")},
        {"max_regression_ratio": 1.0}, {"git_sha": "xyz"},
    ],
)
def test_invalid_run_configuration_fails_before_compute(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        MODULE.run_benchmark(**kwargs)


def _mutate_schema_version(value: dict[str, object]) -> None:
    value["schema_version"] = "wrong"


def _mutate_kind(value: dict[str, object]) -> None:
    value["kind"] = "wrong"


def _mutate_git_sha(value: dict[str, object]) -> None:
    value["git_sha"] = "xyz"


def _mutate_created_utc(value: dict[str, object]) -> None:
    value["created_utc"] = ""


def _mutate_grid(value: dict[str, object]) -> None:
    value["config"]["grid"] += 1


def _mutate_repeats(value: dict[str, object]) -> None:
    value["config"]["repeats"] = 2


def _mutate_threads(value: dict[str, object]) -> None:
    value["config"]["threads"] = 0


def _mutate_fd_step(value: dict[str, object]) -> None:
    value["config"]["fd_step"] = 1e-5


def _mutate_device(value: dict[str, object]) -> None:
    value["environment"]["device"] = "other"


def _mutate_summary_count(value: dict[str, object]) -> None:
    value["summary"]["workload_count"] = 7


def _mutate_duration_nan(value: dict[str, object]) -> None:
    value["summary"]["duration_s"] = float("nan")


def _mutate_duration_flag(value: dict[str, object]) -> None:
    value["summary"]["duration_within_budget"] = False


def _mutate_summary_forward(value: dict[str, object]) -> None:
    value["summary"]["max_forward_relative_error"] = 0.0


def _mutate_cells(value: dict[str, object]) -> None:
    value["workloads"][0]["cells"] += 1


def _mutate_sample_count(value: dict[str, object]) -> None:
    value["workloads"][0]["samples_ms"]["forward"].pop()


def _mutate_sample_nan(value: dict[str, object]) -> None:
    value["workloads"][0]["samples_ms"]["forward"][0] = float("nan")


def _mutate_timing_median(value: dict[str, object]) -> None:
    value["workloads"][0]["forward_ms"]["median_ms"] *= 2.0


def _mutate_mlups(value: dict[str, object]) -> None:
    value["workloads"][0]["forward_mlups"] *= 2.0


def _mutate_control_ratio(value: dict[str, object]) -> None:
    value["workloads"][4]["control"]["forward_latency_ratio"] *= 2.0


def _mutate_eager_control(value: dict[str, object]) -> None:
    value["workloads"][0]["control"] = copy.deepcopy(value["workloads"][4]["control"])


def _mutate_correctness_reference(value: dict[str, object]) -> None:
    value["correctness"][4]["reference_id"] = "eager_cumulant_periodic"


def _mutate_forward_pass(value: dict[str, object]) -> None:
    value["correctness"][4]["forward_pass"] = False


def _mutate_negative_control_pass(value: dict[str, object]) -> None:
    value["correctness"][0]["negative_control_pass"] = False


def _mutate_direction_order(value: dict[str, object]) -> None:
    value["correctness"][0]["directions"].reverse()


def _mutate_direction_pass(value: dict[str, object]) -> None:
    value["correctness"][0]["directions"][0]["pass"] = False


def _mutate_rate_key(value: dict[str, object]) -> None:
    value["workloads"][0]["rate_key"] = "omega_even"


def _mutate_duplicate_workload(value: dict[str, object]) -> None:
    value["workloads"][1] = copy.deepcopy(value["workloads"][0])


def _mutate_duplicate_correctness(value: dict[str, object]) -> None:
    value["correctness"][1] = copy.deepcopy(value["correctness"][0])


def _mutate_all_gates(value: dict[str, object]) -> None:
    value["summary"]["all_gates_passed"] = False


@pytest.mark.parametrize(
    "mutate",
    [
        _mutate_schema_version, _mutate_kind, _mutate_git_sha, _mutate_created_utc,
        _mutate_grid, _mutate_repeats, _mutate_threads, _mutate_fd_step, _mutate_device,
        _mutate_summary_count, _mutate_duration_nan, _mutate_duration_flag,
        _mutate_summary_forward, _mutate_cells, _mutate_sample_count, _mutate_sample_nan,
        _mutate_timing_median, _mutate_mlups, _mutate_control_ratio, _mutate_eager_control,
        _mutate_correctness_reference, _mutate_forward_pass, _mutate_negative_control_pass,
        _mutate_direction_order, _mutate_direction_pass, _mutate_rate_key,
        _mutate_duplicate_workload, _mutate_duplicate_correctness, _mutate_all_gates,
    ],
)
def test_report_mutations_fail_closed(report: dict[str, object], mutate) -> None:
    value = copy.deepcopy(report)
    mutate(value)
    with pytest.raises(ValueError):
        MODULE.validate_report(value)


def _mutate_regression_ratio(value: dict[str, object]) -> None:
    value["regression"]["rows"][0]["ratio"] *= 2.0


def _mutate_regression_pass(value: dict[str, object]) -> None:
    value["regression"]["rows"][0]["passed"] = False


def _mutate_regression_coverage(value: dict[str, object]) -> None:
    value["regression"]["rows"].pop()


@pytest.mark.parametrize(
    "mutate", [_mutate_regression_ratio, _mutate_regression_pass, _mutate_regression_coverage]
)
def test_regression_mutations_fail_closed(regression_report: dict[str, object], mutate) -> None:
    value = copy.deepcopy(regression_report)
    mutate(value)
    with pytest.raises(ValueError):
        MODULE.validate_report(value)
