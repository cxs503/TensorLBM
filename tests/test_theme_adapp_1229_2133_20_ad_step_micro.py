from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_adapp_1229_2133_20_ad_step_micro.py"
SCHEMA = (
    ROOT / "benchmarks/ad_step_micro_history/theme_adapp_1229_2133_20_ad_step_micro.schema.json"
)

SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_2133_20_ad_step_micro", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return MODULE.run_benchmark(git_sha="a" * 40)


def _scale_timings(report: dict[str, object], factor: float) -> dict[str, object]:
    """Scale every timing-derived field while keeping the report valid."""
    scaled = copy.deepcopy(report)
    for row in scaled["workloads"]:
        for phase in ("forward", "backward", "total"):
            row["samples_ms"][phase] = [float(value) * factor for value in row["samples_ms"][phase]]
            for key in ("median_ms", "min_ms", "max_ms"):
                row[f"{phase}_ms"][key] = float(row[f"{phase}_ms"][key]) * factor
            row[f"{phase}_mlups"] = float(row[f"{phase}_mlups"]) / factor
    by_id = {str(row["workload_id"]): row for row in scaled["workloads"]}
    for workload_id, control_id in MODULE.CONTROL_FOR.items():
        row = by_id[workload_id]
        control = by_id[control_id]
        for phase in ("forward", "backward", "total"):
            candidate_ms = float(row[f"{phase}_ms"]["median_ms"])
            control_ms = float(control[f"{phase}_ms"]["median_ms"])
            row["control"][f"{phase}_latency_ratio"] = candidate_ms / control_ms
            row["control"][f"{phase}_speedup"] = control_ms / candidate_ms
    MODULE.validate_report(scaled)
    return scaled


def test_default_matrix_budget_and_gates(report: dict[str, object]) -> None:
    assert report["schema_version"] == MODULE.SCHEMA_VERSION
    assert report["config"]["grid"] == 12
    assert report["config"]["cells"] == 12**3
    assert report["config"]["repeats"] == 5
    assert report["config"]["warmup"] == 1
    assert report["config"]["threads"] == 1
    assert tuple(row["workload_id"] for row in report["workloads"]) == MODULE.WORKLOAD_IDS
    assert report["summary"]["workload_count"] == 6
    assert report["summary"]["gemm_workload_count"] == 4
    assert report["summary"]["duration_s"] <= 10.0
    assert report["summary"]["duration_within_budget"] is True
    assert report["summary"]["all_correctness_passed"] is True
    assert report["summary"]["all_gates_passed"] is True
    assert report["summary"]["peak_rss_mb"] is None or report["summary"]["peak_rss_mb"] > 0


def test_raw_samples_and_derived_metrics_are_consistent(report: dict[str, object]) -> None:
    repeats = int(report["config"]["repeats"])
    cells = int(report["config"]["cells"])
    for row in report["workloads"]:
        assert row["cells"] == cells
        for phase in ("forward", "backward", "total"):
            samples = row["samples_ms"][phase]
            timing = row[f"{phase}_ms"]
            assert len(samples) == repeats
            assert all(math.isfinite(float(value)) and float(value) > 0 for value in samples)
            assert timing["min_ms"] == min(samples)
            assert timing["max_ms"] == max(samples)
            assert timing["median_ms"] == pytest.approx(sorted(samples)[len(samples) // 2])
            expected_mlups = cells / (timing["median_ms"] / 1000.0) / 1e6
            assert row[f"{phase}_mlups"] == pytest.approx(expected_mlups, rel=1e-12)
        for forward, backward, total in zip(
            row["samples_ms"]["forward"],
            row["samples_ms"]["backward"],
            row["samples_ms"]["total"],
            strict=True,
        ):
            assert total == pytest.approx(forward + backward, rel=1e-12, abs=1e-12)
        assert row["backward_forward_ratio"] == pytest.approx(
            row["backward_ms"]["median_ms"] / row["forward_ms"]["median_ms"], rel=1e-12
        )


def test_correctness_gates_and_negative_control(report: dict[str, object]) -> None:
    rows = report["correctness"]
    assert tuple(row["workload_id"] for row in rows) == MODULE.GEMM_WORKLOAD_IDS
    for row in rows:
        assert row["forward_relative_max_error"] <= MODULE.FORWARD_TOLERANCE
        assert row["forward_pass"] is True
        assert row["directional_relative_error"] <= MODULE.FD_TOLERANCE
        assert row["fd_pass"] is True
        assert abs(row["directional_ad"]) > 1e-12
        assert abs(row["directional_fd"]) > 1e-12
        assert row["negative_control_relative_difference"] > MODULE.FORWARD_TOLERANCE
        assert row["negative_control_pass"] is True
    assert report["summary"]["max_forward_relative_error"] == max(
        row["forward_relative_max_error"] for row in rows
    )
    assert report["summary"]["max_directional_fd_relative_error"] == max(
        row["directional_relative_error"] for row in rows
    )


def test_same_job_eager_controls(report: dict[str, object]) -> None:
    by_id = {str(row["workload_id"]): row for row in report["workloads"]}
    for workload_id, control_id in MODULE.CONTROL_FOR.items():
        row = by_id[workload_id]
        control = by_id[control_id]
        assert row["control"]["control_workload_id"] == control_id
        for phase in ("forward", "backward", "total"):
            ratio = row[f"{phase}_ms"]["median_ms"] / control[f"{phase}_ms"]["median_ms"]
            speedup = control[f"{phase}_ms"]["median_ms"] / row[f"{phase}_ms"]["median_ms"]
            assert row["control"][f"{phase}_latency_ratio"] == pytest.approx(ratio, rel=1e-12)
            assert row["control"][f"{phase}_speedup"] == pytest.approx(speedup, rel=1e-12)
    for eager_id in ("eager_periodic", "eager_soft"):
        assert by_id[eager_id]["control"] is None


def test_json_schema_accepts_real_report(report: dict[str, object]) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(report, schema)


def test_markdown_table_is_generated_from_report(report: dict[str, object]) -> None:
    text = MODULE.render_markdown(report)
    assert "| workload | forward ms | backward ms | total ms |" in text
    for row in report["workloads"]:
        assert str(row["workload_id"]) in text
    assert f"{float(report['summary']['duration_s']):.6f}" in text


def test_cli_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(out),
            "--markdown-out",
            str(markdown),
            "--grid",
            "6",
            "--repeats",
            "3",
            "--warmup",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    result = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_report(result)
    assert result["summary"]["all_gates_passed"] is True
    assert markdown.read_text(encoding="utf-8").startswith("# tensorlbm.adapp.t13")


def test_identical_baseline_passes(report: dict[str, object]) -> None:
    gate = MODULE.compare_to_baseline(report, copy.deepcopy(report), max_ratio=1.35)
    assert gate["compatible"] is True
    assert gate["passed"] is True
    assert len(gate["rows"]) == 18
    assert all(row["ratio"] == pytest.approx(1.0) for row in gate["rows"])


def test_baseline_detects_timing_regression(report: dict[str, object]) -> None:
    faster_baseline = _scale_timings(report, 0.5)
    gate = MODULE.compare_to_baseline(report, faster_baseline, max_ratio=1.35)
    assert gate["compatible"] is True
    assert gate["passed"] is False
    assert len(gate["rows"]) == 18
    assert all(row["ratio"] == pytest.approx(2.0) for row in gate["rows"])
    failed_report = copy.deepcopy(report)
    failed_report["regression"] = gate
    failed_report["summary"]["all_gates_passed"] = False
    MODULE.validate_report(failed_report)


def test_baseline_rejects_environment_mismatch(report: dict[str, object]) -> None:
    baseline = copy.deepcopy(report)
    baseline["environment"]["torch"] = "different-runtime"
    gate = MODULE.compare_to_baseline(report, baseline, max_ratio=1.35)
    assert gate["compatible"] is False
    assert gate["passed"] is False
    assert gate["rows"] == []
    assert gate["reason"]


def test_cli_returns_nonzero_on_baseline_regression(tmp_path: Path) -> None:
    baseline = MODULE.run_benchmark(grid=6, repeats=3, warmup=1, git_sha="b" * 40)
    baseline = _scale_timings(baseline, 0.5)
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline, allow_nan=False), encoding="utf-8")
    out = tmp_path / "candidate.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(out),
            "--grid",
            "6",
            "--repeats",
            "3",
            "--warmup",
            "1",
            "--baseline",
            str(baseline_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 1, proc.stderr[-800:]
    result = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_report(result)
    assert result["regression"]["passed"] is False
    assert result["summary"]["all_gates_passed"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid": 1},
        {"grid": True},
        {"repeats": 2},
        {"warmup": -1},
        {"threads": 0},
        {"max_duration_s": 0.0},
        {"max_duration_s": float("nan")},
        {"max_regression_ratio": 1.0},
    ],
)
def test_invalid_run_configuration_fails_before_compute(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        MODULE.run_benchmark(**kwargs)


def _mutate_schema(report: dict[str, object]) -> None:
    report["schema_version"] = "wrong"


def _mutate_kind(report: dict[str, object]) -> None:
    report["kind"] = "wrong"


def _mutate_git_sha(report: dict[str, object]) -> None:
    report["git_sha"] = "xyz"


def _mutate_created_utc(report: dict[str, object]) -> None:
    report["created_utc"] = ""


def _mutate_cells(report: dict[str, object]) -> None:
    report["config"]["cells"] += 1


def _mutate_repeats(report: dict[str, object]) -> None:
    report["config"]["repeats"] = 2


def _mutate_warmup(report: dict[str, object]) -> None:
    report["config"]["warmup"] = -1


def _mutate_threads(report: dict[str, object]) -> None:
    report["config"]["threads"] = 0


def _mutate_max_duration(report: dict[str, object]) -> None:
    report["config"]["max_duration_s"] = 0.0


def _mutate_max_regression_ratio(report: dict[str, object]) -> None:
    report["config"]["max_regression_ratio"] = 1.0


def _mutate_machine_class(report: dict[str, object]) -> None:
    report["environment"]["machine_class"] = "site-name"


def _mutate_device(report: dict[str, object]) -> None:
    report["environment"]["device"] = "cuda"


def _mutate_dtype(report: dict[str, object]) -> None:
    report["environment"]["dtype"] = "float32"


def _mutate_summary_count(report: dict[str, object]) -> None:
    report["summary"]["workload_count"] = 5


def _mutate_duration_nan(report: dict[str, object]) -> None:
    report["summary"]["duration_s"] = float("nan")


def _mutate_duration_flag(report: dict[str, object]) -> None:
    report["summary"]["duration_within_budget"] = False


def _mutate_correctness_flag(report: dict[str, object]) -> None:
    report["summary"]["all_correctness_passed"] = False


def _mutate_summary_forward_error(report: dict[str, object]) -> None:
    report["summary"]["max_forward_relative_error"] += 1.0


def _mutate_workloads_pop(report: dict[str, object]) -> None:
    report["workloads"].pop()


def _mutate_duplicate_workload(report: dict[str, object]) -> None:
    report["workloads"][1]["workload_id"] = report["workloads"][0]["workload_id"]


def _mutate_form(report: dict[str, object]) -> None:
    report["workloads"][2]["form"] = "magic"


def _mutate_negative_median(report: dict[str, object]) -> None:
    report["workloads"][0]["forward_ms"]["median_ms"] = -1.0


def _mutate_sample_count(report: dict[str, object]) -> None:
    report["workloads"][0]["samples_ms"]["forward"].pop()


def _mutate_nan_sample(report: dict[str, object]) -> None:
    report["workloads"][0]["samples_ms"]["backward"][0] = float("nan")


def _mutate_min_median_order(report: dict[str, object]) -> None:
    row = report["workloads"][0]
    row["forward_ms"]["min_ms"] = row["forward_ms"]["median_ms"] + 1.0


def _mutate_total_sample(report: dict[str, object]) -> None:
    report["workloads"][0]["samples_ms"]["total"][0] += 1.0


def _mutate_mlups(report: dict[str, object]) -> None:
    report["workloads"][0]["forward_mlups"] *= 2.0


def _mutate_backward_ratio(report: dict[str, object]) -> None:
    report["workloads"][0]["backward_forward_ratio"] *= 2.0


def _mutate_control_ratio(report: dict[str, object]) -> None:
    report["workloads"][2]["control"]["total_latency_ratio"] *= 2.0


def _mutate_correctness_pop(report: dict[str, object]) -> None:
    report["correctness"].pop()


def _mutate_forward_pass(report: dict[str, object]) -> None:
    report["correctness"][0]["forward_pass"] = False


def _mutate_fd_error(report: dict[str, object]) -> None:
    report["correctness"][0]["directional_relative_error"] = -1.0


def _mutate_negative_control(report: dict[str, object]) -> None:
    report["correctness"][0]["negative_control_pass"] = False


@pytest.mark.parametrize(
    "mutate",
    [
        _mutate_schema,
        _mutate_kind,
        _mutate_git_sha,
        _mutate_created_utc,
        _mutate_cells,
        _mutate_repeats,
        _mutate_warmup,
        _mutate_threads,
        _mutate_max_duration,
        _mutate_max_regression_ratio,
        _mutate_machine_class,
        _mutate_device,
        _mutate_dtype,
        _mutate_summary_count,
        _mutate_duration_nan,
        _mutate_duration_flag,
        _mutate_correctness_flag,
        _mutate_summary_forward_error,
        _mutate_workloads_pop,
        _mutate_duplicate_workload,
        _mutate_form,
        _mutate_negative_median,
        _mutate_sample_count,
        _mutate_nan_sample,
        _mutate_min_median_order,
        _mutate_total_sample,
        _mutate_mlups,
        _mutate_backward_ratio,
        _mutate_control_ratio,
        _mutate_correctness_pop,
        _mutate_forward_pass,
        _mutate_fd_error,
        _mutate_negative_control,
    ],
    ids=lambda fn: fn.__name__.removeprefix("_mutate_"),
)
def test_validator_rejects_predeclared_mutations(report: dict[str, object], mutate) -> None:
    mutated = copy.deepcopy(report)
    mutate(mutated)
    with pytest.raises(ValueError):
        MODULE.validate_report(mutated)
