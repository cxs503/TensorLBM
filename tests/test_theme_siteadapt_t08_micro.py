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
SCRIPT = ROOT / "benchmarks" / "t08_cpu_gemm_micro_history" / "theme_siteadapt_t08_micro.py"
SCHEMA = (
    ROOT / "benchmarks" / "t08_cpu_gemm_micro_history" / "theme_siteadapt_t08_micro.schema.json"
)

SPEC = importlib.util.spec_from_file_location("theme_siteadapt_t08_micro", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return MODULE.run_benchmark(
        threads=1,
        repeats=7,
        warmup=2,
        seed=MODULE.DEFAULT_SEED,
        git_sha="a" * 40,
        max_duration_s=10.0,
    )


def test_default_micro_is_fast_and_has_full_route_matrix(report):
    assert report["summary"]["row_count"] == 18
    assert report["summary"]["available_count"] >= 12
    assert report["summary"]["duration_s"] <= 10.0
    assert report["summary"]["duration_within_budget"] is True
    assert report["summary"]["all_numerical_gates_passed"] is True
    MODULE.validate_report(report)


def test_fp64_available_routes_meet_fp64_gate(report):
    rows = [row for row in report["rows"] if row["precision"] == "fp64" and row["available"]]
    assert len(rows) >= 6
    assert all(row["relative_max_error"] <= 1e-12 for row in rows)
    assert all(row["within_tolerance"] is True for row in rows)


def test_bf16_available_routes_meet_mixed_precision_gate(report):
    rows = [
        row for row in report["rows"] if row["precision"] == "bf16_fp32_accum" and row["available"]
    ]
    assert len(rows) >= 6
    assert all(row["relative_max_error"] <= 1e-2 for row in rows)
    assert all(row["within_tolerance"] is True for row in rows)


def test_control_table_is_same_job_and_mathematically_consistent(report):
    controls = report["control_table"]
    assert len(controls) == len(report["rows"])
    for control, row in zip(controls, report["rows"], strict=True):
        assert control["route"] == row["route"]
        assert control["shape"] == row["shape"]
        assert control["available"] == row["available"]
        if not row["available"]:
            assert control["latency_ratio_vs_control"] is None
            assert control["speedup_vs_control"] is None
            continue
        group = [
            candidate
            for candidate in report["rows"]
            if candidate["precision"] == row["precision"] and candidate["shape"] == row["shape"]
        ]
        control_route = "torch_mm" if row["precision"] == "fp64" else "torch_fp32_accum"
        baseline = next(candidate for candidate in group if candidate["route"] == control_route)
        expected_ratio = row["median_ns"] / baseline["median_ns"]
        assert control["latency_ratio_vs_control"] == pytest.approx(expected_ratio)
        assert control["speedup_vs_control"] == pytest.approx(1.0 / expected_ratio)


def test_route_order_is_rotated_between_shapes(report):
    first_orders = []
    seen = set()
    for row in report["rows"]:
        key = (row["precision"], tuple(row["shape"]))
        if key not in seen:
            seen.add(key)
            first_orders.append(tuple(row["route_order"]))
    assert len(set(first_orders)) >= 2


def test_unavailable_routes_are_explicit_not_silent(report):
    for row in report["rows"]:
        if row["available"]:
            assert "median_ns" in row
            assert "reason" not in row
        else:
            assert "median_ns" not in row
            assert isinstance(row["reason"], str) and row["reason"]


def test_validator_rejects_summary_count_drift(report):
    broken = copy.deepcopy(report)
    broken["summary"]["available_count"] += 1
    with pytest.raises(ValueError, match="available_count"):
        MODULE.validate_report(broken)


def test_validator_rejects_nonfinite_timing(report):
    broken = copy.deepcopy(report)
    available = next(row for row in broken["rows"] if row["available"])
    available["median_ns"] = float("nan")
    with pytest.raises(ValueError, match="median_ns"):
        MODULE.validate_report(broken)


def test_validator_rejects_missing_control_row(report):
    broken = copy.deepcopy(report)
    broken["control_table"].pop()
    with pytest.raises(ValueError, match="one entry per row"):
        MODULE.validate_report(broken)


def test_cli_writes_schema_valid_json(report, tmp_path):
    out = tmp_path / "micro.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out",
            str(out),
            "--repeats",
            "3",
            "--warmup",
            "1",
            "--git-sha",
            "b" * 40,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    loaded = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_report(loaded)
    assert loaded["git_sha"] == "b" * 40
    assert loaded["summary"]["all_numerical_gates_passed"] is True


def test_report_matches_committed_json_schema(report):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(report, schema)


def test_environment_detects_machine_class(report):
    """Verify environment.machine_class is a recognized string."""
    machine_class = report["environment"]["machine_class"]
    assert isinstance(machine_class, str) and len(machine_class) > 0
    # Should be one of the known classes
    assert machine_class in ("arm64", "x86-64", "other")


def test_schema_version_is_consistent(report):
    """Verify schema_version matches the expected format."""
    version = report["schema_version"]
    assert version == "tensorlbm.siteadapt.t08.micro.v1"


def test_control_table_matches_rows_count(report):
    """Verify control_table has exactly one entry per row."""
    assert len(report["control_table"]) == len(report["rows"])


def test_timing_samples_are_positive_integers(report):
    """Verify all timing samples are positive integers."""
    for row in report["rows"]:
        if row["available"]:
            samples = row["samples_ns"]
            assert isinstance(samples, list) and len(samples) > 0
            assert all(isinstance(s, int) and s > 0 for s in samples)


def test_gflops_are_positive(report):
    """Verify all GFLOP values are positive for available rows."""
    for row in report["rows"]:
        if row["available"]:
            assert isinstance(row["gflops"], (int, float))
            assert row["gflops"] > 0
