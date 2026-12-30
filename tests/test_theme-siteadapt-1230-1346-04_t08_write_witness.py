"""Regression tests for the T08 GEMM per-call output write witness."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools/theme-siteadapt-1230-1346-04_t08_write_witness_probe.py"
BENCHMARK_PATH = ROOT / "benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load(PROBE_PATH, "_t08_write_witness_probe_tests")
BENCH = _load(BENCHMARK_PATH, "_t08_write_witness_benchmark_tests")


@pytest.fixture(scope="module")
def probe_report() -> dict[str, object]:
    return PROBE.run_probes(BENCH)


@pytest.mark.parametrize("precision,route", PROBE.ROUTES)
@pytest.mark.parametrize("position", PROBE.FAIL_POSITIONS)
def test_no_write_route_is_rejected(precision: str, route: str, position: int) -> None:
    case = PROBE.run_case(BENCH, precision, route, fail_at_call=position)
    assert case["accepted"] is False
    assert case["rejected"] is True
    assert case["route_calls"] == position
    assert "did not reproduce the verified output" in case["error"]


@pytest.mark.parametrize("precision,route", PROBE.ROUTES)
def test_legal_writer_control_is_accepted(precision: str, route: str) -> None:
    case = PROBE.run_case(BENCH, precision, route, fail_at_call=None)
    assert case["accepted"] is True
    assert case["rejected"] is False
    assert case["within_tolerance"] is True
    assert case["route_calls"] == 5


def test_probe_report_has_the_predeclared_counts(probe_report: dict[str, object]) -> None:
    report = probe_report
    PROBE.validate_report(report)
    assert report["summary"] == {
        "no_write_count": 18,
        "no_write_rejected": 18,
        "no_write_false_accepts": 0,
        "legal_control_count": 6,
        "legal_control_passed": 6,
        "status": "PASS",
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "summary_drift",
        "no_write_accept",
        "legal_failure",
        "benchmark_hash",
        "probe_hash",
    ],
)
def test_probe_validator_rejects_semantic_mutations(
    mutation: str, probe_report: dict[str, object]
) -> None:
    report = copy.deepcopy(probe_report)
    if mutation == "summary_drift":
        report["summary"]["no_write_rejected"] = 17
    elif mutation == "no_write_accept":
        report["no_write_cases"][0]["accepted"] = True
        report["no_write_cases"][0]["rejected"] = False
    elif mutation == "legal_failure":
        report["legal_controls"][0]["within_tolerance"] = False
    elif mutation == "benchmark_hash":
        report["benchmark"]["sha256"] = "0" * 64
    elif mutation == "probe_hash":
        report["probe"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        PROBE.validate_report(report)


def test_run_benchmark_aborts_before_returning_on_no_write() -> None:
    with PROBE._route_writer(BENCH, "fp64", "torch_mm", fail_at_call=2):
        with pytest.raises(AssertionError, match="during warmup"):
            BENCH.run_benchmark(threads=1, repeats=3, warmup=1, max_duration_s=30.0)


def test_real_canonical_run_keeps_numerical_gates_and_tolerances() -> None:
    after = BENCH.run_benchmark(threads=1, repeats=3, warmup=1, max_duration_s=30.0)
    assert BENCH.FP64_TOLERANCE == 1e-12
    assert BENCH.BF16_TOLERANCE == 1e-2
    assert after["summary"]["row_count"] == 18
    assert after["summary"]["all_numerical_gates_passed"] is True
    assert after["summary"]["duration_within_budget"] is True
    assert after["summary"]["max_relative_error_fp64"] <= BENCH.FP64_TOLERANCE
    assert after["summary"]["max_relative_error_bf16"] <= BENCH.BF16_TOLERANCE
    for row in after["rows"]:
        if row["available"]:
            assert row["relative_max_error"] <= row["tolerance"]
            assert row["within_tolerance"] is True
