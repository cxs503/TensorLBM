"""Regression tests for the T08 GEMM per-call input-state witness."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools/theme-siteadapt-1230-1509-40_t08_input_witness_probe.py"
BENCHMARK_PATH = ROOT / "benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py"
EVIDENCE = ROOT / "docs/theme-siteadapt-1230-1509-40"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load(PROBE_PATH, "_t08_input_witness_probe_tests")
BENCH = _load(BENCHMARK_PATH, "_t08_input_witness_benchmark_tests")


@pytest.fixture(scope="module")
def probe_report() -> dict[str, object]:
    return PROBE.run_probes(BENCH)


@pytest.mark.parametrize("precision,route", PROBE.ROUTES)
def test_cached_output_route_is_rejected_on_first_changed_input(
    probe_report: dict[str, object], precision: str, route: str
) -> None:
    case = next(
        item
        for item in probe_report["cached_cases"]
        if item["precision"] == precision and item["route"] == route
    )
    assert case["accepted"] is False
    assert case["rejected"] is True
    assert case["route_calls"] == 2
    assert case["unique_input_count"] == 2
    assert "did not reproduce the verified output" in case["error"]


@pytest.mark.parametrize("precision,route", PROBE.ROUTES)
def test_legal_control_observes_distinct_inputs_and_is_accepted(
    probe_report: dict[str, object], precision: str, route: str
) -> None:
    case = next(
        item
        for item in probe_report["legal_controls"]
        if item["precision"] == precision and item["route"] == route
    )
    assert case["accepted"] is True
    assert case["rejected"] is False
    assert case["route_calls"] == PROBE.CALLS_PER_CASE
    assert case["unique_input_count"] == PROBE.CALLS_PER_CASE
    assert case["within_tolerance"] is True


def test_probe_summary_matches_predeclared_counts(probe_report: dict[str, object]) -> None:
    PROBE.validate_report(probe_report)
    assert probe_report["summary"] == {
        "cached_count": 6,
        "cached_rejected": 6,
        "cached_false_accepts": 0,
        "legal_control_count": 6,
        "legal_control_passed": 6,
        "legal_control_unique_input_min": 5,
        "cached_unique_input_max": 2,
        "status": "PASS",
    }


def test_real_canonical_run_keeps_numerical_gates_and_tolerances() -> None:
    report = BENCH.run_benchmark(threads=1, repeats=3, warmup=1, max_duration_s=30.0)
    assert BENCH.FP64_TOLERANCE == 1e-12
    assert BENCH.BF16_TOLERANCE == 1e-2
    assert report["summary"]["row_count"] == 18
    assert report["summary"]["all_numerical_gates_passed"] is True
    assert report["summary"]["duration_within_budget"] is True
    assert report["summary"]["max_relative_error_fp64"] <= BENCH.FP64_TOLERANCE
    assert report["summary"]["max_relative_error_bf16"] <= BENCH.BF16_TOLERANCE
    BENCH.validate_report(report)


def test_fp64_input_witness_uses_distinct_states_and_restores() -> None:
    torch.manual_seed(17)
    a = torch.randn(8, 19, dtype=torch.float64)
    x = torch.randn(19, 16, dtype=torch.float64)
    original = a.clone()
    ref = torch.mm(a, x)
    references, activate, restore = BENCH._prepare_input_witness(
        (a,), x, ref, BENCH.FP64_TOLERANCE, lambda: torch.mm(a, x), 4
    )
    assert len({tensor.numpy().tobytes() for tensor in references}) == 4
    for index in range(4):
        activate(index)
    assert not torch.equal(a, original)
    restore()
    assert torch.equal(a, original)


def test_bf16_input_witness_updates_both_representations_and_restores() -> None:
    torch.manual_seed(18)
    a = torch.randn(8, 38, dtype=torch.float32).to(torch.bfloat16)
    a32 = a.float()
    x = torch.randn(38, 16, dtype=torch.float32).to(torch.bfloat16)
    x32 = x.float()
    original_a = a.clone()
    original_a32 = a32.clone()
    ref = torch.mm(a32, x32)
    references, activate, restore = BENCH._prepare_input_witness(
        (a, a32), x32, ref, BENCH.BF16_TOLERANCE, lambda: torch.mm(a32, x32), 4
    )
    assert len({tensor.numpy().tobytes() for tensor in references}) == 4
    for index in range(4):
        activate(index)
    assert torch.equal(a.float(), a32)
    assert not torch.equal(a, original_a)
    restore()
    assert torch.equal(a, original_a)
    assert torch.equal(a32, original_a32)


@pytest.mark.parametrize("precision,route", PROBE.ROUTES)
def test_cached_output_route_is_rejected_when_warmup_is_zero(
    precision: str, route: str
) -> None:
    with PROBE._route_writer(BENCH, precision, route, cached=True) as state:
        with pytest.raises(AssertionError, match="during timing"):
            if precision == "fp64":
                BENCH._run_fp64_shape(
                    (8, 19, 16), threads=1, repeats=3, warmup=0, seed=20261230, shift=0
                )
            else:
                BENCH._run_bf16_shape(
                    (8, 38, 16), threads=1, repeats=3, warmup=0, seed=20261230, shift=1
                )
        assert state.calls == 2
        assert state.unique_input_count == 2


@pytest.mark.parametrize("precision,route", PROBE.ROUTES)
def test_legal_control_with_warmup_zero_observes_distinct_timed_inputs(
    precision: str, route: str
) -> None:
    with PROBE._route_writer(BENCH, precision, route, cached=False) as state:
        if precision == "fp64":
            rows = BENCH._run_fp64_shape(
                (8, 19, 16), threads=1, repeats=3, warmup=0, seed=20261230, shift=0
            )
        else:
            rows = BENCH._run_bf16_shape(
                (8, 38, 16), threads=1, repeats=3, warmup=0, seed=20261230, shift=1
            )
        row = next(item for item in rows if item["route"] == route)
        assert row["available"] is True
        assert row["within_tolerance"] is True
        assert state.calls == 4
        assert state.unique_input_count == 4


def test_input_witness_fails_closed_on_indistinguishable_workload() -> None:
    a = torch.ones(2, 3, dtype=torch.float64)
    x = torch.zeros(3, 4, dtype=torch.float64)
    ref = torch.mm(a, x)
    with pytest.raises(AssertionError, match="not distinguishable"):
        BENCH._prepare_input_witness(
            (a,), x, ref, BENCH.FP64_TOLERANCE, lambda: torch.mm(a, x), 1
        )
    assert torch.equal(a, torch.ones_like(a))


def test_measure_restores_input_when_route_returns_false() -> None:
    a = torch.ones(2, 3, dtype=torch.float64)
    x = torch.ones(3, 4, dtype=torch.float64)
    original = a.clone()
    ref = torch.mm(a, x)
    out = torch.empty_like(ref)
    references, activate, restore = BENCH._prepare_input_witness(
        (a,), x, ref, BENCH.FP64_TOLERANCE, lambda: torch.mm(a, x), 4
    )
    with pytest.raises(AssertionError, match="became unavailable"):
        BENCH._measure_ns(
            lambda: False,
            3,
            1,
            output=out,
            reference=ref,
            tolerance=BENCH.FP64_TOLERANCE,
            input_references=references,
            activate_input=activate,
            restore_input=restore,
        )
    assert torch.equal(a, original)


@pytest.mark.parametrize(
    "mutation",
    [
        "summary_drift",
        "cached_accept",
        "legal_failure",
        "legal_input_reuse",
        "benchmark_hash",
        "probe_hash",
    ],
)
def test_probe_validator_rejects_semantic_mutations(
    mutation: str, probe_report: dict[str, object]
) -> None:
    report = copy.deepcopy(probe_report)
    if mutation == "summary_drift":
        report["summary"]["cached_rejected"] = 5
    elif mutation == "cached_accept":
        report["cached_cases"][0]["accepted"] = True
        report["cached_cases"][0]["rejected"] = False
    elif mutation == "legal_failure":
        report["legal_controls"][0]["within_tolerance"] = False
    elif mutation == "legal_input_reuse":
        report["legal_controls"][0]["unique_input_count"] = 1
    elif mutation == "benchmark_hash":
        report["benchmark"]["sha256"] = "0" * 64
    elif mutation == "probe_hash":
        report["probe"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        PROBE.validate_report(report)


def test_cli_check_accepts_committed_after_evidence(tmp_path: Path) -> None:
    out = tmp_path / "checked.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROBE_PATH),
            "--check",
            str(EVIDENCE / "after.json"),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


def test_before_evidence_records_six_false_accepts_and_one_input_per_case() -> None:
    report = json.loads((EVIDENCE / "before_final.json").read_text(encoding="utf-8"))
    assert report["summary"] == {
        "cached_count": 6,
        "cached_rejected": 0,
        "cached_false_accepts": 6,
        "legal_control_count": 6,
        "legal_control_passed": 6,
        "legal_control_unique_input_min": 1,
        "cached_unique_input_max": 1,
        "status": "FAIL",
    }
    assert all(case["accepted"] is True for case in report["cached_cases"])
    assert all(case["unique_input_count"] == 1 for case in report["cached_cases"])


def test_after_evidence_binds_current_sources() -> None:
    report = json.loads((EVIDENCE / "after.json").read_text(encoding="utf-8"))
    assert report["benchmark"]["sha256"] == PROBE._sha256(BENCHMARK_PATH)
    assert report["probe"]["sha256"] == PROBE._sha256(PROBE_PATH)
    PROBE.validate_report(report)
