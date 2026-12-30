from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-1940-11_sme_app_output_witness.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1230_1940_11_witness_tests", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)
BENCH = PROBE.BENCH


@pytest.fixture(scope="module")
def prefix_report() -> dict:
    return json.loads((ROOT / "docs" / "theme-siteadapt-1230-1940-11_prefix.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fixed_report() -> dict:
    return json.loads((ROOT / "docs" / "theme-siteadapt-1230-1940-11_fixed.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def current_report() -> dict:
    return PROBE.run_probes()


def _config(**overrides):
    values = dict(L=4.0, P=1, threads=1, steps=40, warmup=1, enabled=False, tag="off")
    values.update(overrides)
    return values


def test_prefix_evidence_reproduces_twelve_false_accepts(prefix_report: dict) -> None:
    assert prefix_report["summary"] == {
        "fault_cases": 12,
        "fault_successes": 12,
        "fault_errors": 0,
        "finite_successes": 6,
        "nonfinite_successes": 6,
        "legal_passed": True,
        "status": "LEGACY_FALSE_ACCEPTS",
    }
    assert all(case["success"] is True and case["error"] is None for case in prefix_report["cases"])
    assert prefix_report["legal"]["finite"] is True
    assert prefix_report["legal"]["fallback_calls"] == 82


def test_fixed_archive_rejects_all_twelve_faults(fixed_report: dict) -> None:
    PROBE.validate_report(fixed_report)
    assert fixed_report["summary"] == {
        "fault_cases": 12,
        "fault_successes": 0,
        "fault_errors": 12,
        "finite_successes": 0,
        "nonfinite_successes": 0,
        "legal_passed": True,
        "status": "PASS",
    }


def test_current_probe_matches_fixed_archive(current_report: dict, fixed_report: dict) -> None:
    PROBE.validate_report(current_report)
    assert current_report["summary"] == fixed_report["summary"]
    assert current_report["source_sha256"] == fixed_report["source_sha256"]


@pytest.mark.parametrize("case_index", range(12))
def test_each_current_fault_is_rejected(current_report: dict, case_index: int) -> None:
    case = current_report["cases"][case_index]
    assert case["success"] is False
    assert "non-finite application output" in case["error"]
    assert case["reported"] == 1
    assert case["worker_count"] == 1


def test_current_legal_control_keeps_numerical_and_call_contract(current_report: dict) -> None:
    legal = current_report["legal"]
    assert legal["success"] is True
    assert legal["finite"] is True
    assert legal["native_calls"] == 0
    assert legal["fallback_calls"] == 82
    assert legal["worker_count"] == 1
    assert legal["sample_count"] == 40
    assert legal["grid"] == [8, 8, 24]


def test_prefix_is_bound_to_the_pre_fix_benchmark(prefix_report: dict, fixed_report: dict) -> None:
    key = "benchmarks/sme_f64_gemm_benchmark.py"
    assert prefix_report["source_sha256"][key] != fixed_report["source_sha256"][key]
    assert fixed_report["source_sha256"][key] == hashlib.sha256(
        (ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py").read_bytes()
    ).hexdigest()


@pytest.mark.parametrize(
    "mutation",
    ["summary", "accepted_fault", "missing_error", "duplicate_id", "legal_failure", "source_hash"],
)
def test_fixed_report_validator_rejects_semantic_mutations(fixed_report: dict, mutation: str) -> None:
    broken = copy.deepcopy(fixed_report)
    if mutation == "summary":
        broken["summary"]["fault_errors"] = 11
    elif mutation == "accepted_fault":
        broken["cases"][0]["success"] = True
    elif mutation == "missing_error":
        broken["cases"][0]["error"] = None
    elif mutation == "duplicate_id":
        broken["cases"][1]["id"] = broken["cases"][0]["id"]
    elif mutation == "legal_failure":
        broken["legal"]["finite"] = False
    else:
        broken["source_sha256"]["benchmarks/sme_f64_gemm_benchmark.py"] = "0" * 64
    with pytest.raises(ValueError):
        PROBE.validate_report(broken)


def test_poison_helper_marks_both_gemm_output_regions() -> None:
    cur = torch.zeros(29, 2, dtype=torch.float64)
    fpost = torch.zeros(19, 2, dtype=torch.float64)
    BENCH._poison_app_outputs(cur, fpost)
    assert torch.isfinite(cur[:19]).all()
    assert torch.isnan(cur[19:23]).all()
    assert torch.isnan(fpost).all()


def test_finite_helper_accepts_finite_outputs() -> None:
    cur = torch.zeros(29, 2, dtype=torch.float64)
    fpost = torch.zeros(19, 2, dtype=torch.float64)
    BENCH._require_finite_app_outputs(cur, fpost, phase="timed", step=3)


def test_finite_helper_rejects_nonfinite_population() -> None:
    cur = torch.zeros(29, 2, dtype=torch.float64)
    fpost = torch.zeros(19, 2, dtype=torch.float64)
    cur[0, 0] = float("nan")
    with pytest.raises(AssertionError, match="timed step 3"):
        BENCH._require_finite_app_outputs(cur, fpost, phase="timed", step=3)


def test_finite_helper_rejects_nonfinite_collision_output() -> None:
    cur = torch.zeros(29, 2, dtype=torch.float64)
    fpost = torch.zeros(19, 2, dtype=torch.float64)
    fpost[0, 0] = float("inf")
    with pytest.raises(AssertionError, match="warmup step 1"):
        BENCH._require_finite_app_outputs(cur, fpost, phase="warmup", step=1)


@pytest.mark.parametrize(
    "worker_name",
    ["nonfinite_report_worker", "missing_finite_report_worker"],
)
def test_parent_rejects_success_shaped_nonfinite_reports(worker_name: str) -> None:
    worker = getattr(PROBE.WORKERS, worker_name)
    record = BENCH.run_app_once(
        **_config(max_wall_s=10.0, _worker_target=worker)
    )
    assert "error" in record
    assert "non-finite or missing finite flag" in record["error"]
    assert record["reported"] == 1
    assert record["cleanup"]["surviving_pids"] == []
