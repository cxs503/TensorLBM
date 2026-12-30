from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme_siteadapt_1230_1427_22_sme_output_witness.py"
PREFIX_EVIDENCE = (
    ROOT
    / "docs"
    / "theme-siteadapt-1230-1427-22"
    / "prefix_no_write.json"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("_sme_output_witness_tests", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load_tool()


@pytest.fixture(scope="module")
def report():
    return PROBE.run_probes()


def test_prefix_evidence_records_18_false_accepts():
    evidence = json.loads(PREFIX_EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["summary"] == {
        "cases": 18,
        "false_accepts": 18,
        "raised": 0,
    }
    assert all(row["raised"] is False for row in evidence["rows"])
    assert all(row["timing"] is not None for row in evidence["rows"])


@pytest.mark.parametrize("benchmark,route", [(case[0], case[1]) for case in PROBE.CASE_SPECS])
@pytest.mark.parametrize("position", PROBE.FAILURE_POSITIONS)
def test_no_write_fault_is_rejected(benchmark, route, position):
    row = PROBE.run_failure_probe(benchmark, route, position)
    assert row["rejected"] is True
    assert row["raised"] is True
    assert row["timing"] is None
    assert "non-finite output" in row["error"]
    expected_phase = "timing" if position == "timed" else "warmup"
    assert expected_phase in row["error"]


@pytest.mark.parametrize("spec", PROBE.CASE_SPECS, ids=lambda spec: f"{spec[0]}-{spec[1]}")
def test_legal_write_controls_pass(spec):
    row = PROBE.run_legal_probe(spec)
    assert row["passed"] is True
    assert row["calls"] == 4
    assert row["sample_count"] == 3


def test_canonical_smoke_preserves_numerical_gates(report):
    smoke = report["canonical_smoke"]
    assert smoke["fp64"]["passed"] is True
    assert smoke["fp64"]["max_relative_error"] <= 1e-12
    assert smoke["bf16"]["passed"] is True
    assert smoke["bf16"]["max_relative_error"] <= 1e-4


def test_report_summary_is_complete(report):
    PROBE.validate_report(report)
    assert report["summary"] == {
        "failure_cases": 18,
        "failure_rejected": 18,
        "failure_false_accepts": 0,
        "legal_controls": 6,
        "legal_passed": 6,
        "canonical_benchmarks": 2,
        "canonical_passed": 2,
        "status": "PASS",
    }


@pytest.mark.parametrize(
    "mutation",
    ["false_accept", "legal_failure", "summary_drift", "canonical_failure", "bad_commit"],
)
def test_report_validator_rejects_semantic_mutations(report, mutation):
    broken = copy.deepcopy(report)
    if mutation == "false_accept":
        broken["failures"][0]["rejected"] = False
    elif mutation == "legal_failure":
        broken["legal_controls"][0]["passed"] = False
    elif mutation == "summary_drift":
        broken["summary"]["failure_rejected"] = 17
    elif mutation == "canonical_failure":
        broken["canonical_smoke"]["fp64"]["passed"] = False
    elif mutation == "bad_commit":
        broken["source_commit"] = "not-a-commit"
    with pytest.raises(ValueError):
        PROBE.validate_report(broken)


def test_fp64_run_micro_rejects_no_write_after_initial_probe(monkeypatch):
    module = PROBE.load_benchmark("fp64")
    original = module._portable_mm_out
    calls = 0

    def write_once(a, x, out):
        nonlocal calls
        calls += 1
        if calls == 1:
            original(a, x, out)
        return True

    monkeypatch.setattr(module, "_portable_mm_out", write_once)
    with pytest.raises(AssertionError, match="non-finite output during warmup"):
        module.run_micro(threads=1, repeats=1, warmup=1, smoke=True)
    assert calls == 2


def test_bf16_run_micro_rejects_no_write_after_initial_probe(monkeypatch, tmp_path):
    module = PROBE.load_benchmark("bf16")
    calls = 0

    def write_once(a, x, out, *, threads=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            torch.mm(a.float(), x.float(), out=out)
        return True

    output = tmp_path / "must_not_exist.json"
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "1")
    monkeypatch.setattr(module.sme, "try_sme_bf16_mm_out", write_once)
    with pytest.raises(AssertionError, match="non-finite output during warmup"):
        module.run_micro(
            batches=[1],
            threads=1,
            repeats=1,
            warmup=1,
            numa_bind="",
            out_path=output,
        )
    assert calls == 3
    assert not output.exists()


def test_measure_rejects_partial_witness_configuration():
    module = PROBE.load_benchmark("fp64")
    out = torch.empty(2, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="must be supplied together"):
        module._measure(lambda: True, 1, 0, out=out)
