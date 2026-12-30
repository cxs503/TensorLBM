"""Regression tests for the SME benchmark timing-availability contract."""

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
SCRIPT = ROOT / "benchmarks" / "theme-siteadapt-1230-0126-67_sme_timing_contract.py"
PREFIX_EVIDENCE = (
    ROOT / "docs" / "theme-siteadapt-1230-0126-67_sme_timing_contract_prefix.json"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("_sme_timing_contract_tests", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTRACT = _load_script()


@pytest.fixture(autouse=True)
def _restore_torch_threads():
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


def test_archived_prefix_reproduction_shows_four_false_accepts():
    evidence = json.loads(PREFIX_EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["is_performance_measurement"] is False
    assert len(evidence["source_commit"]) == 40
    rows = evidence["rows"]
    assert len(rows) == 4
    assert {row["benchmark"] for row in rows} == {"fp64", "bf16"}
    assert {row["phase"] for row in rows} == {"warmup", "timed"}
    assert all(row["raised"] is False for row in rows)
    assert all(row["finite_gflops"] is True for row in rows)
    assert all(row["available"] is True for row in rows)
    assert all(row["gflops"] > 0.0 for row in rows)


@pytest.mark.parametrize("benchmark", ["fp64", "bf16"])
@pytest.mark.parametrize("phase,position", CONTRACT.FAILURE_CASES)
def test_false_route_result_fails_closed(benchmark, phase, position):
    module = CONTRACT.load_benchmark(benchmark)
    row = CONTRACT.run_failure_probe(module, phase, position)
    assert row["rejected"] is True
    assert row["raised"] is True
    expected = "during warmup" if phase == "warmup" else "during timing"
    assert expected in row["error"]
    assert row["calls"] == row["fail_at_call"]


@pytest.mark.parametrize("benchmark", ["fp64", "bf16"])
@pytest.mark.parametrize("return_value", [None, True])
def test_legal_route_return_values_are_unchanged(benchmark, return_value):
    module = CONTRACT.load_benchmark(benchmark)
    row = CONTRACT.run_legal_probe(module, return_value)
    assert row["passed"] is True
    assert row["calls"] == 5
    assert row["sample_count"] == 3


def test_probe_report_is_complete_and_valid():
    report = CONTRACT.run_probes()
    CONTRACT.validate_report(report)
    assert report["summary"] == {
        "failure_cases": 8,
        "failure_rejected": 8,
        "failure_false_accepts": 0,
        "expected_messages": 8,
        "legal_controls": 4,
        "legal_passed": 4,
        "status": "PASS",
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "false_accept",
        "legal_failure",
        "duplicate_case",
        "summary_drift",
        "extra_field",
        "performance_label",
    ],
)
def test_report_validator_rejects_semantic_mutations(mutation):
    report = copy.deepcopy(CONTRACT.run_probes())
    if mutation == "false_accept":
        report["failures"][0]["rejected"] = False
    elif mutation == "legal_failure":
        report["legal_controls"][0]["passed"] = False
    elif mutation == "duplicate_case":
        report["failures"][1] = copy.deepcopy(report["failures"][0])
    elif mutation == "summary_drift":
        report["summary"]["failure_rejected"] = 7
    elif mutation == "extra_field":
        report["unexpected"] = True
    elif mutation == "performance_label":
        report["is_performance_measurement"] = True
    with pytest.raises(ValueError):
        CONTRACT.validate_report(report)


def test_fp64_run_micro_aborts_before_return_when_route_fails_in_warmup(monkeypatch):
    module = CONTRACT.load_benchmark("fp64")
    calls = 0

    def fake_sme(A, X, out, threads):
        nonlocal calls
        calls += 1
        if calls <= 2:
            torch.mm(A, X, out=out)
            return True
        return False

    monkeypatch.setenv("TENSORLBM_SMALL_K_THREADS", "1")
    monkeypatch.setattr(module, "_sme_mm_out", fake_sme)
    with pytest.raises(AssertionError, match="during warmup"):
        module.run_micro(threads=1, repeats=1, warmup=1, smoke=True)
    assert calls == 3


def test_bf16_run_micro_aborts_without_writing_when_route_fails_in_warmup(
    monkeypatch, tmp_path
):
    module = CONTRACT.load_benchmark("bf16")
    calls = 0

    def fake_sme(A, X, out, *, threads=None):
        nonlocal calls
        calls += 1
        if calls <= 2:
            torch.mm(A.float(), X.float(), out=out)
            return True
        return False

    output = tmp_path / "must_not_exist.json"
    monkeypatch.setenv("TENSORLBM_SME_BF16_GEMM", "1")
    monkeypatch.setattr(module.sme, "try_sme_bf16_mm_out", fake_sme)
    with pytest.raises(AssertionError, match="during warmup"):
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


def test_cli_writes_and_checks_json_markdown(tmp_path):
    output = tmp_path / "evidence.json"
    markdown = tmp_path / "evidence.md"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    command = [
        sys.executable,
        str(SCRIPT),
        "--output",
        str(output),
        "--markdown",
        str(markdown),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-1000:]
    report = json.loads(output.read_text(encoding="utf-8"))
    CONTRACT.validate_report(report)
    assert "8/8 failure cases rejected" in markdown.read_text(encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr[-1000:]
    assert json.loads(checked.stdout)["ok"] is True
