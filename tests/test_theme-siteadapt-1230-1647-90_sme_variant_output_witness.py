"""Regression tests for timed-output witnessing in the SME FP64 variants."""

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
PROBE_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-1647-90_sme_variant_output_witness.py"
VARIANTS_PATH = ROOT / "benchmarks" / "theme-siteadapt-1229-2143-27_sme_f64_variants.py"
PREFIX_PATH = ROOT / "docs" / "theme-siteadapt-1230-1647-90_prefix_evidence.json"
FIXED_PATH = ROOT / "docs" / "theme-siteadapt-1230-1647-90_fixed_evidence.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load("_sme_variant_output_witness_tests", PROBE_PATH)
VARIANTS = _load("_sme_variant_output_witness_variants", VARIANTS_PATH)


@pytest.fixture(scope="module")
def prefix_report() -> dict:
    return PROBE.load_report(PREFIX_PATH)


@pytest.fixture(scope="module")
def fixed_report() -> dict:
    return PROBE.load_report(FIXED_PATH)


def test_prefix_evidence_reproduces_18_false_accepts(prefix_report: dict) -> None:
    assert prefix_report["witness_supported"] is False
    assert prefix_report["summary"] == {
        "failure_cases": 18,
        "failure_rejected": 0,
        "failure_false_accepts": 18,
        "expected_messages": 0,
        "legal_controls": 9,
        "legal_passed": 9,
        "status": "LEGACY_FALSE_ACCEPTS",
    }
    assert all(row["finite_gflops"] is True for row in prefix_report["failures"])
    assert all(row["output_finite"] is True for row in prefix_report["failures"])
    assert all(row["gflops"] > 0.0 for row in prefix_report["failures"])


def test_fixed_evidence_rejects_18_and_accepts_9(fixed_report: dict) -> None:
    assert fixed_report["witness_supported"] is True
    assert fixed_report["summary"] == {
        "failure_cases": 18,
        "failure_rejected": 18,
        "failure_false_accepts": 0,
        "expected_messages": 18,
        "legal_controls": 9,
        "legal_passed": 9,
        "status": "PASS",
    }
    assert all(row["rejected"] is True for row in fixed_report["failures"])
    assert all(row["output_finite"] is False for row in fixed_report["failures"])
    assert all(row["passed"] is True for row in fixed_report["legal_controls"])


@pytest.mark.parametrize("case_index", range(9))
@pytest.mark.parametrize("phase", ["warmup", "timed"])
def test_each_no_write_fault_is_rejected(case_index: int, phase: str) -> None:
    shape = VARIANTS.SMOKE_SHAPES[case_index // 3]
    blocks = VARIANTS.BLOCK_CONFIGS[case_index % 3]
    row = PROBE.run_failure_probe(VARIANTS, shape, blocks, phase)
    assert row["rejected"] is True
    assert row["raised"] is True
    expected = "during warmup" if phase == "warmup" else "during timing"
    assert expected in row["error"]
    assert row["output_finite"] is False
    assert row["output_relative_error"] is None


@pytest.mark.parametrize("case_index", range(9))
def test_each_legal_control_writes_every_call(case_index: int) -> None:
    shape = VARIANTS.SMOKE_SHAPES[case_index // 3]
    blocks = VARIANTS.BLOCK_CONFIGS[case_index % 3]
    row = PROBE.run_legal_probe(VARIANTS, shape, blocks)
    assert row["passed"] is True
    assert row["raised"] is False
    assert row["calls"] == 4
    assert row["sample_count"] == 3
    assert row["relative_max_error"] <= PROBE.FP64_TOLERANCE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"out": torch.empty(2, 2, dtype=torch.float64)},
        {"reference": torch.empty(2, 2, dtype=torch.float64)},
        {"tolerance": 1e-12},
        {
            "out": torch.empty(2, 2, dtype=torch.float64),
            "reference": torch.empty(2, 2, dtype=torch.float64),
        },
        {
            "out": torch.empty(2, 2, dtype=torch.float64),
            "tolerance": 1e-12,
        },
        {
            "reference": torch.empty(2, 2, dtype=torch.float64),
            "tolerance": 1e-12,
        },
    ],
)
def test_measure_requires_complete_witness_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="supplied together"):
        VARIANTS._measure(lambda: None, 1, 1, **kwargs)


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -1.0, True])
def test_measure_rejects_invalid_tolerance(tolerance) -> None:
    out = torch.zeros(2, 2, dtype=torch.float64)
    reference = torch.zeros_like(out)
    with pytest.raises(ValueError, match="finite non-negative"):
        VARIANTS._measure(
            lambda: None,
            1,
            1,
            out=out,
            reference=reference,
            tolerance=tolerance,
        )


def test_measure_rejects_nonfinite_output() -> None:
    out = torch.zeros(2, 2, dtype=torch.float64)
    reference = torch.zeros_like(out)
    with pytest.raises(AssertionError, match="non-finite output during warmup"):
        VARIANTS._measure(
            lambda: None,
            1,
            1,
            out=out,
            reference=reference,
            tolerance=1e-12,
            route="no-write",
        )


def test_measure_rejects_finite_parity_drift() -> None:
    out = torch.zeros(2, 2, dtype=torch.float64)
    reference = torch.zeros_like(out)

    def drift() -> None:
        out.fill_(1.0)

    with pytest.raises(AssertionError, match="output parity failed during warmup"):
        VARIANTS._measure(
            drift,
            1,
            1,
            out=out,
            reference=reference,
            tolerance=1e-12,
            route="drift",
        )


def test_measure_poisons_output_before_every_call() -> None:
    reference = torch.arange(4, dtype=torch.float64).reshape(2, 2)
    out = torch.empty_like(reference)
    seen = []

    def writer() -> None:
        seen.append(bool(torch.isnan(out).all().item()))
        out.copy_(reference)

    timing = VARIANTS._measure(
        writer,
        3,
        1,
        out=out,
        reference=reference,
        tolerance=1e-12,
        route="writer",
    )
    assert seen == [True, True, True, True]
    assert len(timing["samples_s"]) == 3
    assert torch.equal(out, reference)


def test_run_smoke_keeps_nine_row_numerical_and_affinity_contract() -> None:
    report = VARIANTS.run_smoke(repeats=3, warmup=1, threads=1)
    VARIANTS.validate_report(report)
    assert report["row_count"] == 9
    assert report["summary"]["all_within_tolerance"] is True
    assert report["summary"]["max_relative_max_error"] <= 1e-12
    assert report["summary"]["all_finite_timings"] is True
    assert report["summary"]["all_affinity_restored"] is True


@pytest.mark.parametrize(
    "mutation",
    [
        "false_accept",
        "legal_failure",
        "duplicate_failure",
        "summary_drift",
        "extra_field",
        "nonfinite_gflops",
        "source_hash",
        "performance_label",
        "missing_coverage",
    ],
)
def test_probe_report_validator_rejects_semantic_mutations(
    fixed_report: dict, mutation: str
) -> None:
    report = copy.deepcopy(fixed_report)
    if mutation == "false_accept":
        report["failures"][0]["rejected"] = False
    elif mutation == "legal_failure":
        report["legal_controls"][0]["passed"] = False
    elif mutation == "duplicate_failure":
        report["failures"][1] = copy.deepcopy(report["failures"][0])
    elif mutation == "summary_drift":
        report["summary"]["failure_rejected"] = 17
    elif mutation == "extra_field":
        report["unexpected"] = True
    elif mutation == "nonfinite_gflops":
        report["failures"][0]["gflops"] = float("nan")
    elif mutation == "source_hash":
        report["source_sha256"] = "0" * 63
    elif mutation == "performance_label":
        report["is_performance_measurement"] = True
    elif mutation == "missing_coverage":
        report["failures"].pop()
        report["failure_case_count"] = 17
    with pytest.raises(ValueError):
        PROBE.validate_report(report)


def test_cli_writes_and_checks_fixed_evidence(tmp_path: Path) -> None:
    output = tmp_path / "evidence.json"
    markdown = tmp_path / "evidence.md"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(PROBE_PATH),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-1000:]
    report = PROBE.load_report(output)
    assert report["summary"]["status"] == "PASS"
    assert "Rejected: 18" in markdown.read_text(encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr[-1000:]
    assert json.loads(checked.stdout)["ok"] is True


@pytest.mark.parametrize(
    "payload",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"value":NaN}',
        '{"value":Infinity}',
    ],
)
def test_cli_check_rejects_ambiguous_or_nonfinite_json(tmp_path: Path, payload: str) -> None:
    source = tmp_path / "bad.json"
    source.write_text(payload, encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(source)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode != 0
