"""Test that the T08 micro GEMM benchmark's default baseline path resolves
regardless of the invocation CWD (defect fix for theme-siteadapt-0101-2226-24).

The active benchmark (``benchmarks/lbm_micro_gemm_bench.py``) previously used a
CWD-relative default ``--baseline baseline.json``, so running it from the repo
root (or any directory other than ``benchmarks/``) silently skipped the
regression comparison even though the committed baseline exists at
``benchmarks/baseline.json``.  This test pins the fixed behaviour: the default
baseline resolves relative to the script, the comparison runs, and the
regression report is produced.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# Ensure the benchmark module is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
import lbm_micro_gemm_bench as bench  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_BASELINE = REPO_ROOT / "benchmarks" / "baseline.json"


def test_default_baseline_resolves_from_any_cwd(tmp_path, monkeypatch, capsys):
    """Running main() with default args from a non-benchmarks CWD must find the
    committed baseline and produce the regression report."""
    assert COMMITTED_BASELINE.exists(), "committed baseline must exist"
    monkeypatch.chdir(tmp_path)

    old_argv = sys.argv
    sys.argv = ["lbm_micro_gemm_bench.py"]  # no --baseline / --output -> defaults
    try:
        bench.main()
    finally:
        sys.argv = old_argv

    captured = capsys.readouterr()
    assert "Comparing with baseline" in captured.out
    assert "No baseline found" not in captured.out

    # Default --output results.json lands in the (temporary) CWD.
    assert (tmp_path / "results.json").exists()
    results = json.loads((tmp_path / "results.json").read_text())
    assert isinstance(results, list) and len(results) > 0

    # The regression report is produced with the carries the baseline table.
    report = (tmp_path / "regression_report.md").read_text()
    assert "Baseline (GFLOPS)" in report
    assert "Status" in report


def test_explicit_baseline_still_works(tmp_path, monkeypatch):
    """Explicit --baseline remains honoured (backward compatibility)."""
    monkeypatch.chdir(tmp_path)
    custom_baseline = tmp_path / "custom_baseline.json"
    custom_baseline.write_text(
        json.dumps([{"label": "FP64_64x64x64", "throughput_gflops": 1.0}])
    )
    old_argv = sys.argv
    sys.argv = [
        "lbm_micro_gemm_bench.py",
        "--baseline",
        str(custom_baseline),
        "--output",
        str(tmp_path / "custom_results.json"),
    ]
    try:
        bench.main()
    finally:
        sys.argv = old_argv

    assert (tmp_path / "custom_results.json").exists()
    results = json.loads((tmp_path / "custom_results.json").read_text())
    assert isinstance(results, list) and len(results) > 0
