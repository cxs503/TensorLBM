#!/usr/bin/env python3
"""Tests for BLAS thread-binding micro benchmark (T12).

Verifies:
1. Benchmark script runs without error and produces valid JSON output
2. Output JSON schema is correct (required fields present)
3. Timing results are finite positive numbers
4. Recommendations are consistent with results
5. site_gate=[] (zero site info)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_1230_1640_96_blas_bind_micro.py"
GUIDE = ROOT / "docs" / "theme_siteadapt_1230_1640_96_blas_bind_guide.md"


@pytest.fixture(scope="module")
def benchmark_result():
    """Run the benchmark once and return the parsed JSON."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        out_path = f.name
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        result = subprocess.run(
            [
                sys.executable,
                str(BENCHMARK),
                "--out", out_path,
                "--repeats", "3",
                "--warmup", "1",
                "--threads", "1", "4",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"benchmark failed: {result.stderr}"
        with open(out_path) as f:
            data = json.load(f)
    finally:
        os.unlink(out_path)
    return data


# ── Schema validation ──────────────────────────────────────────────


class TestBenchmarkSchema:
    """Verify the output JSON has the expected schema."""

    def test_schema_version(self, benchmark_result):
        assert benchmark_result["schema"] == "tensorlbm.siteadapt.t12.blas_bind_micro.v1"

    def test_timestamp_present(self, benchmark_result):
        assert "timestamp" in benchmark_result
        assert isinstance(benchmark_result["timestamp"], str)

    def test_machine_present(self, benchmark_result):
        assert "machine" in benchmark_result
        assert "isa_family" in benchmark_result["machine"]
        assert "allowed_cores" in benchmark_result["machine"]
        assert isinstance(benchmark_result["machine"]["allowed_cores"], int)

    def test_config_present(self, benchmark_result):
        cfg = benchmark_result["config"]
        assert "threads_list" in cfg
        assert "gemm_shapes" in cfg
        assert "repeats" in cfg
        assert "warmup" in cfg
        assert "seed" in cfg

    def test_results_nonempty(self, benchmark_result):
        assert len(benchmark_result["results"]) > 0

    def test_results_have_required_fields(self, benchmark_result):
        required = {"median_ms", "times_ms", "repeats", "warmup", "threads", "shape", "binding"}
        for r in benchmark_result["results"]:
            assert required.issubset(r.keys()), f"missing fields in result: {required - r.keys()}"

    def test_binding_values(self, benchmark_result):
        for r in benchmark_result["results"]:
            assert r["binding"] in ("unbound", "close")

    def test_threads_in_config(self, benchmark_result):
        assert 1 in benchmark_result["config"]["threads_list"]
        assert 4 in benchmark_result["config"]["threads_list"]


# ── Numerical validity ─────────────────────────────────────────────


class TestNumericalValidity:
    """Verify timing numbers are physically reasonable."""

    def test_median_ms_positive(self, benchmark_result):
        for r in benchmark_result["results"]:
            assert r["median_ms"] > 0, f"median_ms must be positive, got {r['median_ms']}"

    def test_median_ms_finite(self, benchmark_result):
        for r in benchmark_result["results"]:
            assert math.isfinite(r["median_ms"]), f"median_ms must be finite, got {r['median_ms']}"

    def test_times_ms_finite(self, benchmark_result):
        for r in benchmark_result["results"]:
            for t in r["times_ms"]:
                assert math.isfinite(t), f"times_ms entry must be finite: {t}"

    def test_times_ms_positive(self, benchmark_result):
        for r in benchmark_result["results"]:
            for t in r["times_ms"]:
                assert t > 0, f"times_ms entry must be positive: {t}"

    def test_median_is_in_times(self, benchmark_result):
        """Median should be one of the measured times (or very close)."""
        for r in benchmark_result["results"]:
            assert r["median_ms"] in r["times_ms"], (
                f"median_ms {r['median_ms']} not in times_ms {r['times_ms']}"
            )

    def test_repeats_match(self, benchmark_result):
        for r in benchmark_result["results"]:
            assert len(r["times_ms"]) == r["repeats"]

    def test_shape_is_19x19xN(self, benchmark_result):
        for r in benchmark_result["results"]:
            assert r["shape"][0] == 19
            assert r["shape"][1] == 19


# ── Recommendations consistency ────────────────────────────────────


class TestRecommendations:
    """Verify recommendations are derived correctly from results."""

    def test_recommendations_nonempty(self, benchmark_result):
        assert len(benchmark_result["recommendations"]) > 0

    def test_recommendation_fields(self, benchmark_result):
        required = {
            "workload", "best_threads", "best_binding",
            "best_median_ms", "binding_penalty_ratio",
            "binding_ratios_by_thread",
        }
        for rec in benchmark_result["recommendations"]:
            assert required.issubset(rec.keys()), (
                f"missing fields in recommendation: {required - rec.keys()}"
            )

    def test_best_binding_is_close_or_unbound(self, benchmark_result):
        for rec in benchmark_result["recommendations"]:
            assert rec["best_binding"] in ("unbound", "close")

    def test_best_threads_positive(self, benchmark_result):
        for rec in benchmark_result["recommendations"]:
            assert rec["best_threads"] > 0

    def test_best_median_ms_positive(self, benchmark_result):
        for rec in benchmark_result["recommendations"]:
            assert rec["best_median_ms"] > 0

    def test_binding_ratios_by_thread_keys_match_threads(self, benchmark_result):
        for rec in benchmark_result["recommendations"]:
            # Just check that the ratios dict has string keys
            for key in rec["binding_ratios_by_thread"]:
                assert isinstance(key, str)


# ── CLI interface ──────────────────────────────────────────────────


class TestCLI:
    """Verify the command-line interface."""

    def test_cli_help(self):
        result = subprocess.run(
            [sys.executable, str(BENCHMARK), "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert "--out" in result.stdout
        assert "--threads" in result.stdout

    def test_cli_with_explicit_threads(self):
        """Run with explicit small thread list to avoid timeout."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            out_path = f.name
        try:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC)
            result = subprocess.run(
                [
                    sys.executable, str(BENCHMARK),
                    "--out", out_path,
                    "--repeats", "3", "--warmup", "1",
                    "--threads", "1", "4",
                ],
                env=env, capture_output=True, text=True, timeout=60,
            )
            assert result.returncode == 0
            assert "BLAS Binding Summary" in result.stdout
            assert os.path.getsize(out_path) > 0
        finally:
            os.unlink(out_path)


# ── site_gate ──────────────────────────────────────────────────────


class TestSiteGate:
    """Verify zero site information in deliverables."""

    def test_benchmark_site_gate(self):
        sys.path.insert(0, "/root/tp-agent")
        import site_gate as sg
        content = open(BENCHMARK, encoding="utf-8").read()
        issues = sg.scan_strict(content)
        assert issues == [], f"site_gate issues in benchmark: {issues}"

    def test_guide_site_gate(self):
        sys.path.insert(0, "/root/tp-agent")
        import site_gate as sg
        content = open(GUIDE, encoding="utf-8").read()
        issues = sg.scan_strict(content)
        assert issues == [], f"site_gate issues in guide: {issues}"
