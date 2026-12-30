"""Tests for LBM Micro GEMM Benchmark."""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch

# Ensure the benchmark module is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'benchmarks'))
import lbm_micro_gemm_bench as bench


class TestBenchmarkGemm:
    def test_benchmark_gemm_returns_dict(self):
        result = bench.benchmark_gemm(32, 32, 32, torch.float64, "test")
        assert isinstance(result, dict)
        assert "throughput_gflops" in result
        assert result["throughput_gflops"] > 0

    def test_benchmark_gemm_fp64(self):
        result = bench.benchmark_gemm(64, 64, 64, torch.float64, "FP64")
        assert result["dtype"] == "torch.float64"
        assert result["M"] == 64
        assert result["N"] == 64
        assert result["K"] == 64

    def test_benchmark_gemm_bf16(self):
        result = bench.benchmark_gemm(64, 64, 64, torch.bfloat16, "BF16")
        assert result["dtype"] == "torch.bfloat16"


class TestRunBenchmarks:
    def test_run_benchmarks_returns_list(self):
        results = bench.run_benchmarks()
        assert isinstance(results, list)
        assert len(results) > 0

    def test_run_benchmarks_fp64_present(self):
        results = bench.run_benchmarks()
        labels = [r["label"] for r in results]
        assert any("FP64" in l for l in labels)

    def test_run_benchmarks_mixed_present(self):
        results = bench.run_benchmarks()
        labels = [r["label"] for r in results]
        assert any("BF16" in l for l in labels)
        assert any("FP16" in l for l in labels)


class TestCompareWithBaseline:
    def test_compare_with_baseline(self, tmp_path):
        baseline = [
            {"label": "FP64_64x64x64", "throughput_gflops": 10.0},
            {"label": "FP64_128x128x128", "throughput_gflops": 20.0},
        ]
        results = [
            {"label": "FP64_64x64x64", "throughput_gflops": 9.0},
            {"label": "FP64_128x128x128", "throughput_gflops": 22.0},
        ]
        baseline_path = tmp_path / "baseline.json"
        baseline_path.write_text(json.dumps(baseline))
        
        regression = bench.compare_with_baseline(results, str(baseline_path))
        assert "regression" in regression
        assert len(regression["regression"]) == 2
        assert regression["regression"][0]["status"] == "REGRESSION"
        assert regression["regression"][1]["status"] == "IMPROVEMENT"

    def test_compare_no_baseline(self, tmp_path):
        results = [{"label": "FP64_64x64x64", "throughput_gflops": 10.0}]
        baseline_path = tmp_path / "baseline.json"
        baseline_path.write_text("[]")
        
        regression = bench.compare_with_baseline(results, str(baseline_path))
        assert regression["regression"][0]["status"] == "NO_BASELINE"


class TestGenerateReport:
    def test_generate_report(self, tmp_path):
        regression = [
            {"label": "FP64_64x64x64", "current_gflops": 10.0, "baseline_gflops": 12.0, "diff_gflops": -2.0, "pct_change": -16.67, "status": "REGRESSION"},
        ]
        report_path = tmp_path / "report.md"
        bench.generate_report(regression, str(report_path))
        assert report_path.exists()
        content = report_path.read_text()
        assert "FP64_64x64x64" in content
        assert "REGRESSION" in content


class TestMain:
    def test_main_creates_output(self, tmp_path):
        baseline_path = tmp_path / "baseline.json"
        baseline_path.write_text("[]")
        output_path = tmp_path / "results.json"
        
        # Mock sys.argv
        old_argv = sys.argv
        sys.argv = ["lbm_micro_gemm_bench.py", "--baseline", str(baseline_path), "--output", str(output_path)]
        
        try:
            bench.main()
        finally:
            sys.argv = old_argv
        
        assert output_path.exists()
        results = json.loads(output_path.read_text())
        assert isinstance(results, list)
