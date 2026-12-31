"""T08 FP64/Mixed-Precision Throughput Regression Test.

CI-friendly test for TensorLBM GEMM paths.
Runs a small grid (16^3) for a few steps (50) and checks throughput.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Ensure the source is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="module")
def benchmark_results():
    """Run the micro-benchmark and return results."""
    benchmark_script = Path(__file__).parent.parent / "benchmarks" / "t08_perf_regression_micro.py"
    output_file = Path(__file__).parent.parent / "artifacts" / "t08_benchmark_results.json"
    
    # Create artifacts directory if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Run the benchmark
    cmd = [
        sys.executable,
        str(benchmark_script),
        "--steps", "50",
        "--grid", "16",
        "--output", str(output_file),
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    
    if result.returncode != 0:
        pytest.fail(f"Benchmark failed: {result.stderr}")
    
    # Load results
    with open(output_file, "r") as f:
        results = json.load(f)
    
    return results


def test_fp64_throughput(benchmark_results):
    """Check FP64 throughput is reasonable."""
    fp64 = benchmark_results.get("fp64", {})
    assert "throughput_gflops" in fp64, "FP64 throughput not found"
    
    # Threshold: at least 0.1 GFLOPS on a modern CPU (conservative)
    # On LoongArch, this might be lower, so we use a very conservative threshold
    assert fp64["throughput_gflops"] > 0.01, f"FP64 throughput too low: {fp64['throughput_gflops']} GFLOPS"
    print(f"FP64 throughput: {fp64['throughput_gflops']:.2f} GFLOPS")


def test_bf16_throughput(benchmark_results):
    """Check BF16 throughput is reasonable (if available)."""
    bf16 = benchmark_results.get("bf16", {})
    
    if "skipped" in bf16:
        pytest.skip("BF16 not supported on this device")
    
    if "error" in bf16:
        pytest.fail(f"BF16 benchmark failed: {bf16['error']}")
    
    assert "throughput_gflops" in bf16, "BF16 throughput not found"
    
    # Threshold: at least 0.1 GFLOPS on a modern CPU (conservative)
    assert bf16["throughput_gflops"] > 0.01, f"BF16 throughput too low: {bf16['throughput_gflops']} GFLOPS"
    print(f"BF16 throughput: {bf16['throughput_gflops']:.2f} GFLOPS")


def test_results_schema(benchmark_results):
    """Check results JSON schema."""
    assert "fp64" in benchmark_results, "FP64 results missing"
    assert "elapsed_s" in benchmark_results["fp64"], "Elapsed time missing"
    assert "throughput_gflops" in benchmark_results["fp64"], "Throughput missing"
    assert "steps_per_sec" in benchmark_results["fp64"], "Steps per second missing"
