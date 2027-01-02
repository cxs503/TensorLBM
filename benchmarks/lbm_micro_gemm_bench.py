#!/usr/bin/env python3
"""CI-friendly micro benchmark for FP64 and mixed-precision GEMM throughput.

Runs a small set of GEMM operations on CPU, measures throughput (GFLOPS),
and outputs results to `results.json`.  Optionally compares against a
`baseline.json` and generates `regression_report.md`.

Usage:
    python benchmarks/lbm_micro_gemm_bench.py [--baseline baseline.json] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def benchmark_gemm(M: int, N: int, K: int, dtype: torch.dtype, label: str) -> dict:
    """Run a single GEMM benchmark and return throughput stats."""
    A = torch.randn(M, K, dtype=dtype, device="cpu")
    B = torch.randn(K, N, dtype=dtype, device="cpu")
    # Warmup
    _ = torch.matmul(A, B)
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    # Benchmark
    iterations = 100
    start = time.perf_counter()
    for _ in range(iterations):
        _ = torch.matmul(A, B)
    end = time.perf_counter()

    elapsed = end - start
    flops = 2.0 * M * N * K * iterations
    throughput_gflops = flops / elapsed / 1e9

    return {
        "label": label,
        "M": M,
        "N": N,
        "K": K,
        "dtype": str(dtype),
        "throughput_gflops": round(throughput_gflops, 4),
        "elapsed_s": round(elapsed, 4),
    }


def run_benchmarks() -> list[dict]:
    """Run the full set of micro benchmarks."""
    results = []

    # FP64 benchmarks
    results.append(benchmark_gemm(64, 64, 64, torch.float64, "FP64_64x64x64"))
    results.append(benchmark_gemm(128, 128, 128, torch.float64, "FP64_128x128x128"))
    results.append(benchmark_gemm(256, 256, 256, torch.float64, "FP64_256x256x256"))

    # Mixed precision benchmarks (BF16)
    results.append(benchmark_gemm(64, 64, 64, torch.bfloat16, "BF16_64x64x64"))
    results.append(benchmark_gemm(128, 128, 128, torch.bfloat16, "BF16_128x128x128"))

    # Mixed precision benchmarks (FP16)
    results.append(benchmark_gemm(64, 64, 64, torch.float16, "FP16_64x64x64"))
    results.append(benchmark_gemm(128, 128, 128, torch.float16, "FP16_128x128x128"))

    return results


def compare_with_baseline(results: list[dict], baseline_path: str) -> dict:
    """Compare results with baseline and generate regression report."""
    baseline = json.loads(Path(baseline_path).read_text())
    baseline_map = {r["label"]: r["throughput_gflops"] for r in baseline}

    regression = []
    for r in results:
        label = r["label"]
        current = r["throughput_gflops"]
        baseline_val = baseline_map.get(label)
        if baseline_val is not None:
            diff = current - baseline_val
            pct = (diff / baseline_val) * 100 if baseline_val != 0 else 0.0
            regression.append(
                {
                    "label": label,
                    "current_gflops": current,
                    "baseline_gflops": baseline_val,
                    "diff_gflops": round(diff, 4),
                    "pct_change": round(pct, 2),
                    "status": "REGRESSION" if pct < -5 else ("IMPROVEMENT" if pct > 5 else "OK"),
                }
            )
        else:
            regression.append(
                {
                    "label": label,
                    "current_gflops": current,
                    "baseline_gflops": None,
                    "diff_gflops": None,
                    "pct_change": None,
                    "status": "NO_BASELINE",
                }
            )

    return {"regression": regression}


def generate_report(regression: list[dict], output_path: str) -> None:
    """Generate a markdown regression report."""
    lines = [
        "# GEMM Throughput Regression Report",
        "",
        "| Label | Current (GFLOPS) | Baseline (GFLOPS) | Diff | % Change | Status |",
        "|-------|------------------|-------------------|------|----------|--------|",
    ]
    for r in regression:
        lines.append(
            f"| {r['label']} "
            f"| {r['current_gflops']} "
            f"| {r['baseline_gflops']} "
            f"| {r['diff_gflops']} "
            f"| {r['pct_change']}% "
            f"| {r['status']} |"
        )
    lines.append("")
    Path(output_path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="LBM Micro GEMM Benchmark")
    # Default baseline resolves relative to this script so the committed
    # benchmarks/baseline.json is found regardless of the invocation CWD.
    _default_baseline = str(Path(__file__).resolve().parent / "baseline.json")
    parser.add_argument("--baseline", default=_default_baseline, help="Baseline JSON file")
    parser.add_argument("--output", default="results.json", help="Output JSON file")
    args = parser.parse_args()

    print("Running LBM Micro GEMM Benchmarks...")
    results = run_benchmarks()

    # Save results
    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"Results saved to {args.output}")

    # Compare with baseline if exists
    if Path(args.baseline).exists():
        print(f"Comparing with baseline {args.baseline}...")
        regression = compare_with_baseline(results, args.baseline)
        report_path = "regression_report.md"
        generate_report(regression["regression"], report_path)
        print(f"Regression report saved to {report_path}")
        for r in regression["regression"]:
            if r["status"] == "REGRESSION":
                print(f"  WARNING: {r['label']} shows regression: {r['pct_change']}%")
    else:
        print(f"No baseline found at {args.baseline}, skipping comparison.")


if __name__ == "__main__":
    main()
