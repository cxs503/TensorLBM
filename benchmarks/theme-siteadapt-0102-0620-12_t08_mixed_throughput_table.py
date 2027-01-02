"""T08 increment: FP64 vs BF16 throughput comparison table (regression data).

Extends the merged T08 micro-benchmark (``benchmarks/t08_perf_regression_micro.py``,
fp64 + bf16 arms) with the comparison table its spec calls for: one JSON with
per-arm throughput and the machine-independent bf16:fp64 throughput ratio.

Why the ratio is the regression signal
--------------------------------------
Absolute GFLOPS drifts across machines and thread counts, so an absolute
threshold cannot see a *relative* regression of the bf16 (mixed-precision
GEMM) path against the fp64 path. The ratio is machine-independent: if the
bf16 GEMM path silently degrades (e.g. a kernel dispatch change), the ratio
moves even when both arms still "pass" absolute floors. The GEMM path
throughput is the denominator of the SUBOFF production wall-time ledger
(utilization / effective efficiency / waste), so a ratio regression means
production wall-time becomes unpredictable.

The gate band [0.7, 2.5] is **pre-declared** in
``tests/test_theme-siteadapt-0102-0620-12_t08_mixed_throughput_gate.py``;
it is a sanity band, not a performance promise.

Usage:
    python3 benchmarks/theme-siteadapt-0102-0620-12_t08_mixed_throughput_table.py \
        [--steps N] [--grid SIZE] [--output PATH]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

# Make both the package source and this benchmarks directory importable.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE))

# Reuse the merged T08 micro-benchmark arms verbatim (no re-implementation):
# run_benchmark does 5 warmup steps + N timed steps of differentiable_step_gemm.
from t08_perf_regression_micro import FLOP_PER_CELL, run_benchmark  # noqa: E402

# Pre-declared gate band for the bf16:fp64 throughput ratio (sanity band,
# not a performance promise). The gate test asserts the same band.
RATIO_BAND = (0.7, 2.5)


def _arm_record(result: dict) -> dict:
    """Normalize one arm's benchmark result into a status-bearing record."""
    if "throughput_gflops" in result:
        return {
            "status": "ok",
            "throughput_gflops": float(result["throughput_gflops"]),
            "steps_per_sec": float(result["steps_per_sec"]),
            "elapsed_s": float(result["elapsed_s"]),
        }
    if "error" in result:
        return {"status": "error", "error": str(result["error"])}
    if "skipped" in result:
        return {"status": "skipped", "reason": str(result["skipped"])}
    return {"status": "error", "error": "unrecognized arm result shape"}


def build_comparison_table(
    steps: int, grid_size: int, device: str = "cpu"
) -> dict:
    """Run both arms and assemble the comparison table (the T08 spec gap)."""
    import torch

    fp64_raw = run_benchmark(steps, grid_size, device=device, dtype=torch.float64)
    bf16_raw = run_benchmark(steps, grid_size, device=device, dtype=torch.bfloat16)

    fp64 = _arm_record(fp64_raw)
    bf16 = _arm_record(bf16_raw)

    comparison: dict = {
        "fp64_gflops": fp64.get("throughput_gflops"),
        "bf16_gflops": bf16.get("throughput_gflops"),
        "fp64_steps_per_sec": fp64.get("steps_per_sec"),
        "bf16_steps_per_sec": bf16.get("steps_per_sec"),
        "bf16_over_fp64_ratio": None,
    }
    if fp64["status"] == "ok" and bf16["status"] == "ok":
        comparison["bf16_over_fp64_ratio"] = bf16["throughput_gflops"] / fp64["throughput_gflops"]

    ratio = comparison["bf16_over_fp64_ratio"]
    gate_pass = (
        ratio is not None
        and RATIO_BAND[0] <= ratio <= RATIO_BAND[1]
        and fp64["status"] == "ok"
        and bf16["status"] == "ok"
    )

    return {
        "task_key": "theme-siteadapt-0102-0620-12",
        "kind": "t08-mixed-throughput-comparison-table",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "config": {
            "grid_size": grid_size,
            "steps": steps,
            "device": device,
            "flop_per_cell": FLOP_PER_CELL,
            "warmup_steps": 5,
        },
        "arms": {"fp64": fp64, "bf16": bf16},
        "comparison": comparison,
        "gate": {
            "ratio_band": list(RATIO_BAND),
            "band_is_predeclared": True,
            "band_is_sanity_not_promise": True,
            "pass": gate_pass,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="T08 increment: FP64 vs BF16 throughput comparison table"
    )
    parser.add_argument("--steps", type=int, default=50, help="Timed steps per arm")
    parser.add_argument("--grid", type=int, default=16, help="Grid size (N^3)")
    parser.add_argument(
        "--output",
        type=str,
        default="theme-siteadapt-0102-0620-12_t08_mixed_throughput.json",
        help="Output JSON file",
    )
    args = parser.parse_args()

    table = build_comparison_table(args.steps, args.grid)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    c = table["comparison"]
    print(
        f"fp64: {c['fp64_gflops']:.3f} GFLOPS | "
        f"bf16: {c['bf16_gflops']:.3f} GFLOPS | "
        f"ratio(bf16/fp64): {c['bf16_over_fp64_ratio']} | "
        f"gate: {table['gate']['pass']}"
    )
    print(f"comparison table saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
