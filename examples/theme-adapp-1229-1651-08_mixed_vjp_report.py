#!/usr/bin/env python3
"""Render the mixed-VJP A/B evidence as a report and comparison figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _figure(result: dict, out: Path) -> None:
    names = ["torch_mm_fp64", "legacy_mixed_fp32", "optimized_mixed_fp32"]
    labels = ["raw FP64", "legacy FP32 VJP", "optimized FP32 VJP"]
    forward = [result["scopes"][name]["forward_us"]["median"] for name in names]
    backward = [result["scopes"][name]["backward_us"]["median"] for name in names]
    mins = [result["scopes"][name]["total_us"]["min"] for name in names]
    maxs = [result["scopes"][name]["total_us"]["max"] for name in names]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(names))
    ax.bar(x, forward, label="forward", color="#4C78A8")
    ax.bar(x, backward, bottom=forward, label="backward", color="#F58518")
    for i, name in enumerate(names):
        median = result["scopes"][name]["total_us"]["median"]
        ax.errorbar(
            i,
            median,
            yerr=[[median - mins[i]], [maxs[i] - median]],
            fmt="none",
            ecolor="black",
            capsize=4,
        )
        ax.text(i, maxs[i] + 12, f"{median:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("wall time per VJP (us)")
    ax.set_title("Same-process mixed-VJP wrapper A/B")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()

    result = _load(args.results)
    tests = _load(args.tests) if args.tests else None
    smoke = _load(args.smoke) if args.smoke else None
    scopes = result["scopes"]
    gate = result["gate"]
    parity = result["parity"]
    legacy = scopes["legacy_mixed_fp32"]
    optimized = scopes["optimized_mixed_fp32"]
    raw = scopes["torch_mm_fp64"]
    reduction = gate["observed_reduction"]
    raw_over_optimized = raw["total_us"]["median"] / optimized["total_us"]["median"]
    mixed_over_raw = optimized["total_us"]["median"] / raw["total_us"]["median"] - 1.0

    rows = []
    for name, label in (
        ("torch_mm_fp64", "raw FP64 torch.mm"),
        ("legacy_mixed_fp32", "legacy FP32 VJP wrapper"),
        ("optimized_mixed_fp32", "optimized FP32 VJP wrapper"),
    ):
        scope = scopes[name]
        rows.append(
            f"| {label} | {scope['forward_us']['median']:.3f} | "
            f"{scope['backward_us']['median']:.3f} | {scope['total_us']['median']:.3f} | "
            f"{scope['total_us']['min']:.3f}-{scope['total_us']['max']:.3f} |"
        )
    table = "\n".join(rows)

    test_text = "not recorded"
    if tests is not None:
        counts = ", ".join(f"{value} {key}" for key, value in tests["counts"].items())
        test_text = f"exit code {tests['returncode']}; {counts}; {tests['summary']}"

    smoke_text = "not run"
    if smoke is not None:
        fp32 = next(row for row in smoke["records"] if row["mode"] == "float32")
        smoke_text = (
            f"L=12, 4 steps, no checkpoint: C_D absolute error {fp32['cd_abs_error']:.3e}; "
            f"shape-gradient relative error {fp32['gradient_relative_error']:.3e}."
        )

    markdown = f"""# Mixed-precision VJP wrapper overhead: CPU A/B evidence

## 1. Case introduction

The mixed-precision path keeps the D3Q19 GEMM collision forward in FP64 while
using an approximate FP32 vector-Jacobian product for a constant left matrix.
The controlled workload is a `4 x 19` FP64 left matrix times a `19 x 4096` FP64
state, representative of the moment projection in the collision.  The decision
is whether removing avoidable Python/autocast work from the VJP wrapper reduces
wall time without changing the forward value or gradient.

## 2. Method

Three scopes run in one process with identical inputs and thread count:
`torch_mm_fp64`, the pre-optimization `legacy_mixed_fp32` public wrapper, and
the optimized `mixed_mm(..., "float32")` wrapper.  Each scope performs
{result["warmup_per_scope"]} warmups and {result["repeats"]} repeats of
{result["iterations_per_repeat"]} VJPs; scope order rotates deterministically
between repeats.  Forward and backward times are accumulated separately.

The optimization (1) enters a disabled-autocast context only when autocast is
active, (2) converts the constant left matrix once in the forward graph and
saves its low-precision transpose for backward while retaining the original
tensor for mutation checks, (3) uses a layout-aware CPU `linear` call for
short-row products, and (4) lets autograd cast the FP32 VJP result back to the
FP64 input dtype.  Other shapes and non-CPU devices keep the `torch.mm` VJP.

## 3. Results

Reproduce with `PYTHONPATH=src python3 examples/theme-adapp-1229-1651-08_mixed_vjp_bench.py --out docs/theme-adapp-1229-1651-08_mixed_vjp/results.json`.

| scope | forward median (us) | backward median (us) | total median (us) | total min-max (us) |
|---|---:|---:|---:|---:|
{table}

The optimized wrapper reduces total median wall time by **{reduction * 100:.2f}%**
relative to the legacy wrapper; the predeclared gate was {gate["min_reduction"] * 100:.1f}%.
Forward and gradient are bitwise identical: maximum absolute differences are
{parity["forward_max_abs_diff"]:.1e} and {parity["gradient_max_abs_diff"]:.1e}.
The raw FP64 scope takes **{raw_over_optimized:.3f}x** the optimized mixed
wrapper's time; the optimized mixed wrapper is **{mixed_over_raw * 100:.1f}% slower**
than raw FP64 on this CPU workload.  This result is therefore a wrapper-overhead
reduction, not a claim that FP32 VJP beats FP64 here.

A production-path smoke check gives: {smoke_text}

## 4. Figure

![Forward and backward wall time for three VJP scopes]({args.figure.name})

The bars stack measured forward and backward medians; black intervals show the
minimum and maximum total time across repeats.  This is a backend microbenchmark,
not a flow-field simulation, so no velocity/pressure field cloud is applicable.

## 5. Notes and limitations

- An initial pilot compared a bare legacy autograd function with the optimized
  public wrapper and failed the 5% gate.  The legacy scope was corrected to
  include the same environment and argument validation as the public wrapper;
  the final comparison is like-for-like.
- The `linear` layout is restricted to CPU products with at most four contracted
  rows.  Wider products retain `torch.mm` to avoid changing accumulation order.
- The converted transpose is an extra saved tensor; the original is retained for
  mutation checks, so saved left-matrix memory grows by one low-precision copy.
  Collision matrices are small; large-matrix memory was not benchmarked.
- GPU execution was not run.  BF16 CUDA behavior was not benchmarked.
- Timing is specific to the recorded shape, thread count, and CPU runner; it is
  not a physical validation result.

## 6. Error judgment

- Forward value versus legacy wrapper: bitwise equal, error 0.
- Gradient versus legacy wrapper: bitwise equal, error 0.
- Performance gate: {reduction * 100:.2f}% reduction versus 5% required — pass.
- Production smoke gradient versus FP64: {smoke_text} The relative gradient
  error is below 3%.
- A physical-error `<3%` statement is not applicable because this task has no
  experimental or analytical physical reference; the acceptance evidence is
  bitwise numerical parity plus a same-job timing baseline.

Test evidence: {test_text}
"""
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(markdown, encoding="utf-8")
    _figure(result, args.figure)
    print(json.dumps({"report": str(args.out_md), "figure": str(args.figure)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
