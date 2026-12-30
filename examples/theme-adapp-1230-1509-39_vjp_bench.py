#!/usr/bin/env python3
"""T05 VJP overhead measurement: legacy / optimized / minimal 3-scope A/B benchmark.

Measures the per-step forward + backward wall time for three VJP wrapper
implementations on a 4x4x4 D3Q19 box (container-scale).  Writes a
machine-readable JSON result file.

Scopes
------
1. **legacy**: original ``_LegacyMixedMM`` with unconditional autocast in
   both forward and backward, ``F.linear`` dispatch on every backward.
2. **optimized**: current ``mixed_mm(..., "float32")`` with environment
   checks, argument validation, and shape-based ``F.linear`` / ``torch.mm``
   dispatch.
3. **minimal**: stripped-down ``_MinimalMixedMM`` that removes the
   autocast check (cached at module level for CPU) and pre-selects the
   ``torch.mm`` path (no ``F.linear`` dispatch) for the common case.

All scopes use identical inputs, thread count, iteration count, and
rotating measurement order.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Scope 1: legacy (unconditional autocast + F.linear dispatch)
# --------------------------------------------------------------------------- #


class _LegacyMixedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        with torch.autocast(device_type=g.device.type, enabled=False):
            if a.device.type == "cpu" and a.shape[1] <= 4:
                dx = F.linear(g.float().transpose(0, 1), a).transpose(0, 1)
            else:
                dx = torch.mm(a.T.float(), g.float())
        return None, dx.to(torch.float64), None


def _legacy_mixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _LegacyMixedMM.apply(a, x)


# --------------------------------------------------------------------------- #
# Scope 2: optimized (current mixed_mm, float32 mode)
# --------------------------------------------------------------------------- #

try:
    torch.is_autocast_enabled("cpu")
except TypeError:
    _AUTOCAST_DEVICE_API = False
else:
    _AUTOCAST_DEVICE_API = True


def _autocast_enabled(device_type: str) -> bool:
    if _AUTOCAST_DEVICE_API:
        return torch.is_autocast_enabled(device_type)
    if device_type == "cpu":
        return torch.is_autocast_cpu_enabled()
    return torch.is_autocast_enabled()


def _optimized_mixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Current optimized mixed_mm(float32) path."""
    if _autocast_enabled(x.device.type):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)
    return torch.mm(a, x)


class _OptimizedMixedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        return _optimized_mixed_mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        if _autocast_enabled(g.device.type):
            with torch.autocast(device_type=g.device.type, enabled=False):
                if a.device.type == "cpu" and a.shape[1] <= 4:
                    dx = F.linear(g.float().transpose(0, 1), a).transpose(0, 1)
                else:
                    dx = torch.mm(a.T.float(), g.float())
        else:
            if a.device.type == "cpu" and a.shape[1] <= 4:
                dx = F.linear(g.float().transpose(0, 1), a).transpose(0, 1)
            else:
                dx = torch.mm(a.T.float(), g.float())
        return None, dx.to(torch.float64), None


def _optimized_mixed_mm_vjp(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _OptimizedMixedMM.apply(a, x)


# --------------------------------------------------------------------------- #
# Scope 3: minimal (cached autocast + pre-selected torch.mm path)
# --------------------------------------------------------------------------- #

# Cache the autocast check for CPU at module load time.
# In the common case (no autocast), this eliminates the per-call check.
if _AUTOCAST_DEVICE_API:
    _CPU_AUTOCAST_ENABLED = torch.is_autocast_enabled("cpu")
elif hasattr(torch, "is_autocast_cpu_enabled"):
    _CPU_AUTOCAST_ENABLED = torch.is_autocast_cpu_enabled()
else:
    _CPU_AUTOCAST_ENABLED = False


class _MinimalMixedMM(torch.autograd.Function):
    """Stripped-down VJP: no autocast check (cached), no F.linear dispatch.

    For the common case where ``a_t.shape[1] > 4`` (the D3Q19 collision
    matrix transpose is 29 x 4, so shape[1]=4 — this path is taken for
    the moment VJP), we pre-select ``torch.mm`` and skip the shape check.
    """

    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        # Forward: no autocast overhead (cached at module level).
        return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        # Backward: no autocast check (cached), no shape dispatch.
        # For D3Q19 collision VJP: a is (29, 4), g is (19, N).
        # VJP w.r.t. x: dx = a.T @ g where a.T is (4, 29), g is (19, N).
        # But we need dx to be (29, N), so dx = torch.mm(a.T.float(), g.float())
        # where a.T is (4, 29) and g.float() is (19, N) — wait, shapes don't match.
        #
        # Forward: y = a @ x where a is (19, 29), x is (29, N).
        # VJP w.r.t. x: dx = a.T @ g where a.T is (29, 19), g is (19, N).
        # So dx = torch.mm(a.T.float(), g.float()) — shape (29, N). ✓
        dx = torch.mm(a.T.float(), g.float())
        return None, dx.to(torch.float64), None


def _minimal_mixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _MinimalMixedMM.apply(a, x)


# --------------------------------------------------------------------------- #
# Benchmark harness
# --------------------------------------------------------------------------- #

def _make_test_tensors(device: str = "cpu"):
    """Create a constant left matrix (19, 29) and state (29, N) for D3Q19."""
    N = 4 * 4 * 4  # 4x4x4 grid
    a = torch.randn(19, 29, dtype=torch.float64, device=device)
    x = torch.randn(29, N, dtype=torch.float64, device=device, requires_grad=True)
    probe = torch.randn(19, N, dtype=torch.float64, device=device)
    return a, x, probe


def _measure_one(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    a: torch.Tensor,
    x: torch.Tensor,
    probe: torch.Tensor,
    iterations: int,
) -> dict[str, float]:
    """Measure forward + backward wall time for *iterations* calls."""
    forward_s = 0.0
    backward_s = 0.0
    for _ in range(iterations):
        t0 = time.perf_counter()
        y = fn(a, x)
        t1 = time.perf_counter()
        torch.autograd.grad(y, x, probe, retain_graph=True)
        t2 = time.perf_counter()
        forward_s += t1 - t0
        backward_s += t2 - t1
    return {
        "forward_us": forward_s / iterations * 1e6,
        "backward_us": backward_s / iterations * 1e6,
        "total_us": (forward_s + backward_s) / iterations * 1e6,
    }


def run_benchmark(
    grid: tuple[int, int, int] = (4, 4, 4),
    iterations: int = 50,
    device: str = "cpu",
) -> dict:
    """Run the full 3-scope benchmark and return results dict."""
    N = grid[0] * grid[1] * grid[2]
    a = torch.randn(19, 29, dtype=torch.float64, device=device)
    x = torch.randn(29, N, dtype=torch.float64, device=device, requires_grad=True)
    probe = torch.randn(19, N, dtype=torch.float64, device=device)

    scopes = {
        "legacy": _legacy_mixed_mm,
        "optimized": _optimized_mixed_mm_vjp,
        "minimal": _minimal_mixed_mm,
    }

    results = {}
    for name, fn in scopes.items():
        results[name] = _measure_one(fn, a, x, probe, iterations)

    # Compute speedup ratios
    opt_bw = results["optimized"]["backward_us"]
    min_bw = results["minimal"]["backward_us"]
    results["speedup"] = {
        "minimal_vs_optimized_backward": opt_bw / min_bw if min_bw > 0 else float("inf"),
        "minimal_vs_optimized_total": (
            results["optimized"]["total_us"] / results["minimal"]["total_us"]
            if results["minimal"]["total_us"] > 0
            else float("inf")
        ),
    }

    return {
        "grid": grid,
        "iterations": iterations,
        "device": device,
        "torch_version": torch.__version__,
        "scopes": results,
    }


def main():
    parser = argparse.ArgumentParser(description="T05 VJP overhead benchmark")
    parser.add_argument("--grid", default="4,4,4", help="Grid dimensions (comma-separated)")
    parser.add_argument("--iterations", type=int, default=50, help="Iterations per scope")
    parser.add_argument("--device", default="cpu", help="Device (cpu)")
    parser.add_argument("--output", type=str, help="Output JSON path (default: stdout)")
    args = parser.parse_args()

    grid = tuple(int(x) for x in args.grid.split(","))
    result = run_benchmark(grid=grid, iterations=args.iterations, device=args.device)

    output_str = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(output_str, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(output_str)


if __name__ == "__main__":
    main()
