"""T03 BF16 GEMM CPU-side operator equivalence + micro-timing (D3Q19 collision shape).

Self-contained, container-CPU runnable.  No remote dependency.

The production SUBOFF fast path (``suboff_fast_cpu``) computes its two
collision products through the common GEMM module as ``f_post = M @ f_pre``
with ``M`` a 19x19 D3Q19 collision matrix and ``f_pre`` a ``(19, N)``
population tensor.  This module measures, on that exact shape family:

* fp64 reference:            ``torch.mm`` with fp64 in / fp64 accumulate
* mixed arm A (bf16+fp64):   bf16 operands, fp64 accumulation
* mixed arm B (bf16+bf16):    bf16 operands, bf16 accumulation

and records a micro-timing table (>=3 shapes x 2 precisions) to a results
JSON.  Error bounds are hardcoded in the companion test; this module only
measures and reports.

Hardware is referred to generically ("the CPU runner"); no site-specific
identifiers are stored here.
"""

from __future__ import annotations

import json
import time
from typing import Any

import torch

__all__ = [
    "D3Q19_DIM",
    "build_collision_matrix",
    "build_population",
    "gemm_fp64",
    "gemm_bf16_fp64acc",
    "gemm_bf16_bf16acc",
    "rel_inf_error",
    "equivalence_report",
    "micro_timing",
    "run_all",
]

# D3Q19: 19 populations, 19x19 collision matrix.
D3Q19_DIM = 19

# Fixed seed so the evidence is reproducible.
_SEED = 20261230

# Shapes for the micro-timing table: N = number of lattice nodes (columns).
_TIMING_SHAPES = (1024, 4096, 16384)
# Precisions for the micro-timing table.
_TIMING_PRECS = ("fp64", "bf16_fp64acc")
# Timing repetitions (warmup + measured).
_WARMUP = 3
_REPS = 15


def build_collision_matrix(dim: int = D3Q19_DIM, seed: int = _SEED) -> torch.Tensor:
    """A well-conditioned, O(1)-entry ``dim x dim`` fp64 collision matrix.

    The specific entries do not drive the bf16 error analysis (which depends
    on shape and conditioning); a fixed-seed random matrix with a diagonal
    dominance term keeps it well-conditioned and reproducible.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    off = torch.randn(dim, dim, generator=g, dtype=torch.float64) * 0.25
    m = off + torch.eye(dim, dtype=torch.float64) * 1.5
    return m


def build_population(n: int, dim: int = D3Q19_DIM, seed: int = _SEED) -> torch.Tensor:
    """A ``(dim, n)`` fp64 population tensor with O(1) entries."""
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    return torch.randn(dim, n, generator=g, dtype=torch.float64)


def gemm_fp64(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """fp64 reference: fp64 in, fp64 accumulate."""
    return torch.mm(m.to(torch.float64), f.to(torch.float64))


def gemm_bf16_fp64acc(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Mixed arm A: bf16 operands, fp64 accumulation.

    Implemented by upcasting the bf16-rounded operands to fp64 and doing the
    matmul in fp64, which is exactly "bf16 forward + fp64 accumulate" on a
    CPU runner (the products and the sum are carried in fp64).
    """
    mb = m.to(torch.bfloat16).to(torch.float64)
    fb = f.to(torch.bfloat16).to(torch.float64)
    return torch.mm(mb, fb)


def gemm_bf16_bf16acc(m: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Mixed arm B: bf16 operands, bf16 accumulation (native bf16 matmul)."""
    return torch.mm(m.to(torch.bfloat16), f.to(torch.bfloat16)).to(torch.float64)


def rel_inf_error(test: torch.Tensor, ref: torch.Tensor) -> float:
    """Robust relative error: ``||test-ref||_inf / ||ref||_inf``.

    Using the infinity norm of the reference (rather than per-element
    division) avoids blow-up on near-zero reference entries.
    """
    denom = torch.linalg.vector_norm(ref.to(torch.float64), ord=float("inf"))
    if denom == 0:
        return 0.0
    num = torch.linalg.vector_norm(
        (test.to(torch.float64) - ref.to(torch.float64)), ord=float("inf")
    )
    return float(num / denom)


def equivalence_report(n: int = 4096, dim: int = D3Q19_DIM) -> dict[str, Any]:
    """Measure the three arms on one shape and return relative errors."""
    m = build_collision_matrix(dim)
    f = build_population(n, dim)
    ref = gemm_fp64(m, f)
    a = gemm_bf16_fp64acc(m, f)
    b = gemm_bf16_bf16acc(m, f)
    return {
        "n": n,
        "dim": dim,
        "rel_inf_bf16_fp64acc": rel_inf_error(a, ref),
        "rel_inf_bf16_bf16acc": rel_inf_error(b, ref),
    }


def _time_gemm(prec: str, m: torch.Tensor, f: torch.Tensor) -> float:
    """Mean wall time (s) of one GEMM for the given precision path."""
    if prec == "fp64":
        fn = lambda: torch.mm(m.to(torch.float64), f.to(torch.float64))
    elif prec == "bf16_fp64acc":
        fn = lambda: torch.mm(
            m.to(torch.bfloat16).to(torch.float64),
            f.to(torch.bfloat16).to(torch.float64),
        )
    else:
        raise ValueError(prec)
    for _ in range(_WARMUP):
        fn()
    t0 = time.perf_counter()
    for _ in range(_REPS):
        fn()
    dt = (time.perf_counter() - t0) / _REPS
    return dt


def micro_timing(
    shapes=_TIMING_SHAPES,
    precs=_TIMING_PRECS,
    dim: int = D3Q19_DIM,
) -> list[dict[str, Any]]:
    """Micro-timing table: one row per (shape, precision)."""
    rows: list[dict[str, Any]] = []
    for n in shapes:
        m = build_collision_matrix(dim)
        f = build_population(n, dim)
        for prec in precs:
            t = _time_gemm(prec, m, f)
            flops = 2.0 * dim * dim * n
            rows.append(
                {
                    "n": n,
                    "dim": dim,
                    "precision": prec,
                    "mean_s": t,
                    "gflops": flops / t / 1e9 if t > 0 else float("inf"),
                }
            )
    return rows


def run_all(out_path: str | None = None) -> dict[str, Any]:
    """Run equivalence + micro-timing and optionally write a results JSON."""
    report: dict[str, Any] = {
        "task_key": "theme-siteadapt-1230-0141-74",
        "torch_version": torch.__version__,
        "device": "cpu",
        "equivalence": [equivalence_report(n) for n in (1024, 4096)],
        "micro_timing": micro_timing(),
    }
    if out_path:
        with open(out_path, "w") as fh:
            json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else None
    res = run_all(out)
    print(json.dumps(res, indent=2))
