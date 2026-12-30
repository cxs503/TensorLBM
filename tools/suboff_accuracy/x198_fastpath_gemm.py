"""X198: Fast-path GEMM equivalence test and micro-benchmark.

Wraps the canonical gemm_step._mm path and compares it against a
direct torch.mm path.  Container micro-benchmark (L=20, 50 steps)
verifies bitwise/≤1e-6 equivalence and reports timing.

No existing files are modified.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pytest
import torch

from tensorlbm.gemm_step import (
    GemmKernels,
    build_mats,
    collide_gemm,
    equilibrium_plane,
    stream_into,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _init_field(nz: int, ny: int, nx: int, u_in: float, rho0: float) -> torch.Tensor:
    """Uniform equilibrium initial field (float64 for strict equivalence)."""
    f0 = equilibrium_plane(rho0, u_in, 0.0, 0.0, dtype=torch.float64, device="cpu")
    return f0.expand(19, nz, ny, nx).clone()


def _run_steps(f_can, f_fast, tau, P, M, steps):
    for _ in range(steps):
        f_can = run_canonical_step(f_can, tau, P, M)
        f_fast = run_fastpath_gemm_step(f_fast, tau, P, M)
    return f_can, f_fast


def run_canonical_step(f: torch.Tensor, tau: float, P: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """One step via gemm_step.collide_gemm + stream_into (periodic)."""
    f_col = collide_gemm(f, P, M)
    stream_into(f, f_col)
    return f


def run_fastpath_gemm_step(f: torch.Tensor, tau: float, P: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """One step explicitly using torch.mm for collision products (fastpath)."""
    rhoJ = torch.mm(P, f.view(19, -1))
    rho, J = rhoJ[0], rhoJ[1:4]
    K = torch.empty((6, rho.shape[0]), dtype=torch.float64, device=f.device)
    idx = 0
    for i in range(3):
        for j in range(i, 3):
            K[idx] = J[i] * J[j] / rho
            idx += 1
    F = torch.cat([f.view(19, -1), rho.unsqueeze(0), J, K], dim=0)
    f_col = torch.mm(M, F)
    f_col = f_col.view(19, f.shape[1], f.shape[2], f.shape[3])
    stream_into(f, f_col)
    return f


def micro_benchmark(L: float = 20.0, steps: int = 50, u_in: float = 0.06, rho0: float = 1.0, Re: float = 1000.0) -> dict:
    """Run canonical vs fastpath_gemm for L, steps steps. Returns comparison dict."""
    from tensorlbm.suboff_fast_cpu import SuboffGrid

    grid = SuboffGrid.big(L)
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    tau = 0.5 + 3.0 * u_in * L / Re

    f_can = _init_field(nz, ny, nx, u_in, rho0)
    f_fast = f_can.clone()

    P_np, M_np = build_mats(tau, dtype=np.float64)
    P_t = torch.from_numpy(P_np).to(dtype=torch.float64, device="cpu")
    M_t = torch.from_numpy(M_np).to(dtype=torch.float64, device="cpu")

    # Warmup
    f_can, f_fast = _run_steps(f_can, f_fast, tau, P_t, M_t, 5)

    t0 = time.perf_counter()
    f_can, f_fast = _run_steps(f_can, f_fast, tau, P_t, M_t, steps)
    t1 = time.perf_counter()

    diff = (f_can - f_fast).abs()
    max_rel = (diff / (f_can.abs() + 1e-15)).max().item()
    max_abs = diff.max().item()

    return {
        "L": L, "steps": steps, "tau": tau,
        "max_abs_diff": max_abs, "max_rel_diff": max_rel,
        "wall_s": t1 - t0,
        "pass": max_rel <= 1e-6,
    }


# --------------------------------------------------------------------------- #
# pytest tests
# --------------------------------------------------------------------------- #
@pytest.fixture
def kernels():
    from tensorlbm.suboff_fast_cpu import SuboffGrid
    grid = SuboffGrid.big(20.0)
    tau = 0.5 + 3.0 * 0.06 * 20.0 / 1000.0
    P_np, M_np = build_mats(tau, dtype=np.float64)
    P_t = torch.from_numpy(P_np).to(dtype=torch.float64, device="cpu")
    M_t = torch.from_numpy(M_np).to(dtype=torch.float64, device="cpu")
    return P_t, M_t, grid.nz, grid.ny, grid.nx


def test_equivalence_50_steps(kernels):
    P, M, nz, ny, nx = kernels
    f_can = _init_field(nz, ny, nx, 0.06, 1.0)
    f_fast = f_can.clone()
    f_can, f_fast = _run_steps(f_can, f_fast, 0.5036, P, M, 50)
    diff = (f_can - f_fast).abs()
    max_rel = (diff / (f_can.abs() + 1e-15)).max().item()
    assert max_rel <= 1e-6, f"max_rel_diff {max_rel} > 1e-6"


def test_equivalence_200_steps(kernels):
    P, M, nz, ny, nx = kernels
    f_can = _init_field(nz, ny, nx, 0.06, 1.0)
    f_fast = f_can.clone()
    f_can, f_fast = _run_steps(f_can, f_fast, 0.5036, P, M, 200)
    diff = (f_can - f_fast).abs()
    max_rel = (diff / (f_can.abs() + 1e-15)).max().item()
    assert max_rel <= 1e-6, f"max_rel_diff {max_rel} > 1e-6"


def test_timing_positive(kernels):
    P, M, nz, ny, nx = kernels
    f_can = _init_field(nz, ny, nx, 0.06, 1.0)
    f_fast = f_can.clone()
    t0 = time.perf_counter()
    f_can, f_fast = _run_steps(f_can, f_fast, 0.5036, P, M, 50)
    dt = time.perf_counter() - t0
    assert dt > 0.0, "Timing should be positive"


def test_field_shape_preserved(kernels):
    P, M, nz, ny, nx = kernels
    f = _init_field(nz, ny, nx, 0.06, 1.0)
    f_out = run_canonical_step(f, 0.5036, P, M)
    assert f_out.shape == f.shape


def test_fastpath_shape_preserved(kernels):
    P, M, nz, ny, nx = kernels
    f = _init_field(nz, ny, nx, 0.06, 1.0)
    f_out = run_fastpath_gemm_step(f, 0.5036, P, M)
    assert f_out.shape == f.shape


def test_micro_benchmark_pass():
    res = micro_benchmark(L=20.0, steps=50)
    assert res["pass"], f"Benchmark failed: {res}"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="X198 Fast-path GEMM equivalence test")
    parser.add_argument("--L", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--check", action="store_true", help="Exit 0 if pass, 1 if fail")
    args = parser.parse_args()

    res = micro_benchmark(args.L, args.steps)
    print(json.dumps(res, indent=2))
    if args.check:
        exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
