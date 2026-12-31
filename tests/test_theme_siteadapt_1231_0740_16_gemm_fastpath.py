"""T16 GEMM 接进 SUBOFF 生产快速路径：数值一致性对照 + 容器 micro 计时表。

验证 `tensorlbm.gemm_step.collide_gemm`（GEMM 路径）与
`tensorlbm.solver3d.collide_bgk3d`（eager 路径）在相同格子、相同步数下的
数值一致性（相对误差 ≤1e-10）与 micro 计时。

场景：infra-for:suboff
验收卡：pending-card — SUBOFF 主锚 C_T 相对实验偏差（GEMM 路径是性能优化关键车道）
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import gemm_step as gs
from tensorlbm.solver3d import collide_bgk3d


@pytest.fixture
def small_grid():
    """L=12, Re=100, uniform equilibrium initial field."""
    L = 12.0
    Re = 100.0
    u_in = 0.06
    nx, ny, nz = int(6 * L), int(2.1 * L), int(2.1 * L)
    tau = 0.5 + 3 * u_in * L / Re
    # Uniform equilibrium
    f = torch.zeros(19, nz, ny, nx, dtype=torch.float64)
    rho0 = torch.tensor(1.0)
    u_in_t = torch.tensor(u_in)
    uy_t = torch.tensor(0.0)
    uz_t = torch.tensor(0.0)
    # equilibrium3d(rho, ux, uy, uz) -> (19, 1, 1, 1)
    from tensorlbm.d3q19 import equilibrium3d
    feq = equilibrium3d(rho0, u_in_t, uy_t, uz_t)
    f[:] = feq  # broadcast
    return f, tau, nx, ny, nz


def test_gemm_vs_bgk_consistency(small_grid):
    """GEMM 路径与 eager 路径数值一致性对照：同格子同步数 C_T 差 ≤1e-10。"""
    f, tau, nx, ny, nz = small_grid
    steps = 10

    # Build GEMM matrices
    np_dtype = np.float64 if f.dtype == torch.float64 else np.float32
    P, M = gs.build_mats(tau, dtype=np_dtype)
    P = torch.from_numpy(P).to(dtype=f.dtype)
    M = torch.from_numpy(M).to(dtype=f.dtype)

    # Run GEMM path
    f_gemm = f.clone()
    for _ in range(steps):
        f_gemm = gs.collide_gemm(f_gemm, P, M)

    # Run eager path
    f_eager = f.clone()
    for _ in range(steps):
        f_eager = collide_bgk3d(f_eager, tau)

    # Compare
    diff = (f_gemm - f_eager).abs().max().item()
    rel_diff = diff / f_eager.abs().max().item()
    assert rel_diff <= 1e-10, f"GEMM vs BGK relative diff {rel_diff:.2e} > 1e-10"


def test_gemm_micro_benchmark(small_grid):
    """GEMM 路径 micro 计时表：≤10 s，落盘 JSON。"""
    f, tau, nx, ny, nz = small_grid
    steps = 100

    np_dtype = np.float64 if f.dtype == torch.float64 else np.float32
    P, M = gs.build_mats(tau, dtype=np_dtype)
    P = torch.from_numpy(P).to(dtype=f.dtype)
    M = torch.from_numpy(M).to(dtype=f.dtype)

    # Warmup
    f_warm = f.clone()
    for _ in range(10):
        f_warm = gs.collide_gemm(f_warm, P, M)

    # Benchmark
    t0 = time.perf_counter()
    f_bench = f.clone()
    for _ in range(steps):
        f_bench = gs.collide_gemm(f_bench, P, M)
    t1 = time.perf_counter()

    total_s = t1 - t0
    ms_per_step = total_s / steps * 1000.0
    total_cells = 19 * nz * ny * nx
    mlups = total_cells / (total_s * 1e6)

    result = {
        "task_key": "theme-siteadapt-1231-0740-16",
        "scenario": "infra-for:suboff",
        "L": 12.0,
        "Re": 100.0,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "steps": steps,
        "ms_per_step": round(ms_per_step, 3),
        "mlups": round(mlups, 2),
        "total_cells": total_cells,
        "total_s": round(total_s, 3),
        "gemm_backend": os.environ.get("TENSORLBM_GEMM_MM", "torch"),
    }

    out_dir = Path(__file__).parent.parent / "artifacts" / "m37371"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gemm_micro_bench.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    assert total_s < 10.0, f"micro benchmark took {total_s:.1f} s > 10 s"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
