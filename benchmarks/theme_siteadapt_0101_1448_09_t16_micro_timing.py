"""T16: Micro timing benchmark for SME F64 GEMM dispatch in gemm_step._mm_out.

Runs _mm_out with torch and SME backends on D3Q19 collision GEMM shapes,
measures per-call wall time, and outputs results as JSON.

Scenario: infra-for:suboff
Serves: pending-card — SUBOFF 主锚 C_T 相对实验偏差
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorlbm.gemm_step import _mm_out, build_mats


def benchmark_mm_out(P_t, f, rhoJ, M_t, F_packed, fpost, n_repeats=100, env_vars=None):
    """Run _mm_out for both collision GEMMs and return timing results."""
    results = {}

    for backend_name, env in env_vars.items():
        for k, v in env.items():
            os.environ[k] = v

        # Warmup
        for _ in range(5):
            _mm_out(P_t, f, rhoJ, mode="float64")
            _mm_out(M_t, F_packed, fpost, mode="float64")

        # Benchmark P @ f
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        for _ in range(n_repeats):
            _mm_out(P_t, f, rhoJ, mode="float64")
        p_time = (time.perf_counter() - start) / n_repeats

        # Benchmark M @ F
        start = time.perf_counter()
        for _ in range(n_repeats):
            _mm_out(M_t, F_packed, fpost, mode="float64")
        m_time = (time.perf_counter() - start) / n_repeats

        results[backend_name] = {
            "p_mm_us": round(p_time * 1e6, 2),
            "m_mm_us": round(m_time * 1e6, 2),
            "total_us": round((p_time + m_time) * 1e6, 2),
        }

    # Clean up env
    for k in env_vars.get("sme", {}):
        os.environ.pop(k, None)

    return results


def main():
    """Run the micro timing benchmark."""
    # Create test matrices matching D3Q19 collision shapes
    tau = 1.0 / 3.0 + 1.0  # tau = 1.333...
    P, M = build_mats(tau, dtype=np.float64)
    P_t = torch.from_numpy(P)  # (4, 19)
    M_t = torch.from_numpy(M)  # (19, 29)

    # Create test tensors
    n_cells = 1000
    f = torch.randn(19, n_cells, dtype=torch.float64)
    rhoJ = torch.empty(4, n_cells, dtype=torch.float64)
    F_packed = torch.empty(29, n_cells, dtype=torch.float64)
    F_packed[:19] = f
    fpost = torch.empty(19, n_cells, dtype=torch.float64)

    # Run benchmarks
    env_vars = {
        "torch": {"TENSORLBM_SME_F64_GEMM": "0"},
        "sme": {"TENSORLBM_SME_F64_GEMM": "1"},
    }

    results = benchmark_mm_out(P_t, f, rhoJ, M_t, F_packed, fpost, n_repeats=100, env_vars=env_vars)

    # Add metadata
    output = {
        "task": "T16 micro timing",
        "scenario": "infra-for:suboff",
        "lattice": "D3Q19",
        "n_cells": n_cells,
        "n_repeats": 100,
        "torch": results["torch"],
        "sme": results["sme"],
        "sme_available": os.environ.get("TENSORLBM_SME_F64_GEMM", "0") == "1",
    }

    # Print results
    print(json.dumps(output, indent=2))

    # Write to file
    output_path = (
        Path(__file__).resolve().parent / "theme_siteadapt_0101_1448_09_t16_timing_results.json"
    )
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults written to {output_path}")


if __name__ == "__main__":
    main()
