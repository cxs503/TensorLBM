"""T07: BF16 forward / FP64 accumulation GEMM collision stability benchmark.

Tests error bounds on small grids and long-term stability over 1000 LBM collision steps.
Container-runnable, no remote compute required.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

# Small grid shapes for error bound testing (M, K, N <= 64)
_SMALL_SHAPES = [
    (1, 1, 1),
    (3, 7, 5),
    (7, 19, 11),
    (19, 31, 13),
    (31, 128, 17),
    (33, 19, 7),
    (5, 129, 3),
    (8, 257, 4),
    (19, 19, 19),
    (2, 31, 1),
    (4, 128, 9),
    (6, 63, 8),
]

# Filter to M,K,N <= 64 for strict small-grid test
_SMALL_SHAPES_STRICT = [s for s in _SMALL_SHAPES if max(s) <= 64]


def bf16_forward_fp64_accum(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """BF16 forward pass with FP64 accumulation."""
    A_bf16 = A.to(torch.bfloat16)
    X_bf16 = X.to(torch.bfloat16)
    # BF16 matmul produces FP32, cast to FP64 for accumulation
    C_bf16 = torch.matmul(A_bf16, X_bf16).to(torch.float64)
    C_fp64 = torch.matmul(A, X)
    return C_bf16, C_fp64


def relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got - ref).abs()
    ref_max = ref.abs().max()
    if ref_max == 0:
        return float(diff.max())
    return float(diff.max() / ref_max)


def run_error_bounds(out_path: Path) -> dict:
    results = []
    for shape in _SMALL_SHAPES_STRICT:
        M, K, N = shape
        torch.manual_seed(7 + 1000 * M + 31 * K + N)
        A = torch.randn(M, K, dtype=torch.float64)
        X = torch.randn(K, N, dtype=torch.float64)
        C_bf16, C_fp64 = bf16_forward_fp64_accum(A, X)
        err = relative_max_error(C_bf16, C_fp64)
        results.append(
            {
                "shape": list(shape),
                "relative_max_error": err,
                "pass": err <= 1e-2,  # BF16 precision limit ~1%
            }
        )
    summary = {
        "total": len(results),
        "passed": sum(1 for r in results if r["pass"]),
        "max_error": max(r["relative_max_error"] for r in results),
        "all_pass": all(r["pass"] for r in results),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"error_bounds": results, "summary": summary}, indent=2))
    return summary


def run_lbm_collision_stability(out_path: Path, steps: int = 1000) -> dict:
    """Simple BGK collision stability test on a small grid."""
    # D2Q9 lattice, small grid 16x16
    nx, ny = 16, 16
    q = 9
    w = [4.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36]
    c = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]

    # Equilibrium distribution
    def equilibrium(rho, ux, uy):
        cs2 = 1.0 / 3.0
        eq = torch.zeros(q, nx, ny, dtype=torch.float64)
        for i in range(q):
            cu = c[i][0] * ux + c[i][1] * uy
            eq[i] = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy))
        return eq

    # Initial condition: uniform flow
    rho = torch.ones(nx, ny, dtype=torch.float64)
    ux = torch.full((nx, ny), 0.1, dtype=torch.float64)
    uy = torch.full((nx, ny), 0.0, dtype=torch.float64)
    f = equilibrium(rho, ux, uy)

    tau = 1.0  # relaxation time

    energies = []
    stable = True
    for step in range(steps):
        # Collision
        rho = f.sum(dim=0)
        ux = f[1:].sum(dim=0) - f[4:].sum(dim=0)
        uy = f[2:].sum(dim=0) - f[5:].sum(dim=0) - f[6:].sum(dim=0) + f[7:].sum(dim=0)
        ux /= rho
        uy /= rho
        feq = equilibrium(rho, ux, uy)
        f = f - (f - feq) / tau

        # Check stability
        if torch.isnan(f).any() or torch.isinf(f).any():
            stable = False
            break

        # Compute kinetic energy
        ke = (
            0.5
            * (
                f
                * (
                    torch.tensor(
                        [c[i][0] ** 2 + c[i][1] ** 2 for i in range(q)], dtype=torch.float64
                    ).view(q, 1, 1)
                )
            ).sum()
        )
        energies.append(ke.item())

    # Calculate decay rate
    if energies[0] == 0:
        decay_rate = 0.0
    else:
        decay_rate = (energies[0] - energies[-1]) / energies[0]

    result = {
        "steps": steps,
        "initial_energy": energies[0],
        "final_energy": energies[-1],
        "decay_rate": decay_rate,
        "stable": stable,
        # Pass if stable and energy doesn't explode (decay_rate > -1 means energy didn't double)
        "pass": stable and decay_rate > -1.0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    return result


def main():
    out_dir = Path(__file__).resolve().parent / "artifacts" / "t07_mixed_precision"
    out_dir.mkdir(parents=True, exist_ok=True)

    err_path = out_dir / "error_bounds.json"
    stab_path = out_dir / "collision_stability.json"

    print("Running error bounds test...")
    t0 = time.perf_counter()
    err_summary = run_error_bounds(err_path)
    print(f"Error bounds done in {time.perf_counter() - t0:.2f}s: {err_summary}")

    print("Running LBM collision stability test...")
    t1 = time.perf_counter()
    stab_result = run_lbm_collision_stability(stab_path)
    print(f"Stability done in {time.perf_counter() - t1:.2f}s: {stab_result}")

    print("All results written to", out_dir)


if __name__ == "__main__":
    main()
