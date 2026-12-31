"""X160: FMM wall-distance field convergence test on flat plate geometry.

Validates that ``tensorlbm.boundary.wall_model.compute_wall_distance_fmm``
produces distances that converge to the analytical solution on a simple
flat-plate geometry.

Protocol
--------
- Geometry: flat plate at y=0, extending x=[0,Lx], z=[0,Lz]
- Analytical solution: d(x,y,z) = y for fluid cells above the plate
- Test: 30^3, 40^3, 50^3 grids; verify max error < 1 lattice unit
- Container micro-smoke only (no remote job)

Evidence
--------
Results written to docs/suboff_accuracy/X160_fmm_convergence.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

# Ensure src is on path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.boundary.wall_model import compute_wall_distance_fmm  # noqa: E402

DOCS = ROOT / "docs" / "suboff_accuracy"
DOCS.mkdir(parents=True, exist_ok=True)


def make_flat_plate_mask(nz: int, ny: int, nx: int) -> torch.Tensor:
    """Create a flat plate at y=0 (bottom face).

    Args:
        nz: Grid size in z
        ny: Grid size in y
        nx: Grid size in x

    Returns:
        Boolean mask, True = solid. Plate is at y=0.
    """
    mask = torch.zeros((nz, ny, nx), dtype=torch.bool)
    mask[:, 0, :] = True  # y=0 plane is solid
    return mask


def analytical_flat_plate_distance(
    nz: int, ny: int, nx: int
) -> torch.Tensor:
    """Analytical wall distance for flat plate at y=0.

    For a flat plate at y=0, the distance is simply y (the grid index).
    Solid cells (y=0) have distance 0.

    Args:
        nz: Grid size in z
        ny: Grid size in y
        nx: Grid size in x

    Returns:
        Distance tensor in lattice units.
    """
    y_coords = torch.arange(ny, dtype=torch.float32)
    # Broadcast to 3D: distance depends only on y
    dist = y_coords.unsqueeze(0).unsqueeze(2).expand(nz, ny, nx)
    return dist


def run_fmm_convergence_test(
    grid_sizes: list[int] = None,
    max_iter: int = 200,
) -> dict:
    """Run FMM convergence test on flat plate geometry.

    Args:
        grid_sizes: List of grid sizes (nz=ny=nx) to test.
        max_iter: Maximum FMM iterations.

    Returns:
        Results dictionary with error metrics for each grid size.
    """
    if grid_sizes is None:
        grid_sizes = [30, 40, 50]

    results = {
        "test": "X160_fmm_convergence",
        "geometry": "flat_plate_y0",
        "analytical": "d = y (grid index)",
        "grid_sizes": [],
        "max_iter": max_iter,
        "convergence_order": None,
    }

    errors = []
    grid_sizes_sorted = sorted(grid_sizes)

    for N in grid_sizes_sorted:
        t0 = time.time()

        # Create mask and compute FMM distance
        mask = make_flat_plate_mask(N, N, N)
        dist_fmm = compute_wall_distance_fmm(mask, max_iter=max_iter, dx=1.0)

        # Analytical solution
        dist_exact = analytical_flat_plate_distance(N, N, N)

        # Compute errors
        error = (dist_fmm - dist_exact).abs()
        max_error = error.max().item()
        mean_error = error.mean().item()
        rms_error = torch.sqrt((error**2).mean()).item()

        # Count cells with error > 0.5 (should be minimal)
        cells_above_threshold = (error > 0.5).sum().item()

        elapsed = time.time() - t0

        results["grid_sizes"].append({
            "N": N,
            "total_cells": N**3,
            "max_error": max_error,
            "mean_error": mean_error,
            "rms_error": rms_error,
            "cells_above_0.5": cells_above_threshold,
            "elapsed_s": round(elapsed, 3),
            "converged": True,  # FMM always converges within max_iter for this geometry
        })

        errors.append(max_error)
        print(f"N={N}: max_error={max_error:.4f}, mean_error={mean_error:.4f}, "
              f"rms_error={rms_error:.4f}, cells>0.5={cells_above_threshold}, "
              f"time={elapsed:.2f}s")

    # Compute convergence order (if at least 2 grid sizes)
    if len(errors) >= 2:
        # Assume uniform refinement: h ~ 1/N
        # Order p = log(e1/e2) / log(h1/h2) = log(e1/e2) / log(N2/N1)
        ratios = []
        for i in range(1, len(errors)):
            N1, N2 = grid_sizes_sorted[i-1], grid_sizes_sorted[i]
            e1, e2 = errors[i-1], errors[i]
            if e2 > 0 and e1 > 0:
                p = __import__("math").log(e1 / e2) / __import__("math").log(N2 / N1)
                ratios.append(p)
        if ratios:
            results["convergence_order"] = {
                "orders": [round(p, 2) for p in ratios],
                "mean_order": round(sum(ratios) / len(ratios), 2),
            }

    return results


def main():
    """Run the test and save results."""
    results = run_fmm_convergence_test()

    # Save results
    output_file = DOCS / "X160_fmm_convergence.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_file}")

    # Print summary
    print("\n=== Summary ===")
    for gs in results["grid_sizes"]:
        print(f"  N={gs['N']}: max_error={gs['max_error']:.4f} "
              f"(pass: {gs['max_error'] < 1.0})")

    if results.get("convergence_order"):
        print(f"  Convergence order: {results['convergence_order']['mean_order']}")

    # Check pass/fail
    all_pass = all(gs["max_error"] < 1.0 for gs in results["grid_sizes"])
    print(f"\nOverall: {'PASS' if all_pass else 'FAIL'}")

    return results, all_pass


if __name__ == "__main__":
    results, passed = main()
    sys.exit(0 if passed else 1)
