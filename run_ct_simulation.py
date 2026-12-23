"""
CT Voxel Pore-Scale Simulation Runner for TensorLBM.

This script runs LBM pore-scale simulations on CT-like synthetic geometries,
validates permeability against analytical/experimental benchmarks, and performs
grid convergence analysis.

Usage:
    python run_ct_simulation.py [--geometry ct_like|tube|sphere_pack] [--resolution 64]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from tensorlbm.pore_scale_flow import (
    make_ct_like_rock_3d,
    make_cylindrical_tube_3d,
    make_sphere_pack_3d,
    run_pore_flow_3d,
    PoreFlowConfig3D,
    compute_permeability,
    compute_porosity,
    compute_specific_surface,
    analytical_tube_permeability,
    kozeny_carman_permeability,
)


def run_simulation(
    geometry: str = "ct_like",
    resolution: int = 64,
    n_steps: int = 5000,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    """Run a single pore-scale simulation."""
    nz = ny = nx = resolution

    if geometry == "ct_like":
        solid = make_ct_like_rock_3d(
            nz, ny, nx, base_porosity=0.25, heterogeneity=0.1, seed=seed, device=device,
        )
        config = PoreFlowConfig3D(
            nz=nz, ny=ny, nx=nx, geometry="ct_like",
            base_porosity=0.25, heterogeneity=0.1,
            n_steps=n_steps, seed=seed, device=device,
        )
    elif geometry == "tube":
        radius = resolution / 4.0
        solid = make_cylindrical_tube_3d(nz, ny, nx, radius, device=device)
        config = PoreFlowConfig3D(
            nz=nz, ny=ny, nx=nx, geometry="tube", radius=radius,
            n_steps=n_steps, seed=seed, device=device,
        )
    elif geometry == "sphere_pack":
        solid = make_sphere_pack_3d(
            nz, ny, nx, n_spheres=10, r_min=2.0, r_max=4.0, seed=seed, device=device,
        )
        config = PoreFlowConfig3D(
            nz=nz, ny=ny, nx=nx, geometry="sphere_pack",
            n_spheres=10, r_min=2.0, r_max=4.0,
            n_steps=n_steps, seed=seed, device=device,
        )
    else:
        raise ValueError(f"Unknown geometry: {geometry}")

    result = run_pore_flow_3d(config)
    result["geometry"] = geometry
    result["resolution"] = resolution
    result["solid"] = solid.cpu().numpy()
    result["uz"] = result["uz"].cpu().numpy()
    result["rho"] = result["rho"].cpu().numpy()
    
    return result


def grid_convergence_study(
    geometry: str = "ct_like",
    resolutions: list[int] = None,
    n_steps: int = 5000,
    seed: int = 42,
    device: str = "cpu",
) -> list[dict]:
    """Run simulations at multiple resolutions for grid convergence."""
    if resolutions is None:
        resolutions = [32, 48, 64]
    
    results = []
    for res in resolutions:
        print(f"Running simulation at resolution {res}x{res}x{res}...")
        result = run_simulation(
            geometry=geometry, resolution=res, n_steps=n_steps, seed=seed, device=device,
        )
        results.append(result)
        print(f"  Permeability: {result['permeability']:.6e}")
        print(f"  Porosity: {result['porosity']:.4f}")
    
    return results


def plot_results(results: list[dict], geometry: str, output_dir: str = "artifacts"):
    """Plot simulation results."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: Velocity field (mid-plane)
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    
    for i, res in enumerate(results):
        uz = res["uz"]
        nz, ny, nx = uz.shape
        mid_z = uz[nz // 2, :, :]
        
        im = axes[i].imshow(mid_z, cmap="viridis", origin="lower", aspect="equal")
        axes[i].set_title(f"Resolution {res['resolution']}")
        axes[i].set_xlabel("x")
        axes[i].set_ylabel("y")
        plt.colorbar(im, ax=axes[i])
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/velocity_field.png", dpi=150)
    plt.close()
    
    # Plot 2: Permeability vs Resolution
    fig, ax = plt.subplots(figsize=(6, 4))
    resolutions = [r["resolution"] for r in results]
    permeabilities = [r["permeability"] for r in results]
    
    ax.plot(resolutions, permeabilities, "o-", linewidth=2, markersize=8)
    ax.set_xlabel("Resolution (voxels)")
    ax.set_ylabel("Permeability (lattice units)")
    ax.set_title(f"Grid Convergence: {geometry}")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/grid_convergence.png", dpi=150)
    plt.close()
    
    # Plot 3: Porosity vs Resolution
    fig, ax = plt.subplots(figsize=(6, 4))
    porosities = [r["porosity"] for r in results]
    
    ax.plot(resolutions, porosities, "s-", linewidth=2, markersize=8, color="orange")
    ax.set_xlabel("Resolution (voxels)")
    ax.set_ylabel("Porosity")
    ax.set_title(f"Porosity vs Resolution: {geometry}")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/porosity_convergence.png", dpi=150)
    plt.close()


def save_results(results: list[dict], geometry: str, output_dir: str = "artifacts"):
    """Save results to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    
    data = {
        "geometry": geometry,
        "simulations": []
    }
    
    for res in results:
        sim_data = {
            "resolution": res["resolution"],
            "permeability": res["permeability"],
            "porosity": res["porosity"],
            "specific_surface": res.get("specific_surface", None),
            "avg_velocity": res["avg_velocity"],
            "mass_drift": res["mass_drift"],
            "pore_reynolds": res.get("pore_reynolds", None),
        }
        
        # Add analytical comparison if available
        if res["geometry"] == "tube":
            radius = res["config"].radius
            k_analytical = analytical_tube_permeability(radius)
            sim_data["analytical_permeability"] = k_analytical
            sim_data["relative_error"] = abs(res["permeability"] - k_analytical) / k_analytical
        elif res["geometry"] == "ct_like":
            # For CT-like, we use Kozeny-Carman as a reference
            porosity = res["porosity"]
            specific_surface = res.get("specific_surface", 0.0)
            if specific_surface > 0:
                k_kc = kozeny_carman_permeability(porosity, specific_surface)
                sim_data["kozeny_carman_permeability"] = k_kc
                sim_data["relative_error_kc"] = abs(res["permeability"] - k_kc) / k_kc if k_kc > 0 else None
        
        data["simulations"].append(sim_data)
    
    with open(f"{output_dir}/results.json", "w") as f:
        json.dump(data, f, indent=2)
    
    return data


def main():
    parser = argparse.ArgumentParser(description="CT Voxel Pore-Scale Simulation")
    parser.add_argument("--geometry", type=str, default="ct_like", choices=["ct_like", "tube", "sphere_pack"])
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()
    
    print(f"Running CT Voxel Pore-Scale Simulation")
    print(f"Geometry: {args.geometry}")
    print(f"Resolution: {args.resolution}")
    print(f"Device: {args.device}")
    
    # Run grid convergence study
    resolutions = [args.resolution // 2, args.resolution, args.resolution * 2]
    resolutions = [r for r in resolutions if r >= 16]  # Minimum resolution
    
    results = grid_convergence_study(
        geometry=args.geometry,
        resolutions=resolutions,
        n_steps=args.n_steps,
        seed=args.seed,
        device=args.device,
    )
    
    # Plot results
    plot_results(results, args.geometry, args.output_dir)
    
    # Save results
    data = save_results(results, args.geometry, args.output_dir)
    
    print(f"\nResults saved to {args.output_dir}/")
    print(f"Permeability at {args.resolution}x{args.resolution}x{args.resolution}: {results[1]['permeability']:.6e}")
    
    return data


if __name__ == "__main__":
    main()
