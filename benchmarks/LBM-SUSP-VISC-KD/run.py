#!/usr/bin/env python3
"""Benchmark runner for LBM-SUSP-VISC-KD: suspension effective viscosity.

Usage:
    python run.py --phi 0.10 --seed 1 --r 5.0 --steps 1400
    python run.py --all  # run all phi/seed combinations from case.json
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tensorlbm.ice_suspension_rheology.couette import ShearCell, ShearCellConfig
from tensorlbm.ice_suspension_rheology.shapes import place_particles, measure_effective_fraction


def krieger_dougherty(phi, phi_m=0.63, intrinsic_viscosity=2.5):
    """Krieger-Dougherty equation: eta_r = (1 - phi/phi_m)^(-[eta]*phi_m)."""
    if phi >= phi_m:
        return float('inf')
    return (1.0 - phi / phi_m) ** (-intrinsic_viscosity * phi_m)


def einstein_dilute(phi, intrinsic_viscosity=2.5):
    """Einstein dilute limit: eta_r = 1 + [eta]*phi."""
    return 1.0 + intrinsic_viscosity * phi


def run_single(phi, seed, radius, n_steps, u_wall=0.02, nu=0.1, nx=48, ny=48, nz=57, wall_margin=7, sample_every=25, pure_cfg=None):
    """Run a single simulation point and return eta_r.
    
    If pure_cfg is provided, reuse the pure fluid results from it.
    """
    print(f"  phi={phi:.4f}, seed={seed}, r={radius}, steps={n_steps}")
    
    # Generate particles
    particles = place_particles(
        nx=nx, ny=ny, nz=nz,
        phi_target=phi,
        radius=radius,
        shape="sphere",
        seed=seed,
        wall_margin=wall_margin,
        min_gap=1.0,
        max_attempts=200000
    )
    
    achieved_phi = measure_effective_fraction(particles)
    print(f"    Achieved phi (discrete): {achieved_phi:.6f}, n_particles={len(particles)}")
    
    # Create shear cell with particles
    cfg = ShearCellConfig(
        nx=nx, ny=ny, nz=nz,
        nu=nu,
        u_wall=u_wall,
        dtype="float32",
        device="cpu",
        force_variant="mem_sum"
    )
    
    cell = ShearCell(cfg, particles=particles, wall_band=4)
    
    # Run suspension
    print("    Running suspension...")
    susp_results = cell.run(n_steps=n_steps, n_warmup=100, sample_every=sample_every)
    tau_susp = susp_results['tau_corrected']
    gdot_susp = susp_results['gamma_dot_measured']
    r2_susp = susp_results['profile_r2']
    
    print(f"    Susp: tau_corrected={tau_susp:.6f}, gdot={gdot_susp:.6f}, R²={r2_susp:.6f}")
    
    # Use provided pure results or run new pure fluid
    if pure_cfg is not None:
        tau_pure = pure_cfg['tau_corrected']
        gdot_pure = pure_cfg['gamma_dot_measured']
        r2_pure = pure_cfg['profile_r2']
        print(f"    Pure (reused): tau_corrected={tau_pure:.6f}, gdot={gdot_pure:.6f}, R²={r2_pure:.6f}")
    else:
        # Run pure fluid
        print("    Running pure fluid control...")
        pure_cell = ShearCell(cfg, particles=[], wall_band=4)
        pure_results = pure_cell.run(n_steps=n_steps, n_warmup=100, sample_every=sample_every)
        tau_pure = pure_results['tau_corrected']
        gdot_pure = pure_results['gamma_dot_measured']
        r2_pure = pure_results['profile_r2']
        print(f"    Pure: tau_corrected={tau_pure:.6f}, gdot={gdot_pure:.6f}, R²={r2_pure:.6f}")
    
    # Compute relative viscosity
    if tau_pure == 0 or gdot_pure == 0 or np.isnan(tau_pure) or np.isnan(gdot_pure):
        print("    ERROR: Pure fluid stress or shear rate is zero or NaN!")
        return None
    
    eta_r = (tau_susp / tau_pure) * (gdot_pure / gdot_susp)
    
    # Haberman-Sayre correction (optional, for confined geometries)
    K_HS = 1.0  # placeholder
    
    return {
        'phi_target': phi,
        'phi_achieved': achieved_phi,
        'seed': seed,
        'radius': radius,
        'n_steps': n_steps,
        'tau_pure': tau_pure,
        'tau_susp': tau_susp,
        'gdot_pure': gdot_pure,
        'gdot_susp': gdot_susp,
        'r2_pure': r2_pure,
        'r2_susp': r2_susp,
        'eta_r': eta_r,
        'eta_r_uncorrected': eta_r,
        'K_HS': K_HS,
        'eta_r_corrected': eta_r / K_HS if K_HS != 0 else eta_r,
        'n_particles': len(particles),
        'tau_corrected_pure': tau_pure,
        'tau_corrected_susp': tau_susp
    }


def main():
    parser = argparse.ArgumentParser(description="LBM-SUSP-VISC-KD benchmark runner")
    parser.add_argument('--phi', type=float, default=None, help='Volume fraction')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--r', type=float, default=5.0, help='Particle radius')
    parser.add_argument('--steps', type=int, default=1400, help='Number of LBM steps')
    parser.add_argument('--all', action='store_true', help='Run all phi/seed combinations')
    parser.add_argument('--output', type=str, default=None, help='Output JSON file')
    parser.add_argument('--case', type=str, default=None, help='Case JSON file')
    parser.add_argument('--pure-results', type=str, default=None, help='Pure fluid results JSON')
    parser.add_argument('--grid', type=str, default='48,48,57', help='Grid size (nx,ny,nz)')
    
    args = parser.parse_args()
    
    # Load case config
    case_path = args.case or str(Path(__file__).parent / "case.json")
    with open(case_path) as f:
        case = json.load(f)
    
    params = case['params']
    ref = case['ref']
    tolerance = case['tolerance']
    
    # Parse grid size
    nx, ny, nz = map(int, args.grid.split(','))
    
    results = []
    pure_cfg = None
    
    # Load pure fluid results if provided
    if args.pure_results:
        with open(args.pure_results) as f:
            pure_data = json.load(f)
            if isinstance(pure_data, list):
                pure_cfg = pure_data[0] if pure_data else None
            else:
                pure_cfg = pure_data
    
    if args.all:
        # Run all combinations
        phi_list = params['dilute_phi'] + params['dense_phi']
        seeds = params['seeds']
        radii = params['radii']
        
        for phi in phi_list:
            for seed in seeds:
                for r in radii:
                    print(f"\n=== phi={phi}, seed={seed}, r={r} ===")
                    res = run_single(
                        phi=phi,
                        seed=seed,
                        radius=r,
                        n_steps=args.steps if args.steps else params['n_steps'],
                        u_wall=params['u_wall'],
                        nu=params['nu'],
                        nx=nx,
                        ny=ny,
                        nz=nz,
                        wall_margin=params['wall_margin'],
                        sample_every=params['sample_every'],
                        pure_cfg=pure_cfg
                    )
                    if res:
                        results.append(res)
    else:
        # Run single point
        if args.phi is None:
            print("Error: --phi is required when not using --all")
            sys.exit(1)
        
        res = run_single(
            phi=args.phi,
            seed=args.seed,
            radius=args.r,
            n_steps=args.steps,
            u_wall=params['u_wall'],
            nu=params['nu'],
            nx=nx,
            ny=ny,
            nz=nz,
            wall_margin=params['wall_margin'],
            sample_every=params['sample_every'],
            pure_cfg=pure_cfg
        )
        if res:
            results.append(res)
    
    # Save results
    output_path = args.output or str(Path(__file__).parent / "results.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    print(f"Total points: {len(results)}")
    
    # Print summary
    for res in results:
        print(f"  phi={res['phi_achieved']:.4f}, eta_r={res['eta_r']:.4f}, R²={res['r2_susp']:.4f}")
    
    return results


if __name__ == '__main__':
    main()
