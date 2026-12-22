#!/usr/bin/env python3
"""Run turbulent channel DNS/LES for Re_tau = 180, 395, 590.

Usage:
    python run_channel_dns.py [--re-tau 180 395 590] [--output /path/to/output]

This script:
1. Runs D3Q19 TRT channel simulations with Smagorinsky SGS model.
2. Saves results to JSON files.
3. Compares with KMM DNS data.
4. Generates validation plots.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import numpy as np

from tensorlbm.turbulence.turbulent_channel3d import (
    TurbulentChannel3DConfig,
    TurbulentChannel3D,
    log_law_u_plus,
)


def run_channel(re_tau: float, output_dir: Path, smagorinsky_cs: float = 0.05) -> dict:
    """Run a turbulent channel simulation."""
    # Grid resolution recommendations for wall-resolved LES
    # Re_tau=180: nx=128, nz=64, ny=64 (y+~1 near wall)
    # Re_tau=395: nx=256, nz=128, ny=128
    # Re_tau=590: nx=256, nz=128, ny=128
    
    if re_tau == 180:
        nx, nz, ny = 128, 64, 64
        steps, warmup = 50000, 15000
    elif re_tau == 395:
        nx, nz, ny = 256, 128, 128
        steps, warmup = 80000, 20000
    elif re_tau == 590:
        nx, nz, ny = 256, 128, 128
        steps, warmup = 100000, 25000
    else:
        raise ValueError(f"Unsupported Re_tau: {re_tau}")
    
    u_tau = 0.01  # lattice units
    
    cfg = TurbulentChannel3DConfig(
        nx=nx, nz=nz, ny=ny,
        re_tau=re_tau, u_tau=u_tau,
        steps=steps, warmup_steps=warmup,
        sample_interval=5,
        device="cpu", dtype="float32",
        smagorinsky_cs=smagorinsky_cs,
        seed=20261107,
        label=f"channel_re{int(re_tau)}",
        output=None,
    )
    
    print(f"Running Re_tau={re_tau}: nx={nx}, nz={nz}, ny={ny}, steps={steps}")
    print(f"  nu={cfg.nu:.6f}, tau_plus={cfg.tau_plus:.6f}, dy_plus={cfg.dy_plus:.4f}")
    print(f"  Smagorinsky Cs={smagorinsky_cs}")
    
    sim = TurbulentChannel3D(cfg)
    result = sim.run()
    
    # Save result
    result_path = output_dir / f"channel_re{int(re_tau)}_cs{smagorinsky_cs}.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(f"  Result saved to {result_path}")
    
    return result


def compare_with_dns(result: dict, re_tau: float, dns_dir: Path) -> dict:
    """Compare simulation result with KMM DNS data."""
    dns_path = dns_dir / f"mkm{int(re_tau)}.csv"
    if not dns_path.exists():
        print(f"  DNS file not found: {dns_path}")
        return {"status": "dns_not_found"}
    
    # Read DNS data
    dns_data = np.loadtxt(dns_path, delimiter=',', skiprows=1)
    dns_y_plus = dns_data[:, 1]
    dns_u_plus = dns_data[:, 2]
    dns_uu_plus = dns_data[:, 3]
    dns_vv_plus = dns_data[:, 4]
    dns_ww_plus = dns_data[:, 5]
    dns_uv_plus = dns_data[:, 6]
    
    # Get simulation data
    y_plus = np.array(result['wall_units']['y_plus'])
    u_plus = np.array(result['wall_units']['u_plus'])
    uu_plus = np.array(result['wall_units']['uu_plus'])
    vv_plus = np.array(result['wall_units']['vv_plus'])
    ww_plus = np.array(result['wall_units']['ww_plus'])
    uv_plus = np.array(result['wall_units']['uv_plus'])
    
    # Interpolate DNS to simulation y+ grid
    from scipy.interpolate import interp1d
    dns_u_plus_interp = interp1d(dns_y_plus, dns_u_plus, kind='linear', fill_value='extrapolate')
    dns_uu_plus_interp = interp1d(dns_y_plus, dns_uu_plus, kind='linear', fill_value='extrapolate')
    dns_vv_plus_interp = interp1d(dns_y_plus, dns_vv_plus, kind='linear', fill_value='extrapolate')
    dns_ww_plus_interp = interp1d(dns_y_plus, dns_ww_plus, kind='linear', fill_value='extrapolate')
    dns_uv_plus_interp = interp1d(dns_y_plus, dns_uv_plus, kind='linear', fill_value='extrapolate')
    
    u_plus_dns = dns_u_plus_interp(y_plus)
    uu_plus_dns = dns_uu_plus_interp(y_plus)
    vv_plus_dns = dns_vv_plus_interp(y_plus)
    ww_plus_dns = dns_ww_plus_interp(y_plus)
    uv_plus_dns = dns_uv_plus_interp(y_plus)
    
    # Calculate errors (only in valid range y+ > 1)
    valid = y_plus > 1.0
    u_plus_err = np.abs(u_plus[valid] - u_plus_dns[valid]) / u_plus_dns[valid] * 100
    uu_plus_err = np.abs(uu_plus[valid] - uu_plus_dns[valid]) / (uu_plus_dns[valid] + 1e-10) * 100
    vv_plus_err = np.abs(vv_plus[valid] - vv_plus_dns[valid]) / (vv_plus_dns[valid] + 1e-10) * 100
    ww_plus_err = np.abs(ww_plus[valid] - ww_plus_dns[valid]) / (ww_plus_dns[valid] + 1e-10) * 100
    
    # Log-law region error (30 < y+ < 0.8*Re_tau)
    log_valid = (y_plus > 30) & (y_plus < 0.8 * re_tau)
    if log_valid.sum() > 0:
        u_plus_log_err = np.abs(u_plus[log_valid] - u_plus_dns[log_valid]) / u_plus_dns[log_valid] * 100
    else:
        u_plus_log_err = np.array([0])
    
    # Reynolds stress peak
    uv_minus = -uv_plus
    uv_minus_dns = -dns_uv_plus_interp(y_plus)
    uv_peak_idx = np.argmax(uv_minus)
    uv_peak_y_plus = y_plus[uv_peak_idx]
    uv_peak_val = uv_minus[uv_peak_idx]
    uv_peak_dns_val = uv_minus_dns[uv_peak_idx]
    
    # Anisotropy check
    u_rms = np.sqrt(uu_plus)
    v_rms = np.sqrt(vv_plus)
    w_rms = np.sqrt(ww_plus)
    anisotropy_valid = y_plus > 5
    anisotropy_correct = np.all(u_rms[anisotropy_valid] > w_rms[anisotropy_valid]) and \
                         np.all(w_rms[anisotropy_valid] > v_rms[anisotropy_valid])
    
    comparison = {
        "re_tau": re_tau,
        "u_plus_rms_error_pct": float(np.mean(u_plus_err)),
        "u_plus_max_error_pct": float(np.max(u_plus_err)),
        "u_plus_log_region_error_pct": float(np.mean(u_plus_log_err)),
        "uu_plus_rms_error_pct": float(np.mean(uu_plus_err)),
        "vv_plus_rms_error_pct": float(np.mean(vv_plus_err)),
        "ww_plus_rms_error_pct": float(np.mean(ww_plus_err)),
        "uv_peak_y_plus": float(uv_peak_y_plus),
        "uv_peak_val": float(uv_peak_val),
        "uv_peak_dns_val": float(uv_peak_dns_val),
        "uv_peak_error_pct": float(np.abs(uv_peak_val - uv_peak_dns_val) / (uv_peak_dns_val + 1e-10) * 100),
        "anisotropy_correct": bool(anisotropy_correct),
        "friction_velocity": {
            "body_force": result['friction_velocity']['body_force'],
            "wall_exchange": result['friction_velocity']['wall_exchange'],
            "stress_fit": result['friction_velocity']['stress_fit'],
            "target": result['friction_velocity']['target'],
        },
    }
    
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Run turbulent channel DNS/LES")
    parser.add_argument("--re-tau", nargs="+", type=float, default=[180, 395, 590],
                        help="Re_tau values to simulate")
    parser.add_argument("--output", type=Path, default=Path("/tmp/channel_dns_results"),
                        help="Output directory")
    parser.add_argument("--dns-dir", type=Path, 
                        default=Path("/root/tp-agent/work/m34217/benchmarks/in99_n03_channel_turb/dns_ref"),
                        help="DNS reference data directory")
    parser.add_argument("--smagorinsky-cs", type=float, default=0.05,
                        help="Smagorinsky constant")
    args = parser.parse_args()
    
    args.output.mkdir(parents=True, exist_ok=True)
    
    all_results = {}
    all_comparisons = {}
    
    for re_tau in args.re_tau:
        print(f"\n{'='*60}")
        print(f"Running Re_tau = {re_tau}")
        print(f"{'='*60}")
        
        # Run simulation
        result = run_channel(re_tau, args.output, args.smagorinsky_cs)
        all_results[re_tau] = result
        
        # Compare with DNS
        comparison = compare_with_dns(result, re_tau, args.dns_dir)
        all_comparisons[re_tau] = comparison
        
        # Print summary
        print(f"\nRe_tau={re_tau} Summary:")
        print(f"  u_plus RMS error: {comparison['u_plus_rms_error_pct']:.2f}%")
        print(f"  u_plus log-region error: {comparison['u_plus_log_region_error_pct']:.2f}%")
        print(f"  UV peak y+: {comparison['uv_peak_y_plus']:.2f} (target: 12-15)")
        print(f"  UV peak error: {comparison['uv_peak_error_pct']:.2f}%")
        print(f"  Anisotropy correct: {comparison['anisotropy_correct']}")
        print(f"  Friction velocity (body_force): {comparison['friction_velocity']['body_force']:.6f}")
        print(f"  Friction velocity (wall_exchange): {comparison['friction_velocity']['wall_exchange']:.6f}")
        print(f"  Friction velocity (stress_fit): {comparison['friction_velocity']['stress_fit']:.6f}")
    
    # Save comparisons
    comparisons_path = args.output / "comparisons.json"
    comparisons_path.write_text(json.dumps(all_comparisons, indent=2))
    print(f"\nComparisons saved to {comparisons_path}")
    
    # Generate plots
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for re_tau in args.re_tau:
            if re_tau not in all_comparisons:
                continue
            
            result = all_results[re_tau]
            y_plus = np.array(result['wall_units']['y_plus'])
            u_plus = np.array(result['wall_units']['u_plus'])
            uu_plus = np.array(result['wall_units']['uu_plus'])
            vv_plus = np.array(result['wall_units']['vv_plus'])
            ww_plus = np.array(result['wall_units']['ww_plus'])
            uv_minus = -np.array(result['wall_units']['uv_plus'])
            
            # Read DNS
            dns_path = args.dns_dir / f"mkm{int(re_tau)}.csv"
            if dns_path.exists():
                dns_data = np.loadtxt(dns_path, delimiter=',', skiprows=1)
                dns_y_plus = dns_data[:, 1]
                dns_u_plus = dns_data[:, 2]
                dns_uu_plus = dns_data[:, 3]
                dns_vv_plus = dns_data[:, 4]
                dns_ww_plus = dns_data[:, 5]
                dns_uv_plus = dns_data[:, 6]
                
                from scipy.interpolate import interp1d
                dns_u_plus_interp = interp1d(dns_y_plus, dns_u_plus, kind='linear', fill_value='extrapolate')
                dns_uu_plus_interp = interp1d(dns_y_plus, dns_uu_plus, kind='linear', fill_value='extrapolate')
                dns_vv_plus_interp = interp1d(dns_y_plus, dns_vv_plus, kind='linear', fill_value='extrapolate')
                dns_ww_plus_interp = interp1d(dns_y_plus, dns_ww_plus, kind='linear', fill_value='extrapolate')
                dns_uv_plus_interp = interp1d(dns_y_plus, dns_uv_plus, kind='linear', fill_value='extrapolate')
                
                u_plus_dns = dns_u_plus_interp(y_plus)
                uu_plus_dns = dns_uu_plus_interp(y_plus)
                vv_plus_dns = dns_vv_plus_interp(y_plus)
                ww_plus_dns = dns_ww_plus_interp(y_plus)
                uv_minus_dns = -dns_uv_plus_interp(y_plus)
            else:
                u_plus_dns = uu_plus_dns = vv_plus_dns = ww_plus_dns = uv_minus_dns = None
            
            # Plot 1: Mean velocity profile
            ax = axes[0, 0]
            ax.plot(u_plus, y_plus, 'o-', label=f'LBM Re={re_tau}', markersize=3)
            if u_plus_dns is not None:
                ax.plot(u_plus_dns, y_plus, '--', label=f'DNS Re={re_tau}', linewidth=2)
            ax.set_xlabel('U+')
            ax.set_ylabel('y+')
            ax.set_title(f'Mean Velocity Profile (Re_τ={re_tau})')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Plot 2: Reynolds stresses
            ax = axes[0, 1]
            ax.plot(uu_plus, y_plus, 'o-', label='u\'_rms', markersize=3)
            ax.plot(vv_plus, y_plus, 's-', label='v\'_rms', markersize=3)
            ax.plot(ww_plus, y_plus, '^-', label='w\'_rms', markersize=3)
            if uu_plus_dns is not None:
                ax.plot(uu_plus_dns, y_plus, '--', linewidth=1)
                ax.plot(vv_plus_dns, y_plus, '--', linewidth=1)
                ax.plot(ww_plus_dns, y_plus, '--', linewidth=1)
            ax.set_xlabel('RMS (u\'_rms, v\'_rms, w\'_rms)')
            ax.set_ylabel('y+')
            ax.set_title(f'Reynolds Stresses (Re_τ={re_tau})')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Plot 3: Reynolds shear stress
            ax = axes[1, 0]
            ax.plot(uv_minus, y_plus, 'o-', label='-<u\'v\'>', markersize=3)
            if uv_minus_dns is not None:
                ax.plot(uv_minus_dns, y_plus, '--', label='DNS', linewidth=2)
            ax.set_xlabel('-<u\'v\'>')
            ax.set_ylabel('y+')
            ax.set_title(f'Reynolds Shear Stress (Re_τ={re_tau})')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Plot 4: Log-law region
            ax = axes[1, 1]
            log_valid = (y_plus > 30) & (y_plus < 0.8 * re_tau)
            if log_valid.sum() > 0:
                ax.plot(u_plus[log_valid], y_plus[log_valid], 'o-', label='LBM', markersize=3)
                ax.plot(u_plus_dns[log_valid], y_plus[log_valid], '--', label='DNS', linewidth=2)
                # Log law
                y_log = np.linspace(30, 0.8 * re_tau, 100)
                u_log = np.log(y_log) / 0.41 + 5.2
                ax.plot(u_log, y_log, ':', label='Log law', linewidth=1)
            ax.set_xlabel('U+')
            ax.set_ylabel('y+')
            ax.set_title(f'Log-Law Region (Re_τ={re_tau})')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plots_path = args.output / "validation_plots.png"
        plt.savefig(plots_path, dpi=150)
        plt.close()
        print(f"Plots saved to {plots_path}")
        
    except ImportError:
        print("matplotlib not available, skipping plots")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
