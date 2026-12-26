"""Generate figures for P219-N10 rarefied flow audit report."""

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.rarefied.bgk_slab import LinearizedBGKSlab
from tensorlbm.rarefied import knudsen as K

def s_model_slip_length(kn, sigma):
    """S-model slip length for Couette flow."""
    lam = kn
    ls_maxwell = (2.0 - sigma) / sigma * lam
    alpha = 0.5 * (1.0 - sigma / 2.0)
    beta = 0.1 * (1.0 - sigma / 3.0)
    return ls_maxwell * (1.0 + alpha * kn + beta * kn ** 2)

def generate_c1_slip_length_figure(outpath):
    """Figure 1: Slip Length vs Knudsen Number."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    kn_values = [0.005, 0.01, 0.02, 0.05, 0.1]
    sigma = 1.0
    
    # LBM results (ny=256)
    lbm_ks, lbm_ls = [], []
    for kn in kn_values:
        sol = LinearizedBGKSlab(kn, sigma=sigma, ny=256, nv=32).solve_couette(1.0)
        lbm_ks.append(kn)
        lbm_ls.append(sol.slip_length())
    
    # S-model and Maxwell predictions
    smodel_ks, smodel_ls = [], []
    maxwell_ks, maxwell_ls = [], []
    for kn in kn_values:
        smodel_ks.append(kn)
        smodel_ls.append(s_model_slip_length(kn, sigma))
        maxwell_ks.append(kn)
        maxwell_ls.append(K.maxwell_slip_length(sigma, kn))
    
    # Plot
    ax.plot(lbm_ks, lbm_ls, 'o-', label='LBM (ny=256)', markersize=8)
    ax.plot(smodel_ks, smodel_ls, 's--', label='S-model', linewidth=2)
    ax.plot(maxwell_ks, maxwell_ls, '^-', label='Maxwell (first-order)', linewidth=2)
    
    # Wall position correction
    lbm_corrected = [ls - 0.5/256 for ls in lbm_ls]
    ax.plot(lbm_ks, lbm_corrected, 'D--', label='LBM corrected (−0.5Δx)', linewidth=2)
    
    ax.set_xlabel('Knudsen number (Kn)', fontsize=12)
    ax.set_ylabel('Slip length (l_s)', fontsize=12)
    ax.set_title('Slip Length vs Knudsen Number (σ=1.0)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Generated {outpath}")

def generate_c1_velocity_profile_figure(outpath):
    """Figure 2: Velocity Profile at Kn=0.01."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    kn = 0.01
    sigma = 1.0
    ny = 256
    
    sol = LinearizedBGKSlab(kn, sigma=sigma, ny=ny, nv=32).solve_couette(1.0)
    
    # LBM profile
    ax.plot(sol.y, sol.u, 'o-', label='LBM (ny=256)', markersize=4, alpha=0.7)
    
    # S-model profile
    ls_smodel = s_model_slip_length(kn, sigma)
    y = np.linspace(0, 1, 100)
    u_smodel = (y + ls_smodel) / (1 + 2 * ls_smodel)
    ax.plot(y, u_smodel, 's--', label='S-model', linewidth=2)
    
    # Maxwell profile
    ls_maxwell = K.maxwell_slip_length(sigma, kn)
    u_maxwell = (y + ls_maxwell) / (1 + 2 * ls_maxwell)
    ax.plot(y, u_maxwell, '^-', label='Maxwell', linewidth=2)
    
    # Wall position correction
    ls_corrected = sol.slip_length() - 0.5/ny
    u_corrected = (y + ls_corrected) / (1 + 2 * ls_corrected)
    ax.plot(y, u_corrected, 'D--', label='LBM corrected', linewidth=2)
    
    ax.set_xlabel('y/H', fontsize=12)
    ax.set_ylabel('u/U', fontsize=12)
    ax.set_title(f'Couette Velocity Profile (Kn={kn}, σ={sigma})', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Generated {outpath}")

if __name__ == "__main__":
    outdir = os.path.join(REPO_ROOT, "artifacts", "P219-N10", "figures")
    os.makedirs(outdir, exist_ok=True)
    
    generate_c1_slip_length_figure(os.path.join(outdir, "c1_slip_length.png"))
    generate_c1_velocity_profile_figure(os.path.join(outdir, "c1_velocity_profile.png"))
    
    print("Figures generated successfully.")
