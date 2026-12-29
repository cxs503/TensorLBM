"""Generate figures for T1 NEBB Poiseuille benchmark."""

import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not available, skipping figure generation")
    sys.exit(0)


def main():
    results_path = Path("runs/t1_nebb_poiseuille_full/results.json")
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        sys.exit(1)
    
    results = json.loads(results_path.read_text())
    out_dir = Path("runs/t1_nebb_poiseuille_full/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # ---- Figure 1: Velocity profile comparison (finest grid) ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Get finest grid case
    finest_key = "re50_ny40"
    finest = results["arms"][finest_key]
    profile = np.array(finest["profile_ux"])
    profile_ref = np.array(finest["profile_ux_ref"])
    y = np.arange(len(profile))
    
    ax = axes[0]
    ax.plot(profile, y, "o-", label="TensorLBM NEBB+Guo", markersize=4)
    ax.plot(profile_ref, y, "k--", lw=2, label="Analytic Hagen-Poiseuille")
    ax.set_xlabel("$u_x$ (lattice velocity)")
    ax.set_ylabel("y (lattice)")
    ax.set_title(f"Velocity Profile (Re=50, ny=40, H=39)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    
    # Error plot
    ax = axes[1]
    err = np.abs(profile - profile_ref) / max(np.abs(profile_ref).max(), 1e-30)
    ax.semilogy(y[1:-1], err[1:-1], "o-", label="Relative error", markersize=4)
    ax.axhline(0.03, color="tab:red", ls=":", lw=1, label="3% threshold")
    ax.set_xlabel("y (lattice)")
    ax.set_ylabel("Relative error")
    ax.set_title("Profile Error vs Analytic")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    
    fig.tight_layout()
    fig.savefig(out_dir / "profile_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved profile_comparison.png")
    
    # ---- Figure 2: Grid convergence (center velocity) ----
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    ny_list = [10, 20, 40]
    u_max_errs = []
    Q_errs = []
    shear_errs = []
    
    for re_target in [50, 100, 200]:
        for ny in ny_list:
            key = f"re{re_target}_ny{ny}"
            if key in results["arms"]:
                arm = results["arms"][key]
                u_max_errs.append((ny, arm["u_max_rel_err"]))
                Q_errs.append((ny, arm["Q_rel_err"]))
                shear_errs.append((ny, arm["du_dy_wall_rel_err"]))
    
    # Plot u_max error
    ny_vals = [x[0] for x in u_max_errs]
    err_vals = [x[1] for x in u_max_errs]
    ax.loglog(ny_vals, err_vals, "o-", label="$u_{max}$ error", markersize=6)
    
    # Plot Q error
    err_vals_q = [x[1] for x in Q_errs]
    ax.loglog(ny_vals, err_vals_q, "s-", label="Q error", markersize=6)
    
    # Plot shear error
    err_vals_s = [x[1] for x in shear_errs]
    ax.loglog(ny_vals, err_vals_s, "^-", label="du/dy error", markersize=6)
    
    # Reference lines
    ax.axhline(0.03, color="tab:red", ls=":", lw=1, label="3% threshold")
    ax.axhline(0.05, color="tab:orange", ls=":", lw=1, label="5% threshold")
    
    ax.set_xlabel("Channel rows (ny)")
    ax.set_ylabel("Relative error")
    ax.set_title("Grid Convergence: Center Velocity, Flow Rate, Wall Shear")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    
    fig.tight_layout()
    fig.savefig(out_dir / "grid_convergence.png", dpi=150)
    plt.close(fig)
    print("Saved grid_convergence.png")
    
    # ---- Figure 3: Force correction ablation ----
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    abl = results["ablation_summary"]
    categories = ["$u_{max}$", "Q", "du/dy|$_{wall}$"]
    with_corr = [
        abl["with_correction"]["u_max_rel_err"],
        abl["with_correction"]["Q_rel_err"],
        abl["with_correction"]["du_dy_wall_rel_err"],
    ]
    without_corr = [
        abl["without_correction"]["u_max_rel_err"],
        abl["without_correction"]["Q_rel_err"],
        abl["without_correction"]["du_dy_wall_rel_err"],
    ]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, with_corr, width, label="NEBB + force correction", color="tab:blue")
    bars2 = ax.bar(x + width/2, without_corr, width, label="Halfway BB (no correction)", color="tab:red")
    
    ax.set_ylabel("Relative error")
    ax.set_title(f"Force Correction Ablation (Re=100, ny=20)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=9)
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both", axis="y")
    
    # Add error reduction ratio annotation
    ratio_u = abl["error_reduction_ratio"]["u_max"]
    ratio_q = abl["error_reduction_ratio"]["Q"]
    ax.text(0.5, 0.95, f"$u_{max}$ error reduction: {ratio_u:.1e}x", 
            transform=ax.transAxes, fontsize=9, va="top", ha="center",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    
    fig.tight_layout()
    fig.savefig(out_dir / "ablation.png", dpi=150)
    plt.close(fig)
    print("Saved ablation.png")
    
    # ---- Figure 4: Mass drift and momentum residual ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    mass_drifts = []
    momentum_res = []
    keys = []
    
    for key in sorted(results["arms"].keys()):
        if "abl" in key:
            continue
        arm = results["arms"][key]
        mass_drifts.append(arm["mass_drift"])
        momentum_res.append(arm["steady_residual"])
        keys.append(key)
    
    ax = axes[0]
    ax.bar(range(len(keys)), mass_drifts)
    ax.axhline(1e-10, color="tab:red", ls=":", lw=1, label="1e-10 threshold")
    ax.set_yscale("log")
    ax.set_ylabel("Mass drift")
    ax.set_title("Mass Conservation")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both", axis="y")
    
    ax = axes[1]
    ax.bar(range(len(keys)), momentum_res)
    ax.axhline(1e-10, color="tab:red", ls=":", lw=1, label="1e-10 threshold")
    ax.set_yscale("log")
    ax.set_ylabel("Momentum residual")
    ax.set_title("Momentum Conservation")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both", axis="y")
    
    fig.suptitle("Conservation Checks", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "conservation.png", dpi=150)
    plt.close(fig)
    print("Saved conservation.png")
    
    print("\nAll figures saved to", out_dir)


if __name__ == "__main__":
    main()
