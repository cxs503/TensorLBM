#!/usr/bin/env python3
"""管到底第1轮: 3D circular-pipe Hagen-Poiseuille convergence study.

Runs a resolution ladder (R = 8, 12, 16) and produces:
  - artifacts/poiseuille_3d_pipe/result.json  (zero-hand-copy results)
  - docs/m34225/convergence.png              (convergence plot)
  - docs/m34225/result.json                  (summary for report)
  - docs/m34225/fields.npz                   (field data for verification)

Usage from the repository root:
    python development/missions/m34225/run.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Keep this executed mission runner usable after archiving it under development/.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from tensorlbm.boundaries3d import (
    bounce_back_cells_3d,
    zou_he_inlet_velocity_3d,
    zou_he_outlet_pressure_3d,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.pipe_flow_solver import pipe_setup, radial_profile
from tensorlbm.solver3d import collide_bgk3d, stream3d

# ---------------------------------------------------------------------------
# Convergence study parameters
# ---------------------------------------------------------------------------
R_LIST = [8, 12, 16]
TAU = 0.8
U_IN = 0.02
L_OVER_R = 6
MIN_STEPS = 5000
MAX_STEPS = 15000
DEVICE = "cpu"
SEED = 0

# Acceptance thresholds (ship-performance-platform standard)
MAX_REL_ERR_THRESHOLD = 5.0  # percent
STEADY_THRESHOLD = 1e-4


def tau_to_re(tau: float, R: int, u_in: float) -> float:
    """Compute Reynolds number from tau, R, u_in."""
    nu = (tau - 0.5) / 3.0
    R_eff = R + 0.5
    u_max = 2.0 * u_in
    return (u_max / 2.0) * 2.0 * R_eff / nu


def run_single_case(
    R: int,
    tau: float,
    u_in: float,
    L_over_R: int = 6,
    min_steps: int = 5000,
    max_steps: int = 15000,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    """Run a single pipe case and return results with field data."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    nu = (tau - 0.5) / 3.0
    R_eff = R + 0.5
    ny, nz, nx, yc, zc, d, fluid2d, wall_mask = pipe_setup(R, L_over_R, dev)

    rho_in = 1.0  # noqa: F841 - retained from the executed benchmark runner
    u_max_ana = 2.0 * u_in
    U_max_init = u_max_ana

    # Initial condition
    d3 = d.unsqueeze(-1)
    ux0 = torch.where(
        fluid2d.unsqueeze(-1),
        U_max_init * (1.0 - d3**2 / R_eff**2),
        torch.zeros_like(d3),
    )
    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=dev)
    ux0 = ux0.expand(nz, ny, nx)
    uy0 = torch.zeros_like(rho0)
    uz0 = torch.zeros_like(rho0)
    f = equilibrium3d(rho0, ux0, uy0, uz0, device=dev)

    def _step(f):
        f = collide_bgk3d(f, tau)
        f = stream3d(f)
        f = zou_he_inlet_velocity_3d(f, u_in)
        f = zou_he_outlet_pressure_3d(f, 1.0)
        return bounce_back_cells_3d(f, wall_mask)

    x_meas = nx // 2
    t0 = time.time()  # noqa: F841 - retained from the executed benchmark runner
    umax_hist: list[float] = []
    step = 0
    steady = False
    for step in range(1, max_steps + 1):
        f = _step(f)
        if step % 200 == 0:
            _, ux, _, _ = macroscopic3d(f)
            umax_hist.append(float(ux[:, :, x_meas].max().item()))
            if step >= min_steps and len(umax_hist) >= 5:
                tail = umax_hist[-5:]
                rel_change = (max(tail) - min(tail)) / max(tail)
                if rel_change < STEADY_THRESHOLD:
                    steady = True
                    break

    _, ux_final, _, _ = macroscopic3d(f)
    ux_plane = ux_final[:, :, x_meas]
    profile = radial_profile(ux_plane, d, R, R_eff, U_max_init)
    profile_r05 = radial_profile(  # noqa: F841 - retain the executed comparison
        ux_plane, d, R, R + 0.5, U_max_init
    )

    return {
        "R": R,
        "Re": round((u_max_ana / 2.0) * 2.0 * R_eff / nu, 4),
        "R_eff_Q": profile["R_eff_from_Q"],
        "R_eff_flat": R + 0.5,
        "l2_rel_err_Q": profile["l2_rel_err"],
        "max_rel_bin_central_Q_pct": profile["max_rel_bin_central_pct"],
        "max_rel_err_central_Q_pct": profile["max_rel_err_central_pct"],
        "l2_rel_err_Q_shape": profile["l2_fit"],
        "max_rel_bin_central_Q_shape_pct": profile["max_rel_fit_pct"],
        "u_center_pred_err_pct": profile["u_max_err_pct"],
        "Q_ratio_Q": profile["Q_ratio"],
        "u_max_err_pct": profile["u_max_err_pct"],
        "R_fit": profile["R_fit"],
        "l2_fit_rel_err": profile["l2_fit"],
        "n_steps": step,
        "steady": steady,
        "ux_plane": ux_plane,  # field data for verification
    }


def run_convergence_study(
    R_list: list[int] = R_LIST,
    tau: float = TAU,
    u_in: float = U_IN,
    L_over_R: int = L_OVER_R,
    min_steps: int = MIN_STEPS,
    max_steps: int = MAX_STEPS,
    device: str = DEVICE,
    seed: int = SEED,
) -> dict:
    """Run the full convergence ladder and return results + fields."""
    results = []
    fields = {}

    for R in R_list:
        print(f"\n{'=' * 60}")
        print(f"Running R={R} (Re ≈ {tau_to_re(tau, R, u_in):.1f})")
        print(f"{'=' * 60}")

        # Run the case
        result = run_single_case(
            R=R,
            tau=tau,
            u_in=u_in,
            L_over_R=L_over_R,
            min_steps=min_steps,
            max_steps=max_steps,
            device=device,
            seed=seed,
        )
        results.append(result)

        # Store field data for verification
        ny, nz, nx, yc, zc, d, fluid2d, wall_mask = pipe_setup(R, L_over_R, torch.device(device))
        fields[f"R{R}_d"] = d.cpu().numpy()
        fields[f"R{R}_fluid"] = fluid2d.cpu().numpy()
        fields[f"R{R}_wall"] = wall_mask.cpu().numpy()
        fields[f"R{R}_ux"] = result["ux_plane"].cpu().numpy()
        fields[f"R{R}_R_eff_Q"] = result["R_eff_Q"]

        print(f"  l2_rel_err_Q       = {result['l2_rel_err_Q']:.6f}")
        print(f"  max_rel_bin_Q_pct  = {result['max_rel_bin_central_Q_pct']:.4f}%")
        print(f"  max_rel_err_Q_pct  = {result['max_rel_err_central_Q_pct']:.4f}%")
        print(f"  R_eff_Q            = {result['R_eff_Q']:.4f} (R+{result['R_eff_Q'] - R:.4f})")
        print(f"  Q_ratio            = {result['Q_ratio']:.6f}")
        print(f"  steady             = {result['steady']}")
        print(f"  steps              = {result['n_steps']}")

    # Assemble payload
    payload = {
        "case": "poiseuille_3d_pipe_convergence",
        "lattice": "D3Q19",
        "collision": "bgk",
        "mode": "velocity",
        "boundary": "zou_he_velocity_inlet(x=0) + zou_he_pressure_outlet(x=nx-1) + half-way bounce-back at pipe wall",
        "driving": f"uniform velocity inlet u_in={u_in}",
        "R_list": R_list,
        "L_over_R": L_over_R,
        "tau": tau,
        "u_in": u_in,
        "min_steps": min_steps,
        "max_steps": max_steps,
        "per_grid": results,
    }

    return payload, fields


def generate_convergence_plot(results: list[dict], out_path: str) -> None:
    """Generate convergence plot: l2_rel_err vs 1/R and max_rel_bin vs 1/R."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R_vals = [r["R"] for r in results]
    l2_err = [r["l2_rel_err_Q"] for r in results]
    max_rel = [r["max_rel_bin_central_Q_pct"] for r in results]
    one_over_R = [1.0 / r for r in R_vals]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: L2 relative error vs 1/R
    ax1.plot(one_over_R, l2_err, "o-", markersize=8, label="L2 relative error")
    ax1.set_xlabel("1 / R (cells⁻¹)")
    ax1.set_ylabel("L2 relative error")
    ax1.set_title("L2 Profile Error vs Grid Resolution")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Add convergence order estimate
    if len(l2_err) >= 2:
        orders = []
        for i in range(len(l2_err) - 1):
            if l2_err[i + 1] > 0 and l2_err[i] > 0:
                order = math.log(l2_err[i] / l2_err[i + 1]) / math.log(R_vals[i + 1] / R_vals[i])
                orders.append(order)
                ax1.annotate(
                    f"p≈{order:.2f}",
                    xy=((one_over_R[i] + one_over_R[i + 1]) / 2, (l2_err[i] + l2_err[i + 1]) / 2),
                    fontsize=9,
                    ha="center",
                )

    # Plot 2: Max relative error (bin) vs 1/R
    ax2.plot(
        one_over_R,
        max_rel,
        "s-",
        markersize=8,
        color="orange",
        label="Max rel error (bin, central)",
    )
    ax2.axhline(
        y=MAX_REL_ERR_THRESHOLD,
        color="red",
        linestyle="--",
        label=f"Threshold ({MAX_REL_ERR_THRESHOLD}%)",
    )
    ax2.set_xlabel("1 / R (cells⁻¹)")
    ax2.set_ylabel("Max relative error (%)")
    ax2.set_title("Max Profile Error vs Grid Resolution")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Convergence plot saved to {out_path}")


def generate_fields_npz(fields: dict, out_path: str) -> None:
    """Save field data as npz."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **fields)
    print(f"Fields saved to {out_path}")


def main():
    print("=" * 60)
    print("管到底第1轮: 3D circular-pipe Hagen-Poiseuille convergence")
    print("=" * 60)

    # Run convergence study
    payload, fields = run_convergence_study()

    # Save results
    result_path = Path("artifacts/poiseuille_3d_pipe/result.json")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nResults saved to {result_path}")

    # Save fields
    fields_path = Path("docs/m34225/fields.npz")
    generate_fields_npz(fields, str(fields_path))

    # Generate convergence plot
    plot_path = Path("docs/m34225/convergence.png")
    generate_convergence_plot(payload["per_grid"], str(plot_path))

    # Save summary for report
    summary = {
        "case": payload["case"],
        "lattice": payload["lattice"],
        "collision": payload["collision"],
        "R_list": payload["R_list"],
        "tau": payload["tau"],
        "u_in": payload["u_in"],
        "per_grid_summary": [
            {
                "R": r["R"],
                "Re": r["Re"],
                "l2_rel_err_Q": r["l2_rel_err_Q"],
                "max_rel_bin_central_Q_pct": r["max_rel_bin_central_Q_pct"],
                "R_eff_Q": r["R_eff_Q"],
                "Q_ratio_Q": r["Q_ratio"],
                "steady": r["steady"],
                "n_steps": r["n_steps"],
            }
            for r in payload["per_grid"]
        ],
    }
    summary_path = Path("docs/m34225/result.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Summary saved to {summary_path}")

    # Acceptance check
    all_steady = all(r["steady"] for r in payload["per_grid"])
    max_err = max(r["max_rel_bin_central_Q_pct"] for r in payload["per_grid"])
    l2_errs = [r["l2_rel_err_Q"] for r in payload["per_grid"]]

    print(f"\n{'=' * 60}")
    print("Acceptance Summary:")
    print(f"  all_steady:           {all_steady}")
    print(f"  max_rel_bin_central:  {max_err:.4f}% (threshold: {MAX_REL_ERR_THRESHOLD}%)")
    print(f"  l2_errors:            {l2_errs}")

    # Convergence order
    if len(l2_errs) >= 2:
        orders = []
        for i in range(len(l2_errs) - 1):
            if l2_errs[i + 1] > 0 and l2_errs[i] > 0:
                order = math.log(l2_errs[i] / l2_errs[i + 1]) / math.log(
                    payload["R_list"][i + 1] / payload["R_list"][i]
                )
                orders.append(order)
        print(f"  convergence_orders:   {orders}")

    passed = all_steady and max_err < MAX_REL_ERR_THRESHOLD
    print(f"  VERDICT: {'PASS' if passed else 'FAIL'}")
    print(f"{'=' * 60}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
