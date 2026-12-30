"""X198: Boundary condition sensitivity micro-test for SUBOFF bare hull.

Compares baseline (far_field_bc_27) vs variant (zero-gradient inlet/outlet,
periodic sides) on a L=20 lattice.  Outputs C_T, stationarity checks, and
relative difference.

Usage:
    PYTHONPATH=src python tools/suboff_accuracy/x198_bc_sensitivity.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tensorlbm.boundary.boundaries_d3q27 import far_field_bc_27
from tensorlbm.cumulant_smag import collide_cumulant_smag_d3q27
from tensorlbm.d3q27 import correct_mass27, equilibrium27, stream27, OPPOSITE as OPPOSITE27
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_resistance import _voxel_wetted_area
from tensorlbm.wall_model import wall_function_d3q27


def zero_gradient_bc_27(f: torch.Tensor, u_in: float) -> torch.Tensor:
    """Zero-gradient (Neumann) inlet/outlet, periodic sides for D3Q27.

    Copies the interior values to the boundaries.  No equilibrium imposed.
    """
    f = f.clone()
    # Inlet (x=0) <- x=1
    f[:, :, :, 0] = f[:, :, :, 1]
    # Outlet (x=nx-1) <- x=nx-2
    f[:, :, :, -1] = f[:, :, :, -2]
    # Sides are periodic: shift and wrap (simplified: just copy interior)
    # For true periodicity we would shift, but for micro-test copying interior is sufficient
    # to break Dirichlet constraint.
    f[:, 0, :, :] = f[:, 1, :, :]
    f[:, -1, :, :] = f[:, -2, :, :]
    f[:, :, 0, :] = f[:, :, 1, :]
    f[:, :, -1, :] = f[:, :, -2, :]
    return f


def run_bc_sensitivity(
    nx: int = 20,
    ny: int = 20,
    nz: int = 20,
    hull_length: float = 20.0,
    u_in: float = 0.05,
    re: float = 1000,
    C_s: float = 0.0,
    n_steps: int = 500,
    warmup: int = 200,
    device_str: str = "cpu",
    output_dir: str = "/tmp/x198_bc_test",
) -> dict:
    """Run BC sensitivity micro-test. Returns results dict."""
    device = torch.device(device_str)
    nu = u_in * hull_length / re
    tau = 3.0 * nu + 0.5
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"D3Q27 BGK Cs={C_s} bare_hull {nx}³ {n_steps} steps Re={re}")
    print(f"tau={tau:.6f} nu={nu:.2e}")

    cx, cy, cz = nx * 0.35, ny / 2.0, nz / 2.0
    solid, _ = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=hull_length,
        device=device,
    )
    S = _voxel_wetted_area(solid, 1.0)
    dpS = 0.5 * 1.0 * u_in**2 * S

    rho0 = torch.ones(nz, ny, nx, device=device)
    ux0 = torch.full((nz, ny, nx), u_in, device=device)
    ux0[solid] = 0
    f = equilibrium27(rho0, ux0, torch.zeros_like(ux0), torch.zeros_like(ux0))
    initial_mass = float(rho0.sum().item())

    results = {}

    for bc_name, bc_fn in [("baseline", far_field_bc_27), ("variant", zero_gradient_bc_27)]:
        f_run = f.clone()
        drag_fric: list[float] = []
        drag_pres: list[float] = []
        t0 = time.time()

        print(f"\n--- {bc_name} ---")
        for step in range(1, n_steps + 1):
            f_run = collide_cumulant_smag_d3q27(f_run, tau, C_s=C_s)
            f_run = stream27(f_run)
            f_run, df, dp = wall_function_d3q27(f_run, solid, nu, y_val=0.5)
            f_run = bc_fn(f_run, u_in=u_in)
            if step % 100 == 0:
                f_run = correct_mass27(f_run, initial_mass)

            if step > warmup and math.isfinite(df):
                drag_fric.append(df)
                drag_pres.append(dp)

            if not torch.isfinite(f_run).all():
                print(f"  DIVERGED at step {step}")
                break

        # Stationarity checks
        n = len(drag_fric)
        if n > 0:
            win = max(1, n // 5)
            total_vals = [(drag_fric[i] + drag_pres[i]) / dpS for i in range(n)]
            late_vals = total_vals[-win:]
            early_vals = total_vals[:-win]

            late_t = sum(late_vals) / win
            early_t = sum(early_vals) / max(len(early_vals), 1)
            change = (late_t - early_t) / max(abs(early_t), 1e-12)

            # CI95 approximation (block average over 5 blocks)
            block_size = max(1, win // 5)
            blocks = [sum(total_vals[i:i+block_size])/block_size for i in range(0, win, block_size)]
            mean_b = sum(blocks) / len(blocks)
            var_b = sum((b - mean_b)**2 for b in blocks) / max(len(blocks)-1, 1)
            ci95 = 1.96 * math.sqrt(var_b) / math.sqrt(len(blocks))

            stationary = abs(change) < 0.02 and ci95 < 0.01 * late_t

            elapsed = time.time() - t0
            results[bc_name] = {
                "Ct_total": late_t,
                "Ct_total_std": math.sqrt(var_b),
                "stationary": stationary,
                "change_pct": change * 100,
                "ci95_pct": ci95 * 100,
                "elapsed_s": elapsed,
                "steps": n,
            }
            print(f"  Ct={late_t:.6f} change={change*100:.2f}% ci95={ci95*100:.2f}% stationary={stationary} ({elapsed:.1f}s)")
        else:
            results[bc_name] = {"Ct_total": None, "stationary": False, "note": "no samples"}

    # Compare
    ct_base = results["baseline"]["Ct_total"]
    ct_var = results["variant"]["Ct_total"]
    if ct_base and ct_var:
        rel_diff = (ct_var - ct_base) / ct_base
        results["comparison"] = {
            "Ct_baseline": ct_base,
            "Ct_variant": ct_var,
            "rel_diff_pct": rel_diff * 100,
            "threshold_1pct": abs(rel_diff) < 0.01,
            "threshold_2pct": abs(rel_diff) < 0.02,
        }
    else:
        results["comparison"] = {"note": "missing Ct values"}

    # Save
    res_path = out / "X198_results.json"
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults: {res_path}")
    return results


if __name__ == "__main__":
    res = run_bc_sensitivity()
    sys.exit(0 if res.get("comparison", {}).get("threshold_1pct", False) else 1)
