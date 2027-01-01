#!/usr/bin/env python3
"""X297: SUBOFF boundary-condition sensitivity audit.

Runs 4 arms (baseline, inlet=zouhe, outlet=convective, walls=freestream) on
L=40, Re=1000 for 200 steps (60 warm + 140 sample), computes tail-window
mean fx for each arm, and reports relative differences vs baseline.

All runs are container micro-cases (single-process, fp64). No remote jobs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.gemm_step import differentiable_step_gemm, band_momentum, band_plan
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec
from tensorlbm.suboff_fast_cpu import fluid_weight_slab, SuboffGrid, BASE_MULTS


def _init_field(nx, ny, nz, u_in, rho0=1.0):
    """Uniform free-stream equilibrium initial field."""
    rho = torch.full((nz, ny, nx), rho0, dtype=torch.float64)
    ux = torch.full((nz, ny, nx), u_in, dtype=torch.float64)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f = equilibrium3d(rho, ux, uy, uz)
    return f.contiguous()


def run_arm(L, Re, u_in, eps, rho0, steps, warm, inlet, outlet, walls):
    """Run one arm and return (fx_history, wall_s)."""
    grid = SuboffGrid.big(L)
    w_np, r_over_l = fluid_weight_slab(grid, BASE_MULTS, eps)
    w = torch.from_numpy(w_np).double()
    nz, ny, nx = w.shape
    tau = 0.5 + 3.0 * u_in * L / Re

    # Initial field: uniform equilibrium
    f = _init_field(nx, ny, nz, u_in, rho0)

    # Band plan for force: solid = 1 - w
    s = 1.0 - w
    band = band_plan(s)

    fx_hist = []
    t0 = time.perf_counter()

    for step in range(warm + steps):
        f, probe = differentiable_step_gemm(
            f, tau=tau, weight=w,
            inlet=inlet, outlet=outlet, walls=walls,
            band=band, form="split",
            return_probe=True
        )
        if step >= warm:
            # Compute fx from probe using band_momentum
            fx_val = float(band_momentum(probe, band)[0])
            fx_hist.append(fx_val)

    wall_s = time.perf_counter() - t0
    return np.array(fx_hist, dtype=np.float64), wall_s


def run_audit(L=40.0, Re=1000.0, u_in=0.06, eps=0.5, rho0=1.0,
              warm=60, sample=140):
    """Run all 4 arms and compare."""
    # Define BC specs
    inlet_baseline = InletSpec(ux=u_in, rho0=rho0, method="equilibrium")
    inlet_zouhe = InletSpec(ux=u_in, rho0=rho0, method="zouhe")

    outlet_copy = OutletSpec(method="copy")
    outlet_conv = OutletSpec(method="convective", u_conv=u_in)

    walls_freeslip = WallSpec(method="free-slip")
    walls_freestream = WallSpec(method="freestream", ux=u_in, rho0=rho0)

    arms = {
        "arm0_baseline": (inlet_baseline, outlet_copy, walls_freeslip),
        "arm1_inlet_zouhe": (inlet_zouhe, outlet_copy, walls_freeslip),
        "arm2_outlet_convective": (inlet_baseline, outlet_conv, walls_freeslip),
        "arm3_walls_freestream": (inlet_baseline, outlet_copy, walls_freestream),
    }

    results = {}
    for name, (inlet, outlet, walls) in arms.items():
        print(f"Running {name}...", flush=True)
        t_arm = time.perf_counter()
        fx_hist, wall_s = run_arm(L, Re, u_in, eps, rho0, sample, warm,
                                   inlet, outlet, walls)
        results[name] = {
            "steps": len(fx_hist),
            "warm": warm,
            "sample": sample,
            "wall_s": round(wall_s, 3),
            "fx_mean_all": float(np.mean(fx_hist)),
            "fx_std_all": float(np.std(fx_hist)),
            "fx_tail_mean": float(np.mean(fx_hist[warm:])),
            "fx_tail_std": float(np.std(fx_hist[warm:])),
            "fx_first_half": float(np.mean(fx_hist[:sample//2])),
            "fx_second_half": float(np.mean(fx_hist[sample//2:])),
        }
        print(f"  {name}: fx_tail_mean={results[name]['fx_tail_mean']:.6f}, "
              f"wall_s={wall_s:.1f}", flush=True)

    # Compare vs baseline
    fx_base = results["arm0_baseline"]["fx_tail_mean"]
    comparisons = {}
    for name in ["arm1_inlet_zouhe", "arm2_outlet_convective", "arm3_walls_freestream"]:
        fx_arm = results[name]["fx_tail_mean"]
        rel_diff = (fx_arm - fx_base) / abs(fx_base) if abs(fx_base) > 1e-15 else float("nan")
        abs_rel_diff = abs(rel_diff)
        comparisons[name] = {
            "fx_tail_mean": fx_arm,
            "rel_diff_vs_baseline": float(rel_diff),
            "abs_rel_diff_pct": float(abs_rel_diff * 100),
            "below_5pct": abs_rel_diff < 0.05,
        }

    # Stationarity check (two halves)
    base_first = results["arm0_baseline"]["fx_first_half"]
    base_second = results["arm0_baseline"]["fx_second_half"]
    base_half_diff = abs(base_second - base_first) / abs(base_first) if abs(base_first) > 1e-15 else float("nan")

    # Overall result
    result = {
        "lane": "X297",
        "L": L, "Re": Re, "u_in": u_in, "eps": eps, "rho0": rho0,
        "warm": warm, "sample": sample,
        "baseline_fx_tail_mean": fx_base,
        "baseline_half_diff_pct": float(base_half_diff * 100),
        "comparisons": comparisons,
        "all_below_5pct": all(c["below_5pct"] for c in comparisons.values()),
        "hypothesis_supported": all(c["below_5pct"] for c in comparisons.values()),
        "falsification_triggered": any(not c["below_5pct"] for c in comparisons.values()),
        "arm_results": results,
        "note": "Container micro-case; not stationary; no C_T accuracy claim.",
    }

    return result


if __name__ == "__main__":
    res = run_audit()
    print(json.dumps(res, indent=2, ensure_ascii=False))

    # Write to ledger
    ledger_path = Path("/root/tp-agent/blackboard/suboff_acc/ledger.jsonl")
    with open(ledger_path, "a") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print("Ledger appended")
