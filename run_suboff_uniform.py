#!/usr/bin/env python3
"""Ablation study: SUBOFF uniform-grid run (no AMR) to verify negative resistance causality.

Criterion: After ablating AMR (running uniform grid), negative resistance must disappear.
"""
import sys
import os
import json
import time
import torch
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.solver3d import collide_mrt3d, correct_mass3d, stream3d
from tensorlbm.boundaries3d import bounce_back_cells_3d, make_channel_wall_mask_3d, zou_he_inlet_velocity_3d, zou_he_outlet_pressure_3d
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.obstacles import compute_obstacle_forces_3d
from tensorlbm.suboff_resistance import _voxel_wetted_area

def run_uniform_suboff():
    # Small grid for fast CPU run
    nx, ny, nz = 64, 32, 32
    u_in = 0.06
    re = 200.0
    hull_length = 24.0
    n_steps = 100
    warmup = 20
    
    device = torch.device("cpu")
    cx = nx * 0.35
    cy = ny / 2.0
    cz = nz / 2.0
    
    solid, _stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx, ny=ny, nz=nz,
        cx=cx, cy=cy, cz=cz,
        length=hull_length, device=str(device)
    )
    solid = solid.to(device)
    wall_mask = make_channel_wall_mask_3d(nz, ny, nx, solid, device=device)
    
    wetted_area = float(_voxel_wetted_area(solid, 1.0))
    dynamic_pressure = 0.5 * 1.0 * u_in**2 * wetted_area
    
    rho0 = torch.ones((nz, ny, nx), device=device)
    ux0 = torch.full_like(rho0, u_in)
    uy0 = uz0 = torch.zeros_like(rho0)
    ux0[solid] = 0.0
    f = equilibrium3d(rho0, ux0, uy0, uz0)
    initial_mass = float(f.sum().item())
    
    nu = u_in * hull_length / re
    tau = 3.0 * nu + 0.5
    
    force_series = []
    ct_series = []
    
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        f = collide_mrt3d(f, tau=tau)
        f = stream3d(f)
        fx_t, fy_t, fz_t = compute_obstacle_forces_3d(f, solid)
        fx = float(fx_t.item())
        fy = float(fy_t.item())
        fz = float(fz_t.item())
        
        f = bounce_back_cells_3d(f, solid)
        f = zou_he_inlet_velocity_3d(f, u_in)
        f = zou_he_outlet_pressure_3d(f)
        f = bounce_back_cells_3d(f, wall_mask)
        if step % 10 == 0:
            f = correct_mass3d(f, initial_mass)
            
        force_series.append({"step": int(step), "fx": float(fx), "fy": float(fy), "fz": float(fz)})
        ct = fx / dynamic_pressure if dynamic_pressure > 0 else 0.0
        ct_series.append({"step": int(step), "ct": float(ct)})
        
    elapsed = time.perf_counter() - t0
    
    # Compute average drag after warmup
    avg_fx = float(np.mean([fs["fx"] for fs in force_series[warmup:]]))
    avg_ct = float(np.mean([cs["ct"] for cs in ct_series[warmup:]]))
    
    result = {
        "run_type": "uniform_no_amr",
        "grid": [nx, ny, nz],
        "re": re,
        "u_in": u_in,
        "hull_length": hull_length,
        "n_steps": n_steps,
        "warmup": warmup,
        "wetted_area": wetted_area,
        "dynamic_pressure": dynamic_pressure,
        "avg_force_x": avg_fx,
        "avg_ct": avg_ct,
        "elapsed_s": elapsed,
        "negative_resistance": bool(avg_fx < 0),
        "force_series": force_series,
        "ct_series": ct_series
    }
    
    return result

if __name__ == "__main__":
    res = run_uniform_suboff()
    print(json.dumps(res, indent=2))
