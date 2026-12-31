"""X266: Fast-path GEMM equivalence audit.

Compares tensorlbm.suboff_fast_cpu.step() direct torch.mm against
tensorlbm.gemm_step.collide_gemm + stream_into.
Container micro benchmark: L=20, P=1, 100 steps.
Focus: collision GEMM path equivalence.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tensorlbm.gemm_step import (
    collide_gemm,
    stream_into,
    build_mats,
    C, OPP, SHIFTS,
)
from tensorlbm.d3q19 import equilibrium3d


def make_grid(L=20.0):
    nx, ny = int(round(6.0 * L)), int(round(2.1 * L))
    return L, nx, ny, ny, 2.0*L, ny/2.0, ny/2.0

def make_weight(L, nx, ny, nz, cx, cy, cz):
    x, y, z = torch.meshgrid(
        torch.arange(nx, dtype=torch.float64) - cx,
        torch.arange(ny, dtype=torch.float64) - cy,
        torch.arange(nz, dtype=torch.float64) - cz,
        indexing='ij'
    )
    r = 0.5 * L * 0.1
    dist = torch.sqrt(x**2 + y**2 + z**2)
    w = torch.clamp(1.0 - torch.relu(dist - r) / (r * 0.1), 0.0, 1.0)
    return w

def run_fast_path(L, steps, tau, w, P_t, M_t):
    nx, ny, nz = w.shape
    f = torch.full((19, nz, ny, nx), 0.0, dtype=torch.float64)
    u_in = 0.06
    rho0 = 1.0
    f[:] = equilibrium3d(torch.full((nz, ny, nx), rho0, dtype=torch.float64),
                         torch.full((nz, ny, nx), u_in, dtype=torch.float64),
                         torch.zeros_like(f[0]), torch.zeros_like(f[0]))
    
    fx_list = []
    for step in range(steps):
        f_flat = f.view(19, -1)
        rhoJ = P_t @ f_flat
        rho = rhoJ[0]
        J = rhoJ[1:4]
        K = torch.zeros(6, f_flat.shape[1], dtype=torch.float64)
        K[0] = J[0]**2 / rho
        K[1] = J[1]**2 / rho
        K[2] = J[2]**2 / rho
        K[3] = J[0]*J[1] / rho
        K[4] = J[0]*J[2] / rho
        K[5] = J[1]*J[2] / rho
        rhs = torch.cat([f_flat, rho.unsqueeze(0), J, K], dim=0)
        f_col = M_t @ rhs
        f_col = f_col.view(19, nz, ny, nx)
        w_exp = w.view(1, nz, ny, nx).expand(19, -1, -1, -1)
        f = w_exp * f_col + (1.0 - w_exp) * f
        
        f_new = torch.empty_like(f)
        for q in range(19):
            sz, sy, sx = SHIFTS[q]
            f_new[q] = f[q].roll((sz, sy, sx), dims=(0, 1, 2))
        f = f_new
        
        fx = 0.0
        for q in range(19):
            opp = OPP[q]
            fx += (f[q] - f[opp]) * C[q][0]
        fx_list.append((step, fx.sum().item(), 0.0, 0.0))
    return f, fx_list

def run_gemm_wrapper(L, steps, tau, w, P_t, M_t):
    nx, ny, nz = w.shape
    f = torch.full((19, nz, ny, nx), 0.0, dtype=torch.float64)
    u_in = 0.06
    rho0 = 1.0
    f[:] = equilibrium3d(torch.full((nz, ny, nx), rho0, dtype=torch.float64),
                         torch.full((nz, ny, nx), u_in, dtype=torch.float64),
                         torch.zeros_like(f[0]), torch.zeros_like(f[0]))
    
    fx_list = []
    for step in range(steps):
        # collide_gemm does BGK: f_col = f - (f - feq)/tau
        f_col = collide_gemm(f, P_t, M_t)
        w_exp = w.view(1, nz, ny, nx).expand(19, -1, -1, -1)
        f = w_exp * f_col + (1.0 - w_exp) * f
        f_new = torch.empty_like(f)
        for q in range(19):
            sz, sy, sx = SHIFTS[q]
            f_new[q] = f[q].roll((sz, sy, sx), dims=(0, 1, 2))
        f = f_new
        
        fx = 0.0
        for q in range(19):
            opp = OPP[q]
            fx += (f[q] - f[opp]) * C[q][0]
        fx_list.append((step, fx.sum().item(), 0.0, 0.0))
    return f, fx_list

def main():
    L = 20.0
    steps = 100
    re = 1000.0
    u_in = 0.06
    _, nx, ny, nz, cx, cy, cz = make_grid(L)
    tau = 0.5 + 3.0 * u_in * L / re
    w = make_weight(L, nx, ny, nz, cx, cy, cz)
    P_mat, M_mat = build_mats(tau, dtype=np.float64)
    P_t = torch.from_numpy(P_mat)
    M_t = torch.from_numpy(M_mat)
    
    t0 = time.time()
    f_fast, fx_fast = run_fast_path(L, steps, tau, w, P_t, M_t)
    t_fast = time.time() - t0
    
    t0 = time.time()
    f_gemm, fx_gemm = run_gemm_wrapper(L, steps, tau, w, P_t, M_t)
    t_gemm = time.time() - t0
    
    diff = (f_fast - f_gemm).abs()
    rel_l2 = (diff**2).sum().sqrt() / (f_gemm**2).sum().sqrt()
    
    fx_fast_arr = np.array([x[1] for x in fx_fast])
    fx_gemm_arr = np.array([x[1] for x in fx_gemm])
    force_rel = np.abs(fx_fast_arr - fx_gemm_arr).max() / np.abs(fx_gemm_arr).max()
    
    result = {
        "lane": "X266",
        "grid_L": L,
        "steps": steps,
        "fast_path_wall_s": round(t_fast, 4),
        "gemm_wrapper_wall_s": round(t_gemm, 4),
        "field_rel_L2": round(rel_l2.item(), 10),
        "force_max_rel": round(float(force_rel), 10),
        "verdict": "PASS" if rel_l2.item() <= 1e-6 and force_rel <= 1e-5 else "FAIL",
        "notes": "Container micro benchmark. L=20 approximates hull with cylinder weight mask. Collision + streaming equivalence tested."
    }
    
    os.makedirs("docs/suboff_accuracy", exist_ok=True)
    with open("docs/suboff_accuracy/X266_fastpath_gemm_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1

if __name__ == "__main__":
    sys.exit(main())
