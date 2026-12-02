#!/usr/bin/env python3
"""m29142: re-run Couette L=32 + Poiseuille n=8/16/24, save exact numbers (zero hand-copy)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import torch
torch.set_default_dtype(torch.float64)
import numpy as np
from tensorlbm.aa_fused_stream_collide import aa_fused_step
from tensorlbm.aa_fused_push_pull import fused_push_pull_step, analytic_poiseuille, channel_masks
from tensorlbm.d2q9 import macroscopic

C9 = torch.tensor([(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)], dtype=torch.float64)
W9 = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36]
out = {}

L = 32; U = 0.05; tau = 0.8; n = L+2
solid = torch.zeros((n,1), dtype=torch.bool); solid[0,0]=True; solid[-1,0]=True
f = torch.zeros((9,n,1)); f[0]=4./9.
for i in range(1,9): f[i]=W9[i]
for _ in range(12800): f = aa_fused_step(f, tau, solid, u_lid=U, lid_row=-1)
rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f
u_num = ux_f[1:L+1,0].numpy(); u_ana = U*(np.arange(1,L+1)-0.5)/L
out["couette_L32"] = {
    "rel_err_max": float(np.abs(u_num-u_ana).max()/U),
    "rel_err_l2": float(np.sqrt(np.mean((u_num-u_ana)**2))/U),
    "steps": 12800, "U": U, "tau": tau,
}
print("couette:", json.dumps(out["couette_L32"]), flush=True)

NU_P = 0.05; G_P = 1e-6; TAU_P = 3.*NU_P+0.5
pois = {}
for n_fluid in [8, 16, 24]:
    nx = 4; ny = n_fluid+2; solid = channel_masks(nx, ny, 1); fluid = ~solid
    force = torch.zeros((2,ny,nx), dtype=torch.float64); force[0] = G_P
    f = torch.zeros((9,ny,nx), dtype=torch.float64); f[0] = 4./9.
    for i in range(1,9): f[i] = W9[i]
    steps = max(2500, n_fluid*200)
    for _ in range(steps): f = fused_push_pull_step(f, TAU_P, solid=solid, force=force)
    _, ux, uy = macroscopic(f, force)
    prof = ux[fluid].reshape(n_fluid, nx).mean(1)
    analytic, u_max = analytic_poiseuille(n_fluid, G_P, NU_P)
    pois[f"n{n_fluid}"] = {
        "u_max_rel_err": float(abs(prof.max()-u_max)/u_max),
        "profile_rel_l2": float((prof-analytic).norm()/analytic.norm()),
        "steps": steps,
    }
    print(f"pois n={n_fluid}:", json.dumps(pois[f"n{n_fluid}"]), flush=True)
out["poiseuille"] = pois
json.dump(out, open(os.path.join(HERE, 'audit_numbers_fast.json'), 'w'), indent=1)
print("saved audit_numbers_fast.json")
