#!/usr/bin/env python3
"""m29142 board-audit: independent repro of m22139 heavy cases (Cavity L=32, TG scale 2/4)."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import torch
torch.set_default_dtype(torch.float64)
import numpy as np

from tensorlbm.aa_fused_stream_collide import aa_fused_stream_collide, aa_fused_step
from tensorlbm.fused_push_pull import taylor_green_fields, equilibrium_upstream, tau_from_nu, tg_l2_errors

C9 = torch.tensor([(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)], dtype=torch.float64)
W9 = [4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36]

GHIA_U = np.array([[0,.0],[.0547,-.03717],[.0625,-.04192],[.0938,-.06376],[.1563,-.10618],[.2292,-.14950],[.3125,-.18919],[.3542,-.20649],[.5,-.23626],[.6146,-.20186],[.6875,-.15743],[.75,-.10372],[.8021,-.05653],[.8542,-.01653],[.9063,.02135],[.9375,.05185],[.9531,.07411],[.9688,.10417],[.9766,.12380],[1,.16449]])
GHIA_V = np.array([[0,.0],[.0625,.09233],[.0938,.10091],[.1094,.10272],[.1563,.09445],[.2344,.06406],[.3281,.02792],[.3906,.00523],[.4531,-.01587],[.5,-.02587],[.5469,-.03171],[.6094,-.02927],[.6797,-.01859],[.7578,-.00369],[.8125,.00960],[.8594,.02526],[.8906,.03933],[.9297,.06134],[.9609,.08486],[1,.17907]])

def profile_error(numeric_lattice, y_star, ref, U, interior=False):
    num = np.asarray(numeric_lattice, dtype=float) / U
    ys = np.asarray(y_star, dtype=float)
    vals = np.interp(ref[:, 0], ys, num)
    vals = np.where(ref[:, 0] >= ys[-1], num[-1], vals)
    sel = (ref[:, 0] > 0.0) & (ref[:, 0] < 1.0) if interior else np.ones(len(ref), bool)
    return float(np.sqrt(np.mean((vals[sel] - ref[sel, 1]) ** 2)))

out = {}

# --- Cavity L=32 (same recipe as run_validation.py) ---
L = 32; U = 0.1; Re = 100.; tau = 0.5 + 3.*(U*L/Re); nu = (tau-0.5)/3.; n = L+2
solid = torch.zeros((n,n), dtype=torch.bool)
solid[0,:]=True; solid[-1,:]=True; solid[:,0]=True; solid[:,-1]=True
fluid = ~solid
f = torch.zeros((9,n,n)); f[0]=4./9.
for i in range(1,9): f[i]=W9[i]
max_steps = max(20000, L*500); monitor = 2000; ramp = 2000; min_steps = 20000
t0 = time.time(); converged_at = None; prev_u = None; stable_hits = 0; s = 0
for s in range(1, max_steps+1):
    u_lid = U*min(1., s/ramp) if ramp else U
    f = aa_fused_step(f, tau, solid, u_lid=u_lid, lid_row=-1)
    if s % monitor == 0:
        rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
        u = np.stack([ux_f.numpy(), uy_f.numpy()])
        res = float("nan") if prev_u is None else float(np.abs(u-prev_u).max()/U)
        if s >= min_steps and np.isfinite(res) and res < 1e-8:
            stable_hits += 1
            if stable_hits >= 2: converged_at = s; break
        else:
            stable_hits = 0
elapsed = time.time()-t0
rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
wt = 1; ys = (np.arange(L)+0.5)/L
uxc = ux_f[wt:wt+L, n//2].numpy(); uyc = uy_f[n//2, wt:wt+L].numpy()
out["cavity_L32"] = {
    "tau": tau, "nu": nu, "steps_run": s, "converged_at": converged_at, "elapsed_s": elapsed,
    "L2_u_full": profile_error(uxc, ys, GHIA_U, U),
    "L2_v_full": profile_error(uyc, ys, GHIA_V, U),
    "L2_u_interior": profile_error(uxc, ys, GHIA_U, U, interior=True),
    "L2_v_interior": profile_error(uyc, ys, GHIA_V, U, interior=True),
}
print("CAVITY_L32:", json.dumps(out["cavity_L32"]), flush=True)

# --- Taylor-Green scale 2 (NX=64, 800 steps) and scale 4 (NX=128, 3200 steps) ---
nu = 1./6.; tau = tau_from_nu(nu); u_max = 0.02; rho0 = 1.0
for scale in [2, 4]:
    nx = 32*scale; ny = nx; nsteps = 200*scale*scale; nsave = 50*scale*scale
    rho, ux, uy = taylor_green_fields(ny, nx, u_max=u_max, nu=nu, rho0=rho0, t=0)
    f = equilibrium_upstream(rho, ux, uy); t0 = time.time(); samples = []
    for nstep in range(nsteps):
        f = aa_fused_stream_collide(f, tau)
        if (nstep+1) % nsave == 0:
            rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
            err = tg_l2_errors(rho_f, ux_f, uy_f, nx=nx, ny=ny, u_max=u_max, nu=nu, t=nstep+1, rho0=rho0)
            samples.append({'t': nstep+1, **{k: float(v) for k, v in err.items()}})
    final = samples[-1]
    out[f"tg_scale{scale}"] = {"NX": nx, "nsteps": nsteps, "elapsed_s": time.time()-t0, "final_errors": final}
    print(f"TG_SCALE{scale}:", json.dumps(out[f"tg_scale{scale}"]), flush=True)

with open(os.path.join(HERE, 'repro_heavy_result.json'), 'w') as fp:
    json.dump(out, fp, indent=2)
print("DONE", flush=True)
