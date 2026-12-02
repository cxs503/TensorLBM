#!/usr/bin/env python3
"""m29142 board-audit: chunked repro (each invocation <= ~100s of stepping, checkpointed).
Usage: python3 repro_chunked.py <case>   case in {cavity32, tg2, tg4}
"""
import sys, os, json, time, glob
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

def profile_error(num, y_star, ref, U, interior=False):
    num = np.asarray(num, dtype=float) / U
    ys = np.asarray(y_star, dtype=float)
    vals = np.interp(ref[:, 0], ys, num)
    vals = np.where(ref[:, 0] >= ys[-1], num[-1], vals)
    sel = (ref[:, 0] > 0.0) & (ref[:, 0] < 1.0) if interior else np.ones(len(ref), bool)
    return float(np.sqrt(np.mean((vals[sel] - ref[sel, 1]) ** 2)))

case = sys.argv[1]
TIME_BUDGET = 95.0  # seconds of stepping per invocation
t_start = time.time()

def ckpt_path(): return os.path.join(HERE, f'ckpt_{case}.pt')
def done_path(): return os.path.join(HERE, f'done_{case}.json')

if os.path.exists(done_path()):
    print(json.dumps(json.load(open(done_path())))); sys.exit(0)

if case == 'cavity32':
    L = 32; U = 0.1; Re = 100.; tau = 0.5 + 3.*(U*L/Re); n = L+2
    solid = torch.zeros((n,n), dtype=torch.bool)
    solid[0,:]=True; solid[-1,:]=True; solid[:,0]=True; solid[:,-1]=True
    fluid = ~solid
    if os.path.exists(ckpt_path()):
        st = torch.load(ckpt_path()); f, s = st['f'], st['s']
    else:
        f = torch.zeros((9,n,n)); f[0]=4./9.
        for i in range(1,9): f[i]=W9[i]
        s = 0
    max_steps = max(20000, L*500); ramp = 2000
    while s < max_steps:
        if time.time() - t_start > TIME_BUDGET: break
        s += 1
        u_lid = U*min(1., s/ramp)
        f = aa_fused_step(f, tau, solid, u_lid=u_lid, lid_row=-1)
        if s % 2500 == 0:
            torch.save({'f': f, 's': s}, ckpt_path())
    if s >= max_steps:
        rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
        wt = 1; ys = (np.arange(L)+0.5)/L
        uxc = ux_f[wt:wt+L, n//2].numpy(); uyc = uy_f[n//2, wt:wt+L].numpy()
        res = {"case": case, "tau": tau, "nu": (tau-0.5)/3., "steps_run": s,
               "L2_u_full": profile_error(uxc, ys, GHIA_U, U),
               "L2_v_full": profile_error(uyc, ys, GHIA_V, U),
               "L2_u_interior": profile_error(uxc, ys, GHIA_U, U, interior=True),
               "L2_v_interior": profile_error(uyc, ys, GHIA_V, U, interior=True)}
        json.dump(res, open(done_path(), 'w'), indent=1)
        print("DONE", json.dumps(res)); sys.exit(0)
    torch.save({'f': f, 's': s}, ckpt_path())
    print(f"PARTIAL s={s}/{max_steps}")
else:
    scale = int(case[2]); nu = 1./6.; tau = tau_from_nu(nu); u_max = 0.02; rho0 = 1.0
    nx = 32*scale; ny = nx; nsteps = 200*scale*scale; nsave = 50*scale*scale
    if os.path.exists(ckpt_path()):
        st = torch.load(ckpt_path()); f, s = st['f'], st['s']
    else:
        rho, ux, uy = taylor_green_fields(ny, nx, u_max=u_max, nu=nu, rho0=rho0, t=0)
        f = equilibrium_upstream(rho, ux, uy); s = 0
    while s < nsteps:
        if time.time() - t_start > TIME_BUDGET: break
        s += 1
        f = aa_fused_stream_collide(f, tau)
        if s % 1000 == 0:
            torch.save({'f': f, 's': s}, ckpt_path())
    if s >= nsteps:
        rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
        err = tg_l2_errors(rho_f, ux_f, uy_f, nx=nx, ny=ny, u_max=u_max, nu=nu, t=s, rho0=rho0)
        res = {"case": case, "NX": nx, "nsteps": s, "final_errors": {k: float(v) for k, v in err.items()}}
        json.dump(res, open(done_path(), 'w'), indent=1)
        print("DONE", json.dumps(res)); sys.exit(0)
    torch.save({'f': f, 's': s}, ckpt_path())
    print(f"PARTIAL s={s}/{nsteps}")
