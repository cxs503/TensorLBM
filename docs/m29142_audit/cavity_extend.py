#!/usr/bin/env python3
"""m29142: continue cavity32 from checkpoint to 60000 steps, record L2 vs Ghia at checkpoints."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import torch
torch.set_default_dtype(torch.float64)
import numpy as np
from tensorlbm.aa_fused_stream_collide import aa_fused_step

C9 = torch.tensor([(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)], dtype=torch.float64)
GHIA_U = np.array([[0,.0],[.0547,-.03717],[.0625,-.04192],[.0938,-.06376],[.1563,-.10618],[.2292,-.14950],[.3125,-.18919],[.3542,-.20649],[.5,-.23626],[.6146,-.20186],[.6875,-.15743],[.75,-.10372],[.8021,-.05653],[.8542,-.01653],[.9063,.02135],[.9375,.05185],[.9531,.07411],[.9688,.10417],[.9766,.12380],[1,.16449]])
GHIA_V = np.array([[0,.0],[.0625,.09233],[.0938,.10091],[.1094,.10272],[.1563,.09445],[.2344,.06406],[.3281,.02792],[.3906,.00523],[.4531,-.01587],[.5,-.02587],[.5469,-.03171],[.6094,-.02927],[.6797,-.01859],[.7578,-.00369],[.8125,.00960],[.8594,.02526],[.8906,.03933],[.9297,.06134],[.9609,.08486],[1,.17907]])

def profile_error(num, y_star, ref, U, interior=False):
    num = np.asarray(num, dtype=float) / U
    ys = np.asarray(y_star, dtype=float)
    vals = np.interp(ref[:, 0], ys, num)
    vals = np.where(ref[:, 0] >= ys[-1], num[-1], vals)
    sel = (ref[:, 0] > 0.0) & (ref[:, 0] < 1.0) if interior else np.ones(len(ref), bool)
    return float(np.sqrt(np.mean((vals[sel] - ref[sel, 1]) ** 2)))

L = 32; U = 0.1; tau = 0.596; n = L+2
solid = torch.zeros((n,n), dtype=torch.bool)
solid[0,:]=True; solid[-1,:]=True; solid[:,0]=True; solid[:,-1]=True
st = torch.load(os.path.join(HERE, 'ckpt_cavity32.pt'))
f, s = st['f'], st['s']
print(f"resume from s={s}", flush=True)
wt = 1; ys = (np.arange(L)+0.5)/L
MAXS = 60000; t0 = time.time()
while s < MAXS:
    if time.time() - t0 > 95: break
    s += 1
    f = aa_fused_step(f, tau, solid, u_lid=U, lid_row=-1)
    if s % 5000 == 0:
        rho_f = f.sum(0); ux_f = (f*C9[:,0].view(-1,1,1)).sum(0)/rho_f; uy_f = (f*C9[:,1].view(-1,1,1)).sum(0)/rho_f
        uxc = ux_f[wt:wt+L, n//2].numpy(); uyc = uy_f[n//2, wt:wt+L].numpy()
        print(f"s={s}: L2_u_full={profile_error(uxc,ys,GHIA_U,U):.4f} L2_v_full={profile_error(uyc,ys,GHIA_V,U):.4f} L2_u_int={profile_error(uxc,ys,GHIA_U,U,True):.4f} L2_v_int={profile_error(uyc,ys,GHIA_V,U,True):.4f}", flush=True)
        torch.save({'f': f, 's': s}, os.path.join(HERE, 'ckpt_cavity32.pt'))
print(f"PARTIAL s={s}/{MAXS}", flush=True)
