"""圆柱入水（按无量纲数设定）: python3 mh_entry_case.py <steps> <tag> <v0> <nu_l> <sigma> <rhog>
   Fr = v0/sqrt(gD)   Re = v0*D/nu_l   We = rho v0^2 D/sigma   Bo = We/Fr^2
   输出: mh_results/<tag>/ cloud.png curves.png events.json fields.npz
"""
import numpy as np, os, json, time, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from mh_run import build, hydrostatic

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
TAG = sys.argv[2] if len(sys.argv) > 2 else "entry_bench"
V0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
NUL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.004
SIG = float(sys.argv[5]) if len(sys.argv) > 5 else 0.008
RHOG = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
OUT = os.path.join("mh_results", TAG); os.makedirs(OUT, exist_ok=True)

s = build(1, sigma=SIG, dt=0.05, rho_g=RHOG, nu_g=NUL, eta=4.0, mu_l=NUL)
s.pen = 1.0; s.sharp_body = True; s.rho_solid = 3.0; s.fsmooth = True
D = 2 * s.R
s.cy = s.depth + s.R + 4.0; s._refresh_body()
s.vy = -V0; s.p = hydrostatic(s); s.phi0 = s.liquid_volume()
s.enable_gas_eos(); s.eos_couple = True; s.gf_dirichlet = True
s.solid_bc = 1; s.no_prepcorr = True; s.gas_relax = 0.3
s.phi_fix = True; s.phi_fix_mode = "normal"
Fr = V0 / np.sqrt(s.g_acc * D); Re = V0 * D / NUL
We = 1.0 * V0 * V0 * D / SIG; Bo = We / Fr ** 2
print("NX=%d NY=%d R=%.0f D=%.0f nu_l=%.4f sigma=%.4f rho_g=%.2f | Fr=%.2f Re=%.0f We=%.1f Bo=%.1f"
      % (s.nx, s.ny, s.R, D, NUL, SIG, RHOG, Fr, Re, We, Bo), flush=True)

rec = []; snap = {}
snap_t = set(int(x) for x in np.linspace(STEPS // 9, STEPS, 9))
t0 = time.time()
for k in range(1, STEPS + 1):
    s.step()
    do = (k % 100 == 0)
    if do:
        fg = np.clip((1 - s.phi) * 0.5, 0, 1)
        lab, nl = ndi.label(fg > 0.6)
        pock = []
        for i in range(1, nl + 1):
            m = lab == i
            if m.sum() < 20 or m[-3:, :].any():
                continue
            pock.append((int(m.sum()), float(s.pg[m].mean()), m))
        r = dict(t=round(k * s.dt, 2), cy=round(s.cy, 3), vy=round(s.vy, 5),
                 Fy=round(s.fy, 5), n=len(pock),
                 Vp=max([p[0] for p in pock]) if pock else 0,
                 pp=round(max([p[1] for p in pock]), 6) if pock else None,
                 Vg=round(float(fg.sum()), 1), Mg=round(float(s.mg.sum()), 3),
                 drift=round(s.mass_drift(), 4),
                 pM=round(float(s.pg0 * ((s.mg.sum() / max(float(fg.sum()), 1e-9)) / s.rho_g0)), 6))
        rec.append(r)
        print("t=%6.1f cy=%7.2f vy=%+.4f Fy=%+.4f n=%d Vp=%d p=%.5f(%.3f) Vg=%.1f Mg=%.2f drift=%+.3f%% [%ds]" %
              (r['t'], r['cy'], r['vy'], r['Fy'], r['n'], r['Vp'],
               -1 if r['pp'] is None else r['pp'], -1 if r['pp'] is None else r['pp'] / s.pg0,
               r['Vg'], r['Mg'], r['drift'], time.time() - t0), flush=True)
    if k in snap_t:
        snap[k] = (s.phi.copy(), s.rho_g.copy(), s.pg.copy())
np.savez(os.path.join(OUT, 'fields.npz'),
         **{"phi_%d" % k: v[0] for k, v in snap.items()},
         **{"rg_%d" % k: v[1] for k, v in snap.items()},
         **{"pg_%d" % k: v[2] for k, v in snap.items()},
         T=np.array([k * s.dt for k in sorted(snap)]), K=np.array(sorted(snap)))
json.dump(rec, open(os.path.join(OUT, 'events.json'), 'w'), indent=1)
print("done %.0fs" % (time.time() - t0))
