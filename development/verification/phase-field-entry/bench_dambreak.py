"""B12 溃坝（dam break）：立柱坍塌 + 前端轨迹 + 双分辨率自洽 + 质量守恒"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cylinder_entry_mh import ModelH

A = 20.0; H = 40.0
NX = int(sys.argv[1]) if len(sys.argv) > 1 else 120
NY = 60
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6, rho_l=1.0, rho_g=0.5,
           mu_l=0.001, mu_g=0.0005, sigma=0.02, eta=3.0, mobility=0.02, g_acc=1e-3, dt=0.05)
d = np.minimum(A - s.X, H - s.Y)
s.phi = np.tanh(d/s.eta)
s.enable_gas_eos(); s.eos_couple = True; s.gf_dirichlet = True; s.solid_bc = 1
s.no_prepcorr = True; s.gas_relax = 0.3; s.phi_fix = True; s.phi_fix_mode = "normal"
rho = s.rho_g + 0.5*(s.phi+1)*(s.rho_l - s.rho_g)
s.p = s.pg0 + 1e-3*np.cumsum(rho, axis=0)[::-1, :]
V0 = float(np.clip((1-s.phi)*.5, 0, 1).sum()); Mg0 = float(s.mg.sum())
print("dam break nx=%d  Vgas0=%.1f Mg0=%.2f" % (NX, V0, Mg0), flush=True)
rec, fr = [], []
shots = set(int(x) for x in np.linspace(N//6, N, 6))
for k in range(1, N+1):
    s.step()
    if k % 100 == 0:
        row = s.phi[2, :]
        idx = np.where(row > 0.0)[0]
        front = float(s.X[2, idx.max()]) if len(idx) else 0.0
        Vg = float(np.clip((1-s.phi)*.5, 0, 1).sum())
        rec.append(dict(t=k*s.dt, front=front, Vg=Vg, Mg=float(s.mg.sum()),
                        drift=100*(s.mg.sum()/Mg0-1)))
    if k in shots: fr.append(s.phi.copy())
    if k % 1000 == 0:
        print("t=%6.1f front=%6.2f Vg=%.2f Mg漂%+.4f%%" % (k*s.dt, rec[-1]["front"], rec[-1]["Vg"], rec[-1]["drift"]), flush=True)
    if not np.isfinite(s.phi).all(): print("NaN", k); break
json.dump(rec, open("mh_results/dambreak_%d.json" % NX, "w"), indent=1)
if True:
    pass
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ext = [0, NX, 0, NY]
for c, (f, tt) in enumerate(zip(fr[:3], np.linspace(N//6, 3*N//6, 3)*s.dt)):
    ax[c].imshow(f, origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax[c].set_title("phi  t=%.0f" % tt, fontsize=9)
plt.tight_layout(); plt.savefig("mh_results/dambreak_nx%d_frames.png" % NX, dpi=140)
print("done")
