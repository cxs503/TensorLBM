"""B13 液滴入水（drop impact on a pool）：坑深、铺展半径、气量/液量守恒"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cylinder_entry_mh import ModelH

NX, NY = 120, 110
R, Y0, YPOOL, VIMP = 10.0, 55.0, 40.0, 0.10
s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6, rho_l=1.0, rho_g=0.5,
           mu_l=0.001, mu_g=0.0005, sigma=0.02, eta=3.0, mobility=0.02, g_acc=1e-3, dt=0.05)
cx = NX/2.0
r = np.hypot(s.X-cx, s.Y-Y0)
d = np.maximum(R - r, YPOOL - s.Y)
s.phi = np.tanh(d/s.eta)
s.enable_gas_eos(); s.eos_couple = True; s.gf_dirichlet = True; s.solid_bc = 1
s.no_prepcorr = True; s.gas_relax = 0.3; s.phi_fix = True; s.phi_fix_mode = "normal"
rho = s.rho_g + 0.5*(s.phi+1)*(s.rho_l - s.rho_g)
s.p = s.pg0 + 1e-3*np.cumsum(rho, axis=0)[::-1, :]
# 初始速度只给**液滴所在的面**：若按几何区间整列赋值，液滴与池面之间的气隙
# 也被吹成 -V，气隙被压出强回流，液滴被托住不下落（实测 400 步顶部不动）。
ph = s.phi
my = np.zeros((NY+1, NX)); my[1:-1, :] = (ph[:-1, :] + ph[1:, :]) > 0.0
s.uy[:] = np.where(my, -VIMP, 0.0)
Mg0 = float(s.mg.sum()); Vl0 = float((0.5*(s.phi+1)).sum())
print("droplet  R=%.0f V=%.2f rho_ratio=2:1" % (R, VIMP), flush=True)
rec, fr = [], []
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
shots = set(int(x) for x in np.linspace(N//6, N, 6))
for k in range(1, N+1):
    s.step()
    if k % 100 == 0:
        # 坑深：池面以下被气体占据的格数（逐列），取最大；宽度：坑深>1 的列数
        gas = (s.phi < 0.0) & (s.Y < YPOOL)
        cav = gas.sum(axis=0).astype(float)
        width = int((cav > 1).sum())
        rec.append(dict(t=k*s.dt, depth=float(cav.max()) if len(cav) else 0.0,
                        width=int(width), Vl=float((0.5*(s.phi+1)).sum()),
                        Mg=float(s.mg.sum()), drift=100*(s.mg.sum()/Mg0-1)))
    if k in shots: fr.append(s.phi.copy())
    if k % 500 == 0:
        print("t=%6.1f 坑深=%.1f 宽=%d Vl漂%+.4f%% Mg漂%+.4f%%" % (
              k*s.dt, rec[-1]["depth"], rec[-1]["width"],
              100*(rec[-1]["Vl"]/Vl0-1), rec[-1]["drift"]), flush=True)
    if not np.isfinite(s.phi).all(): print("NaN", k); break
json.dump(rec, open("mh_results/droplet.json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ext = [0, NX, 0, NY]
for c, (f, tt) in enumerate(zip(fr[:3], np.linspace(N//6, 3*N//6, 3)*s.dt)):
    ax[c].imshow(f, origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax[c].set_title("phi  t=%.0f" % tt, fontsize=9)
plt.tight_layout(); plt.savefig("mh_results/droplet_frames.png", dpi=140)
print("done")
