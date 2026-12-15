"""圆柱入水 + 气囊闭合压缩：活塞那套记账（局部 EOS / gf_dirichlet / 动壁 / 液相体积守恒）
搬到真正的入水算例上。验收：气囊闭合后 V_gas 缩小 -> 逐格 p=cg2*rho_g 抬升，Mg 守恒。
"""
import numpy as np, os, json, time, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mh_run import build, hydrostatic, pockets

OUT = "mh_results/" + (sys.argv[2] if len(sys.argv) > 2 else "entry_gas"); os.makedirs(OUT, exist_ok=True)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
s = build(1, sigma=0.02, dt=0.05, rho_g=0.5, nu_g=0.02, eta=4.0)
s.pen = 1.0; s.sharp_body = True; s.rho_solid = 3.0; s.fsmooth = True
s.cy = 70 + 10 + 2.0; s._refresh_body(); s.p = hydrostatic(s); s.phi0 = s.liquid_volume()
# 气相真算 + 活塞路线那一整套
s.enable_gas_eos(); s.eos_couple = True; s.gf_dirichlet = True
s.solid_bc = 1; s.no_prepcorr = True; s.gas_relax = 0.3
s.phi_fix = True; s.phi_fix_mode = "normal"
print("入水+气相EOS rho_s=3 2:1 sigma=0.02 mu_g=%.3f sharp phi_fix=normal" % s.mu_g, flush=True)
frames, ft, rec = [], [], []
snap = set(int(x) for x in np.linspace(STEPS // 10, STEPS, 9))
t0 = time.time()
for k in range(1, STEPS + 1):
    s.step()
    if k in snap:
        fg = np.clip((1 - s.phi) * 0.5, 0, 1)
        frames.append(s.phi.copy()); ft.append(k * s.dt)
        pk = pockets(s, phi_cut=-0.4, min_cells=4)
        d = fg > 0.7
        pin = float(s.pg[d].mean()) if d.any() else float("nan")
        rec.append(dict(t=k * s.dt, cy=round(s.cy, 3), vy=round(s.vy, 6),
                        drift=round(s.mass_drift(), 4), npocket=len(pk),
                        p_in=None if pin != pin else round(pin, 5),
                        pM=round(float(s.pg0 * ((s.mg.sum() / max(float(fg.sum()), 1e-9)) / s.rho_g0)), 6),
                        Vgas=round(float(fg.sum()), 3), Mg=round(float(s.mg.sum()), 4),
                        Fy=round(s.fy, 5)))
        print("t=%6.1f cy=%7.2f vy=%+.4f Fy=%+.4f drift=%+.3f%% n=%d p_in=%s pM=%.5f Vg=%.1f Mg=%.3f [%ds]" %
              (k * s.dt, s.cy, s.vy, s.fy, s.mass_drift(), len(pk),
               "%.4f" % pin if pin == pin else "-", rec[-1]["pM"], rec[-1]["Vgas"], rec[-1]["Mg"],
               time.time() - t0), flush=True)
np.savez(os.path.join(OUT, "data.npz"), frames=np.array(frames), ft=np.array(ft))
json.dump(rec, open(os.path.join(OUT, "events.json"), "w"), indent=1)
fig, axs = plt.subplots(3, 3, figsize=(11, 11))
for i, (f, tt) in enumerate(zip(frames, ft)):
    ax = axs.ravel()[i]; ax.imshow(f, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title("t=%.0f" % tt, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax.axhline(70, color="k", lw=.3, ls=":")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "frames.png"), dpi=140)
print("done %.0fs" % (time.time() - t0))
