"""入水云图：phi / rho_g / p 三联 ×3 帧 + 底排曲线（cy、vy/Fy、Vg/p_in）"""
import numpy as np, os, json, time, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mh_run import build, hydrostatic, pockets

OUT = "mh_results/" + (sys.argv[2] if len(sys.argv) > 2 else "entry_cloud")
os.makedirs(OUT, exist_ok=True)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 14000
s = build(1, sigma=0.02, dt=0.05, rho_g=0.5, nu_g=0.02, eta=4.0)
s.pen = 1.0; s.sharp_body = True; s.rho_solid = 3.0; s.fsmooth = True
s.cy = 70 + 10 + 2.0; s._refresh_body(); s.p = hydrostatic(s); s.phi0 = s.liquid_volume()
s.enable_gas_eos(); s.eos_couple = True; s.gf_dirichlet = True
s.solid_bc = 1; s.no_prepcorr = True; s.gas_relax = 0.3
s.phi_fix = True; s.phi_fix_mode = "normal"
print("入水云图 NX=%d NY=%d R=%.1f rho_s=3 sigma=%.3f" % (s.nx, s.ny, s.R, s.sigma), flush=True)
snap = sorted(set(int(x) for x in np.linspace(STEPS // 9, STEPS, 9)))
F, Rr, P, T = [], [], [], []
rec = []
t0 = time.time()
for k in range(1, STEPS + 1):
    s.step()
    if k % 500 == 0 or k in snap:
        fg = np.clip((1 - s.phi) * 0.5, 0, 1)
        d = fg > 0.7
        pk = pockets(s, phi_cut=-0.4, min_cells=4)
        pin = float(s.pg[d].mean()) if d.any() else float('nan')
        rec.append(dict(t=round(k*s.dt, 2), cy=round(s.cy, 3), vy=round(s.vy, 6),
                        Fy=round(s.fy, 5), npocket=len(pk), Vgas=round(float(fg.sum()), 2),
                        Mg=round(float(s.mg.sum()), 3), p_in=None if pin != pin else round(pin, 6),
                        pM=round(float(s.pg0*((s.mg.sum()/max(float(fg.sum()),1e-9))/s.rho_g0)), 6),
                        drift=round(s.mass_drift(), 4), umax=round(float(np.abs(s.uy).max()), 4)))
        if k % 100 == 0:
            print("t=%6.1f cy=%7.2f vy=%+.4f Fy=%+.4f n=%d p_in=%s Vg=%.1f Mg=%.2f drift=%+.3f%% umax=%.3f [%ds]" %
                  (k*s.dt, s.cy, s.vy, s.fy, len(pk), "%.4f" % pin if pin == pin else "-",
                   rec[-1]["Vgas"], rec[-1]["Mg"], rec[-1]["drift"], rec[-1]["umax"], time.time()-t0), flush=True)
    if k in snap:
        F.append(s.phi.copy()); Rr.append(s.rho_g.copy()); P.append(s.pg.copy()); T.append(k*s.dt)
np.savez(os.path.join(OUT, "fields.npz"), F=np.array(F), R=np.array(Rr), P=np.array(P), T=np.array(T))
json.dump(rec, open(os.path.join(OUT, "events.json"), "w"), indent=1)

n = len(T)
fig, axs = plt.subplots(3, n, figsize=(2.15*n, 8.4))
for j in range(n):
    for i, (arr, cm, tt, vmn, vmx) in enumerate([
            (F[j], "RdBu_r", "phi", -1, 1),
            (Rr[j], "viridis", "rho_g", None, None),
            (P[j]*1e3, "magma", "p_g x1e3", None, None)]):
        ax = axs[i, j]
        im = ax.imshow(arr, origin="lower", cmap=cm, vmin=vmn, vmax=vmx)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title("t=%.0f" % tt, fontsize=9)
        if j == 0: ax.set_ylabel(tt and "", fontsize=8)
        if j == n-1: plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        ax.axhline(70, color="w", lw=.3, ls=":")
axs[0, 0].set_ylabel("phi", fontsize=9); axs[1, 0].set_ylabel("rho_g", fontsize=9)
axs[2, 0].set_ylabel("p_g", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "cloud.png"), dpi=150); plt.close()

rr = [r for r in rec]
tt = np.array([r["t"] for r in rr])
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
axs[0].plot(tt, [r["cy"] for r in rr], "o-", ms=3); axs[0].axhline(70, ls=":", c="k")
axs[0].set_xlabel("t"); axs[0].set_ylabel("cy"); axs[0].set_title("body centre")
axs[1].plot(tt, [r["vy"] for r in rr], "o-", ms=3, label="vy")
ax2 = axs[1].twinx(); ax2.plot(tt, [r["Fy"] for r in rr], "s--", ms=3, c="r", label="Fy")
axs[1].set_xlabel("t"); axs[1].legend(loc="upper left", fontsize=7); ax2.legend(loc="upper right", fontsize=7)
axs[1].set_title("vy / Fy")
axs[2].plot(tt, [r["Vgas"] for r in rr], "o-", ms=3, label="V_gas")
ax3 = axs[2].twinx()
ax3.plot(tt, [r["pM"] for r in rr], "s--", ms=3, c="g", label="p_M")
ax3.plot(tt, [r["p_in"] if r["p_in"] else np.nan for r in rr], "^:", ms=3, c="m", label="p_in")
axs[2].set_xlabel("t"); axs[2].legend(loc="upper left", fontsize=7); ax3.legend(loc="upper right", fontsize=7)
axs[2].set_title("V_gas / p")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "curves.png"), dpi=150)
print("done %.0fs" % (time.time()-t0))
