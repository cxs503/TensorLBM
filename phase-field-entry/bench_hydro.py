"""B2: 静水平衡与寄生流（气垫/液层分层静止）"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cylinder_entry_mh import ModelH
NX, NY = 80, 160
s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6, rho_l=1.0, rho_g=0.5,
           mu_l=0.05, mu_g=0.025, sigma=0.02, eta=3.0, mobility=0.02, g_acc=1e-3, dt=0.05)
s.phi = np.where(s.Y < 30.0, -1.0, 1.0)
s.phi = np.tanh((s.Y-30.0)/s.eta)
s.enable_gas_eos(); s.eos_couple = True
# 静水压必须用**实际密度剖面**积分：气相区 dp/dy=rho_g*g，液相区 dp/dy=rho_l*g。
# 若整列按 rho_l 积分，界面上下差 0.5*g*30 的初始失衡，会直接激发出 1e-2 量级的寄生流。
rho = s.rho_g + 0.5*(s.phi+1.0)*(s.rho_l - s.rho_g)
s.p = s.pg0 + 1e-3*np.cumsum(rho, axis=0)[::-1, :]
rec, shots = [], []
for k in range(1, 1201):
    s.step()
    if k % 200 == 0:
        uc = 0.5*(s.ux[:, :-1] + s.ux[:, 1:]); vc = 0.5*(s.uy[:-1, :] + s.uy[1:, :])
        u = np.sqrt(uc**2 + vc**2)
        rec.append(dict(k=k, umax=float(u.max()), urms=float(np.sqrt((u**2).mean())),
                        p_ref=float(s.p[NX//2, :].mean())))
        print("k=%4d |u|max=%.2e |u|rms=%.2e Vgas=%.2f" % (
              k, u.max(), np.sqrt((u**2).mean()), float(np.clip((1-s.phi)*.5,0,1).sum())), flush=True)
json.dump(rec, open("mh_results/bench_hydro.json","w"), indent=1)
uc = 0.5*(s.ux[:, :-1] + s.ux[:, 1:]); vc = 0.5*(s.uy[:-1, :] + s.uy[1:, :])
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].plot([r["k"] for r in rec], [r["umax"] for r in rec], 'o-', label='max')
ax[0].plot([r["k"] for r in rec], [r["urms"] for r in rec], 's-', label='rms')
ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("|u|")
ax[0].set_title("寄生流幅值"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].imshow(s.phi, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax[1].set_title("φ (t=60)"); ax[1].set_xticks([]); ax[1].set_yticks([])
im = ax[2].imshow(np.log10(np.sqrt(uc**2+vc**2)+1e-12), origin="lower", cmap="magma", aspect="auto")
ax[2].set_title("log10|u|"); ax[2].set_xticks([]); ax[2].set_yticks([])
plt.colorbar(im, ax=ax[2], fraction=0.046)
plt.tight_layout(); plt.savefig("mh_results/bench_hydro.png", dpi=140)
print("done")
