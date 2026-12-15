"""气泡上浮：云图（φ / ρ_g / p_g）与压力曲线。与 mh_bubble.py 同一套参数。"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/user/Doubao/chats/38459917648908034')
from cylinder_entry_mh import ModelH

NX, NY, R, BY = 100, 190, 10.0, 50.0
SIG, RHOG, GRAV, DT = 0.02, 0.5, 1e-3, 0.05
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
s = ModelH(nx=NX, ny=NY, radius=0.0, depth=2*NY, y_start=1e6,
           rho_l=1.0, rho_g=RHOG, mu_l=0.1, mu_g=0.05, sigma=SIG,
           eta=3.0, mobility=0.02, g_acc=GRAV, dt=DT)
cx, cy = NX/2.0, BY
s.phi = np.tanh((np.hypot(s.X-cx, s.Y-cy) - R)/s.eta)
s.enable_gas_eos()
# 静水压初始化（气相加 p_g0）
s.p = s.pg0 + 1.0*GRAV*(2*NY - s.Y)
s.eos_couple = True
frames, hist = [], []
shots = set(int(x) for x in np.linspace(0, N, 6))

def grab():
    fg = np.clip((1-s.phi)*0.5, 0, 1)
    frames.append(dict(phi=s.phi.copy(), rg=s.rho_g.copy(), pg=s.pg.copy(),
                       pl=s.p.copy(), fg=fg, t=s.t*DT))
    m = fg > 0.5
    ytot = (s.phi*m).sum()
    yy = (s.Y*m).sum()/max(m.sum(),1)
    d = fg > 0.7
    hist.append((s.t*DT, float(yy), float(fg.sum()),
                 float(s.pg[d].mean()) if d.any() else np.nan,
                 float(s.p[fg < 0.3].mean()) if (fg < 0.3).any() else np.nan))

grab()
for k in range(1, N+1):
    s.step()
    if k in shots: grab()
    if k % 500 == 0:
        fg = np.clip((1-s.phi)*0.5, 0, 1)
        print("t=%.1f V=%.2f yc=%.2f p_g=%.5f p_l=%.5f [%d]" % (
            s.t*DT, fg.sum(), hist[-1][1], hist[-1][3], hist[-1][4], k), flush=True)
fig = plt.figure(figsize=(11, 12))
gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1.1], hspace=0.35, wspace=0.28)
use = [frames[0], frames[len(frames)//2], frames[-1]]
for c, fr in enumerate(use):
    ext = [0, NX, 0, NY]
    ax = fig.add_subplot(gs[0, c])
    im = ax.imshow(fr["phi"], origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_title("φ   t=%.0f" % fr["t"], fontsize=9); plt.colorbar(im, ax=ax, fraction=0.046)
    fgm = np.where(fr["fg"] > 0.6, fr["rg"], np.nan)
    ax = fig.add_subplot(gs[1, c])
    im = ax.imshow(fgm, origin="lower", extent=ext, cmap="viridis", vmin=RHOG*0.95,
                   vmax=max(RHOG*1.05, np.nanmax(fgm)), aspect="auto")
    ax.set_title("ρ_g（纯气相）t=%.0f" % fr["t"], fontsize=9); plt.colorbar(im, ax=ax, fraction=0.046)
    pgm = np.where(fr["fg"] > 0.6, fr["pg"]*1e3, np.nan)
    ax = fig.add_subplot(gs[2, c])
    im = ax.imshow(pgm, origin="lower", extent=ext, cmap="magma", aspect="auto")
    ax.set_title("p_g×10³（纯气相）t=%.0f" % fr["t"], fontsize=9); plt.colorbar(im, ax=ax, fraction=0.046)
ax = fig.add_subplot(gs[3, 0])
h = np.array(hist)
ax.plot(h[:, 0], h[:, 1], 'o-', ms=3, label='bubble centre y')
ax.set_xlabel("t"); ax.set_ylabel("y_c"); ax.set_title("上浮轨迹", fontsize=9); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax = fig.add_subplot(gs[3, 1])
ax.plot(h[:, 0], h[:, 2], 'o-', ms=3, color='tab:green')
ax.set_xlabel("t"); ax.set_ylabel("V_gas"); ax.set_title("气相体积", fontsize=9); ax.grid(alpha=.3)
ax = fig.add_subplot(gs[3, 2])
ax.plot(h[:, 0], h[:, 3], 'o-', ms=3, label='p_g (EOS)')
ax.plot(h[:, 0], h[:, 4], 's-', ms=3, label='p_liq (mean)')
ax.set_xlabel("t"); ax.set_ylabel("p"); ax.set_title("气/液压力", fontsize=9); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.suptitle("气泡上浮（R=10, 2:1, σ=0.02, g=1e-3）气相压力由逐格 EOS 给出", fontsize=11)
os.makedirs("mh_results/bubcloud", exist_ok=True)
plt.savefig("mh_results/bubcloud/cloud.png", dpi=140, bbox_inches="tight")
np.savez("mh_results/bubcloud/data.npz", hist=h)
print("saved")
