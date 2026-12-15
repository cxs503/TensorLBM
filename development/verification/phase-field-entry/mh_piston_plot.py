"""活塞压缩的云图：phi / rho_g / p_g 场 + 曲线。参数与 mh_piston_gf.py 完全一致。"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/user/Doubao/chats/38459917648908034')
from cylinder_entry_mh import ModelH

NX, NY, YI, YL, UL = 6, 100, 20.0, 70.0, 0.06
s = ModelH(nx=NX, ny=NY, radius=0., depth=2*NY, y_start=1e6,
           rho_l=1.0, rho_g=0.5, mu_l=0.02, mu_g=0.01, sigma=0.0,
           eta=3.0, mobility=0.0, g_acc=0.0, dt=0.05)
s.phi = np.tanh((s.Y - YI) / s.eta)
s.enable_gas_eos(); s.p[:] = s.pg0
s.eos_couple = True; s.gf_dirichlet = True; s.solid_bc = 1
s.no_prepcorr = True; s.gas_relax = 0.3
s.phi_fix = True; s.phi_fix_mode = "normal"
s.set_lid(YL, -UL)
s.uy[:] = np.where(np.arange(s.uy.shape[0])[:, None] >= YI, -UL, 0.0)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
shots = [0, 800, 1600, 2400, 3200, 4000]
frames, hist = [], []
V0 = float(np.clip((1 - s.phi) * 0.5, 0, 1).sum()); p0 = s.pg0

def save():
    fg = np.clip((1 - s.phi) * 0.5, 0, 1); d = fg > 0.7
    frames.append(dict(t=s.t*s.dt, phi=s.phi.copy(), rg=s.rho_g.copy(),
                       pg=s.pg.copy(), chi=s.chi.copy(), lid=s.lid_y, V=float(fg.sum())))
    # 压力用 EOS 的严格体积平均 cg2*Mg/V（纯气相掩膜平均会因界面带 fg 缩小而偏低 3%）
    pM = float(s.pg0 * ((s.mg.sum() / max(float(fg.sum()), 1e-9)) / s.rho_g0))
    hist.append((s.t*s.dt, float(fg.sum()), pM,
                 float((s.mg[d]/fg[d]).mean()) if d.any() else np.nan))

save()
for k in range(1, N+1):
    s.step()
    if k in shots: save()
    if not np.isfinite(s.uy).all(): print("NaN at", k); break
    if k % 200 == 0:
        fg_ = np.clip((1 - s.phi) * 0.5, 0, 1); co = fg_ > 0.9
        print("t=%.1f V=%.2f pg=%.5f lid=%.2f | 气相 rho_g: min %.4f max %.4f 极差/均值 %.1f%%" % (
            s.t*s.dt, hist[-1][1], hist[-1][2], s.lid_y,
            s.rho_g[co].min(), s.rho_g[co].max(),
            100*(s.rho_g[co].max()-s.rho_g[co].min())/s.rho_g[co].mean()))
json.dump(dict(V0=V0, p0=p0, n=len(frames)), open("mh_results/piston_cloud.json", "w"))

# ---- 图：3 行（phi / rho_g / p_g）× 3 列（t=0, 中, 末） + 底部曲线
use = [frames[0], frames[len(frames)//2], frames[-1]]
fig, ax = plt.subplots(4, 3, figsize=(10.8, 12.0))
# 界面带里 rho_g=mg/max(fg,0.02) 是噪声（不是物理），云图只画纯气相 fg>0.6
def gas_only(fr, key):
    fg = np.clip((1 - fr["phi"]) * 0.5, 0, 1)
    return np.where(fg > 0.6, fr[key], np.nan)
rg_lo = min(np.nanmin(gas_only(f, "rg")) for f in use)
rg_hi = max(np.nanmax(gas_only(f, "rg")) for f in use)
pg_lo = min(np.nanmin(gas_only(f, "pg")) for f in use) * 1e3
pg_hi = max(np.nanmax(gas_only(f, "pg")) for f in use) * 1e3
print("气相 rho_g 范围 %.4f~%.4f  p_g 范围 %.3f~%.3f (x1e-3)" % (rg_lo, rg_hi, pg_lo, pg_hi))
for c, fr in enumerate(use):
    ext = [0, NX, 0, NY]
    im0 = ax[0, c].imshow(fr["phi"], origin="lower", extent=ext, cmap="RdBu_r",
                          vmin=-1, vmax=1, aspect="auto")
    ax[0, c].imshow(np.where(fr["chi"] > 0.5, 1, np.nan), origin="lower", extent=ext,
                    cmap="Greys", vmin=0, vmax=3, aspect="auto")
    ax[0, c].set_title("t=%.0f  phi（黑=活塞）" % fr["t"])
    im1 = ax[1, c].imshow(gas_only(fr, "rg"), origin="lower", extent=ext, cmap="viridis",
                          vmin=rg_lo, vmax=rg_hi, aspect="auto")
    ax[1, c].set_title("t=%.0f  rho_g（仅纯气相）" % fr["t"])
    im2 = ax[2, c].imshow(gas_only(fr, "pg") * 1000, origin="lower", extent=ext,
                          cmap="magma", vmin=pg_lo, vmax=pg_hi, aspect="auto")
    ax[2, c].set_title("t=%.0f  p_g x1e-3" % fr["t"])
    for r in range(3):
        ax[r, c].set_xlabel("x"); ax[r, c].set_ylabel("y")
    plt.colorbar(im0, ax=ax[0, c], fraction=0.046)
    plt.colorbar(im1, ax=ax[1, c], fraction=0.046)
    plt.colorbar(im2, ax=ax[2, c], fraction=0.046)
h = np.array(hist)
a = ax[3, 0]
a.plot(h[:, 0], h[:, 1], "b-", label="V_gas")
a.set_xlabel("t"); a.set_ylabel("V_gas", color="b")
a2 = a.twinx(); a2.plot(h[:, 0], h[:, 2]/p0, "r-", label="p_g/p0")
a2.set_ylabel("p_g/p0", color="r")
a.set_title("V 与 p（同轴归一）")
a = ax[3, 1]
a.plot(h[:, 0], h[:, 2], "r-"); a.set_xlabel("t"); a.set_ylabel("p_g")
a.set_title("p_g(t)  末态 p/p0=%.3f" % (h[-1, 2]/p0))
a = ax[3, 2]
a.plot(h[:, 0], V0/h[:, 1], "k--", label="p0V0/V")
a.plot(h[:, 0], h[:, 2]/p0, "r-", label="p/p0")
a.legend(); a.set_xlabel("t"); a.set_title("等温关系检验")
plt.tight_layout()
plt.savefig("mh_results/piston_cloud.png", dpi=110)
print("末态 V/V0=%.3f p/p0=%.3f" % (h[-1, 1]/V0, h[-1, 2]/p0))
print("saved mh_results/piston_cloud.png")
