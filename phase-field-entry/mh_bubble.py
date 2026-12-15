"""水下气泡上浮 —— Model H 相场（Cahn-Hilliard + Navier-Stokes + CSF 表面张力）

为什么用相场：气泡是"闭合弯曲界面"，自由液面法(Körner 单层)在这个拓扑上
有 ∝1/R 的系统偏差（见 fs_results/SUMMARY_bubble_valid.txt），必漂。
相场用连续的 phi 描述界面，质量/体积严格守恒，曲率进入化学势和 CSF 力，
不存在"界面格整格翻转"的问题；浮力也自动出来（重力按 rho(phi) g 施加，
气腔里少掉的那份重量就是净浮力，不需要 ghost-fluid 补）。

出口指标（全部可独立核对）：
  1. 体积守恒：R 随时间的变化（相场应严格守恒，漂移只来自 CH 的数值耗散）
  2. 上浮匀速：cy 线性、终端速度 V_t
  3. Laplace：p_out - p_in 应等于 sigma/R
  4. 压力随深度变：p_in 是否跟着静水压力走
"""
import numpy as np, os, sys, json, time
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
from cylinder_entry_mh import ModelH
from mh_run import hydrostatic

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
TAG = sys.argv[2] if len(sys.argv) > 2 else "bub1"
NX, NY = int(os.environ.get("NX", 120)), int(os.environ.get("NY", 230))
RB = float(os.environ.get("RB", 12))
BY = float(os.environ.get("BY", 55))
SIG = float(os.environ.get("SIG", 0.02))
RHOG = float(os.environ.get("RHOG", 0.1))
G = float(os.environ.get("GRAV", 5e-4))
DT = float(os.environ.get("DT", 0.05))
OUT = "mh_results/" + TAG; os.makedirs(OUT, exist_ok=True)
print("=== 相场气泡上浮 nx=%d ny=%d R=%.0f y=%.0f sigma=%.3f rho_g=%.2f g=%.1e ==="
      % (NX, NY, RB, BY, SIG, RHOG, G), flush=True)

s = ModelH(nx=NX, ny=NY, radius=0.0, depth=2.0 * NY, y_start=1e6,
           rho_l=1.0, rho_g=RHOG, mu_l=0.1, mu_g=RHOG * 0.5,
           sigma=SIG, eta=3.0, mobility=0.02, rho_solid=3.0,
           g_acc=G, v0=0.0, dt=DT, verbose=False)
# 全液体 + 一个球形气泡：phi=+1 液体，-1 气体
phi_liq = np.ones_like(s.phi)
r = np.hypot(s.X - s.cx, s.Y - BY)
phi_b = np.tanh((r - RB) / s.eta)
s.phi = np.minimum(phi_liq, phi_b)
s.p = hydrostatic(s)
s.phi0 = s.liquid_volume()
print("   phi: 中心 %.3f  远处 %.3f   rho_center=%.3f rho_far=%.3f"
      % (s.phi[int(BY), int(s.cx)], s.phi[-6, 6],
         s.rho_g + 0.5 * (s.phi[int(BY), int(s.cx)] + 1) * (s.rho_l - s.rho_g),
         s.rho_g + 0.5 * (s.phi[-6, 6] + 1) * (s.rho_l - s.rho_g)), flush=True)


def stats():
    """气泡：取中心附近 phi<-0.4 的连通域"""
    gas = s.phi < -0.4
    lab, n = ndimage.label(gas)
    if n == 0:
        return None
    d = np.hypot(s.X - s.cx, s.Y - BY).copy(); d[~gas] = 1e9
    k = lab[np.unravel_index(np.argmin(d), d.shape)]
    m = lab == k
    cy = float(s.Y[m].mean())
    # 气相体积用 (1-phi)/2 在膨胀后的掩膜内积分：不依赖阈值，界面扩散也不影响
    nb_ = ndimage.binary_dilation(m, iterations=6)
    Vg = float(((-s.phi + 1) * 0.5)[nb_].sum())
    R = float(np.sqrt(max(Vg, 1e-9) / np.pi))   # 等效半径用体积算
    pin = float(s.p[m].mean())
    # 外侧：同一高度、离气泡 3R 处的压力
    j = int(np.clip(cy, 1, s.ny - 2)); i_out = int(np.clip(s.cx + 3 * RB, 3, s.nx - 3))
    pout = float(s.p[j, i_out])
    return dict(t=round(s.t * s.dt, 2), cy=round(cy, 3), R=round(R, 3), Vg=round(Vg, 2),
                p_in=round(pin, 5), p_out=round(pout, 5),
                dp=round(pout - pin, 5), dp_th=round(SIG / max(R, 1e-9), 5),
                drift=round(s.mass_drift(), 4))


hdr = "   t     cy     R        p_in    p_out   p_out-p_in  理论sigma/R  漂移%"
print(hdr, flush=True)
rec, frames, ft = [], [], []
t0 = time.time()
for k in range(1, STEPS + 1):
    s.step()
    if not np.isfinite(s.phi).all():
        print("!!! 崩在", k); break
    if k % 100 == 0 or k == 1:
        st = stats()
        if st:
            rec.append(st)
            print("%6.2f %7.3f %6.2f %7.4f %7.4f %+9.5f %+11.5f %+8.3f"
                  % (st["t"], st["cy"], st["R"], st["p_in"], st["p_out"],
                     st["dp"], st["dp_th"], st["drift"]), flush=True)
    if k % 200 == 0:
        frames.append(s.phi.copy()); ft.append(k * s.dt)
json.dump(rec, open(os.path.join(OUT, "trace.json"), "w"), indent=1)
if frames:
    np.savez(os.path.join(OUT, "data.npz"), frames=np.array(frames), ft=np.array(ft))
    nc = min(3, len(frames)); nr = int(np.ceil(len(frames) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.6 * nr)); axs = np.atleast_1d(axs).ravel()
    for n_, (f, tt) in enumerate(zip(frames, ft)):
        axs[n_].imshow(f, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
        axs[n_].set_title("t=%.0f" % tt, fontsize=9); axs[n_].set_xticks([]); axs[n_].set_yticks([])
    for n_ in range(len(frames), len(axs)): axs[n_].axis("off")
    fig.suptitle("相场气泡上浮  R=%.0f  sigma=%.2f  rho_g/rho_l=%.2f" % (RB, SIG, RHOG), fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "frames.png"), dpi=130); plt.close(fig)
    if len(rec) > 2:
        tt = [d["t"] for d in rec]; yy = [d["cy"] for d in rec]
        rr = [d["R"] for d in rec]
        fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.2))
        ax[0].plot(tt, yy, "o-"); ax[0].set_title("气泡中心高度（上浮）"); ax[0].set_xlabel("t")
        ax[1].plot(tt, rr, "o-"); ax[1].set_title("等效半径 R"); ax[1].set_xlabel("t")
        ax[2].plot(tt, [d["dp"] for d in rec], "o-", label="实测 p_out-p_in")
        ax[2].plot(tt, [d["dp_th"] for d in rec], "--", label="理论 sigma/R")
        ax[2].set_title("Laplace 压差"); ax[2].set_xlabel("t"); ax[2].legend(fontsize=8)
        for a in ax: a.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "curves.png"), dpi=130); plt.close(fig)
print("done %.0fs" % (time.time() - t0), flush=True)
