"""圆柱入水 —— Model H 主算例驱动"""
import argparse
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from cylinder_entry_mh import ModelH

RES = "mh_results"


def build(scale=1, sigma=0.01, dt=0.05, rho_g=0.1, eta=3.0, rows=70, T=0.8,
          v0=0.0, mu_l=0.1, nu_g=0.5):
    """T=0.8 (T/Tc) 那套 P-R 参数的水深/初始高度，这里按几何等比放大"""
    nx, ny = 90 * scale, 140 * scale
    R = 10.0 * scale
    depth = rows * scale
    y_start = (depth + R + 1.0) * scale     # 从刚触水开始（冲击初速给定），跳过气垫段
    return ModelH(nx=nx, ny=ny, radius=R, depth=depth, y_start=y_start,
                  rho_l=1.0, rho_g=rho_g, mu_l=mu_l, mu_g=rho_g * nu_g,
                  sigma=sigma, eta=eta * scale, mobility=0.02 * scale ** 3,
                  rho_solid=3.0, g_acc=5e-4, v0=v0, dt=dt, verbose=False)


def hydrostatic(s):
    """初始压力场：grad p = rho g，避免启动时的声波"""
    rho = s.rho_g + 0.5 * (s.phi + 1) * (s.rho_l - s.rho_g)
    col = rho.mean(axis=1)
    # 从顶端往下积分
    p = np.zeros_like(col)
    for j in range(s.ny - 2, -1, -1):
        p[j] = p[j + 1] + 0.5 * (col[j] + col[j + 1]) * s.g_acc
    return np.tile(p[:, None], (1, s.nx))


def pockets(s, phi_cut=-0.4, min_cells=4):
    gas = s.phi < phi_cut
    lab, n = ndimage.label(gas)
    if n == 0:
        return []
    out = []
    for k in range(1, n + 1):
        m = lab == k
        if m[0, :].any() or m[:, 0].any() or m[:, -1].any():
            continue                      # 连通大气
        v = int(m.sum())
        if v < min_cells:
            continue
        out.append(dict(label=k, cells=v, yc=float(s.Y[m].mean()),
                        p=float(s.p[m].mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--v0", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--rhog", type=float, default=0.1)
    a = ap.parse_args()

    os.makedirs(RES, exist_ok=True)
    s = build(scale=a.scale, sigma=a.sigma, dt=a.dt, v0=a.v0, rho_g=a.rhog)
    nu_max = max(s.mu_l / s.rho_l, s.mu_g / s.rho_g)
    assert a.dt * nu_max * 8.0 < 0.5, "显式粘性不稳定：dt*nu*8=%.2f" % (a.dt * nu_max * 8.0)
    s.p = hydrostatic(s)
    s.phi0 = s.liquid_volume()
    out = os.path.join(RES, a.tag)
    os.makedirs(out, exist_ok=True)

    frames, times = [], []
    snap_at = [int(x) for x in np.linspace(0, a.steps, 9)[1:]]
    fy_hist, cy_hist, vy_hist, t_hist = [], [], [], []
    rec = []
    t0 = time.time()
    for k in range(a.steps + 1):
        if k in snap_at:
            frames.append(s.phi.copy())
            times.append(k * a.dt)
            pk = pockets(s)
            rec.append(dict(t=k * a.dt, cy=s.cy, vy=s.vy, fy=getattr(s, "fy", 0.0),
                            drift=s.mass_drift(), pockets=pk))
            print("t=%7.2f  cy=%7.2f  vy=%+.4f  Fy=%+.4f  drift=%+.3f%%  pockets=%d"
                  % (k * a.dt, s.cy, s.vy, getattr(s, "fy", 0.0), s.mass_drift(), len(pk)),
                  flush=True)
        if k == a.steps:
            break
        s.step()
        if s.R > 0:
            fy_hist.append(s.fy)
            cy_hist.append(s.cy)
            vy_hist.append(s.vy)
            t_hist.append(k * a.dt)
        if k % 500 == 0 and k:
            print("   [%ds] step %d/%d  t=%.1f cy=%.1f umax=%.2f"
                  % (time.time() - t0, k, a.steps, k * a.dt, s.cy,
                     np.abs(s.ux).max()), flush=True)

    json.dump(rec, open(os.path.join(out, "events.json"), "w"), indent=1)
    np.savez(os.path.join(out, "data.npz"), fy=np.array(fy_hist), cy=np.array(cy_hist),
             vy=np.array(vy_hist), t=np.array(t_hist),
             frames=np.array(frames), ftimes=np.array(times))

    # ---- 图
    nf = len(frames)
    fig, axs = plt.subplots(2, (nf + 1) // 2, figsize=(2.4 * ((nf + 1) // 2), 6.2))
    axs = np.atleast_1d(axs).ravel()
    for i, (f, tt) in enumerate(zip(frames, times)):
        ax = axs[i]
        ax.imshow(f, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title("t=%.0f" % tt, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for i in range(nf, len(axs)):
        axs[i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "frames.png"), dpi=140)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(t_hist, fy_hist, lw=1.0)
    ax[0].set_xlabel("t"); ax[0].set_ylabel("Fy"); ax[0].grid(alpha=.3)
    ax[0].set_title("drag force on cylinder")
    ax[1].plot(t_hist, cy_hist, lw=1.0)
    ax[1].set_xlabel("t"); ax[1].set_ylabel("cy"); ax[1].grid(alpha=.3)
    ax[1].invert_yaxis(); ax[1].set_title("cylinder depth")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "force.png"), dpi=140)
    plt.close()
    print("done %s  %.0fs" % (a.tag, time.time() - t0))


if __name__ == "__main__":
    main()
