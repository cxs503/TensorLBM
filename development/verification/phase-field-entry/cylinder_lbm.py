#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二维圆柱绕流 —— D2Q9 格子 Boltzmann (LBM) 求解器
================================================

模型与算法
----------
* 速度空间:D2Q9 模型,9 个离散速度方向
* 碰撞算子:BGK 单松弛时间近似(可自行换成 MRT / 正则化碰撞)
* 迁移(streaming):按离散速度整体平移一步
* 边界条件:
    - 进口(左)  :Zou–He 速度边界,均匀来流 u=(U,0)
    - 出口(右)  :零梯度外推(充分发展)
    - 上下壁面  :半步反弹(bounce-back)无滑移
    - 圆柱表面  :半步反弹无滑移,用 solid 掩膜统一处理(台阶近似)
* 受力:动量交换法(momentum exchange)直接由边界上的分布函数求和,
  无需对压力做积分,可直接得到 Cd、Cl
* 输出:涡量场快照 / 涡量演化 GIF / Cd、Cl 时间历程 / Strouhal 数

物理量单位说明(格子单位)
------------------------
长度以格子间距为 1,时间以时间步为 1。
运动黏度  nu = U * D / Re
松弛时间  tau = 3*nu + 0.5 ,  omega = 1/tau
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1. D2Q9 离散速度、权重、相反方向索引
# ----------------------------------------------------------------------------
# 方向编号:0 静止,1 东,2 北,3 西,4 南,5 东北,6 西北,7 西南,8 东南
EX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
EY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9,
              1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
# 用于力计算的活跃方向(不含静止分量)
MOVING = np.arange(1, 9)


# ----------------------------------------------------------------------------
# 2. 平衡态分布函数(二阶精度)
# ----------------------------------------------------------------------------
def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """feq_i = w_i * rho * [1 + 3(e_i·u) + 4.5(e_i·u)^2 - 1.5|u|^2]"""
    feq = np.empty((9,) + rho.shape, dtype=np.float64)
    usq = ux * ux + uy * uy
    for i in range(9):
        eu = EX[i] * ux + EY[i] * uy
        feq[i] = W[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq)
    return feq


def macroscopic(f: np.ndarray, fluid: np.ndarray | None = None):
    """由分布函数求宏观量:密度 rho 与速度 (ux, uy)

    固体节点内 rho 置 1 以避免除零;这些值随后会被掩膜掉,不参与碰撞。
    """
    rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8]
    if fluid is not None:
        rho = np.where(fluid, rho, 1.0)
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
    uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
    if fluid is not None:
        ux = np.where(fluid, ux, 0.0)
        uy = np.where(fluid, uy, 0.0)
    return rho, ux, uy


# ----------------------------------------------------------------------------
# 3. 几何:圆柱 + 上下壁面
# ----------------------------------------------------------------------------
def build_geometry(nx: int, ny: int, cx: float, cy: float, radius: float):
    yy, xx = np.mgrid[0:ny, 0:nx]
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    walls = np.zeros((ny, nx), dtype=bool)
    walls[0, :] = True
    walls[-1, :] = True
    solid = circle | walls
    fluid = ~solid
    return solid, fluid, circle


# ----------------------------------------------------------------------------
# 4. 主求解循环
# ----------------------------------------------------------------------------
def simulate(nx=480, ny=280, diameter=20.0, re=100.0, u_in=0.06,
             n_steps=40000, cx=None, cy=None, record=True,
             gif_every=100, gif_window=3600, outdir="results", verbose=True):
    """运行圆柱绕流算例,返回统计结果字典。"""

    if cx is None:
        cx = 3.6 * diameter          # 圆柱中心 x:留 3~4 倍直径的进口发展段
    if cy is None:
        cy = ny / 2.0

    radius = diameter / 2.0
    solid, fluid, circle = build_geometry(nx, ny, cx, cy, radius)

    nu = u_in * diameter / re
    tau = 3.0 * nu + 0.5
    omega = 1.0 / tau
    if not (0.5 < tau < 3.0):
        raise ValueError(f"tau={tau:.3f} 超出稳定/精度可用范围,请调整 Re、U 或 D")

    # 初始化:全场为均匀来流平衡态 rho=1, u=(U,0)
    rho0 = np.ones((ny, nx))
    rho_out = 1.0                    # 出口固定(大气)密度
    f = equilibrium(rho0, np.full((ny, nx), u_in), np.zeros((ny, nx)))
    f[:, solid] = 0.0                # 固体内部不参与流动

    # 圆柱节点(不含壁面)上的相邻流体掩膜,用于动量交换法算受力
    # f_i(x_s) 由 x_s - e_i 迁移而来,故只有 x_s - e_i 为流体时该链才是有效边界链
    nb_fluid = []
    for i in MOVING:
        nb = np.roll(fluid, shift=(EY[i], EX[i]), axis=(0, 1))
        nb_fluid.append(circle & nb)      # 只统计圆柱表面上的边界链

    # 预分配
    gif_frames = []
    gif_iters = []
    cl_hist = np.zeros(n_steps)
    cd_hist = np.zeros(n_steps)
    f_new = np.empty_like(f)

    t0 = time.time()
    for it in range(n_steps):
        # ---- (a) 宏观量 ----
        rho, ux, uy = macroscopic(f, fluid)

        # ---- (b) BGK 碰撞(仅在流体节点进行,固体节点只做反弹输运) ----
        feq = equilibrium(rho, ux, uy)
        feq -= f
        feq *= omega
        feq *= fluid           # 掩掉固体节点,避免抹掉待反弹的分布
        f += feq

        # ---- (c) 迁移:方向 i 的分布函数整体平移 (ex, ey) ----
        for i in MOVING:
            f_new[i] = np.roll(f[i], shift=(EY[i], EX[i]), axis=(0, 1))
        f_new[0] = f[0]
        f, f_new = f_new, f

        # ---- (d) 动量交换法:圆柱受到的流体力(在反弹前统计) ----
        fx = 0.0
        fy = 0.0
        for k, i in enumerate(MOVING):
            m = nb_fluid[k]
            if m.any():
                s = f[i][m].sum()
                fx += 2.0 * EX[i] * s
                fy += 2.0 * EY[i] * s
        dyn = 0.5 * rho0.mean() * u_in * u_in * diameter
        cd_hist[it] = fx / dyn
        cl_hist[it] = fy / dyn

        # ---- (e) 进口:Zou–He 速度边界(给定 ux=U, uy=0) ----
        r = (f[0, :, 0] + f[2, :, 0] + f[4, :, 0]
             + 2.0 * (f[3, :, 0] + f[6, :, 0] + f[7, :, 0])) / (1.0 - u_in)
        f[1, :, 0] = f[3, :, 0] + (2.0 / 3.0) * r * u_in
        f[5, :, 0] = f[7, :, 0] + 0.5 * (f[4, :, 0] - f[2, :, 0]) + r * u_in / 6.0
        f[8, :, 0] = f[6, :, 0] + 0.5 * (f[2, :, 0] - f[4, :, 0]) + r * u_in / 6.0

        # ---- (f) 出口:零梯度外推(充分发展出流) ----
        # 说明:压力型 Zou–He 出口与上下壁面的交角处需要特殊的角点闭合处理,
        # 否则容易发散;零梯度外推简单、稳健,配合足够长的尾迹区即可。
        f[:, :, -1] = f[:, :, -2]

        # ---- (g) 固体节点:半步反弹(上下壁面 + 圆柱) ----
        fs = f[:, solid]
        f[:, solid] = fs[OPP]

        # ---- (h) 采样:涡量快照 ----
        if record and it >= n_steps - gif_window and it % gif_every == 0:
            _, uxs, uys = macroscopic(f, fluid)
            uxs = np.where(fluid, uxs, np.nan)
            uys = np.where(fluid, uys, np.nan)
            dudy = np.gradient(uys, axis=0)
            dudx = np.gradient(uxs, axis=1)
            gif_frames.append(dudx - dudy)
            gif_iters.append(it)

        if verbose and (it + 1) % 5000 == 0:
            el = time.time() - t0
            print(f"  step {it+1:6d}/{n_steps}  Cd={cd_hist[it]:+.3f} "
                  f"Cl={cl_hist[it]:+.3f}  rho_avg={rho[fluid].mean():.4f}  "
                  f"{el:5.1f}s ({(it+1)/el:5.0f} steps/s)", flush=True)

    # ------------------------------------------------------------------
    # 5. 后处理:统计 Cd、Cl、Strouhal 数
    # ------------------------------------------------------------------
    rho_f, ux_f, uy_f = macroscopic(f, fluid)
    n_skip = min(n_steps // 2, 20000)      # 丢掉前一半作为启动段
    cl_tail = cl_hist[n_skip:]
    cd_tail = cd_hist[n_skip:]

    cl_amp = 0.5 * (cl_tail.max() - cl_tail.min())
    cd_mean = cd_tail.mean()

    # 由 Cl 的自相关求涡脱周期(比直接取频谱峰值更抗幅值调制/拍频)
    sig = cl_tail - cl_tail.mean()
    sig = sig / (sig.std() + 1e-30)
    ac = np.correlate(sig, sig, mode="full")[len(sig) - 1:]
    ac /= ac[0]
    # 在自相关第一个下降后寻找最高峰,即一个完整涡脱周期
    d = np.diff(ac)
    i_first_min = np.argmax(d > 0)            # 自相关开始回升的位置
    search = ac[i_first_min:] if i_first_min > 0 else ac
    period = i_first_min + np.argmax(search)  # 周期(以时间步为单位)
    f_shed = 1.0 / period
    st = f_shed * diameter / u_in

    # 有效性判据:升力幅值太小或统计窗内不足 4 个周期时,频率不可信
    # 物理上圆柱绕流的 St 在 0.05~0.5 之间,超出即为启动瞬态/噪声锁定
    st_valid = bool(cl_amp > 1e-3 and period * 4 < len(sig) and 0.05 <= st <= 0.5)
    if not st_valid:
        st, f_shed = np.nan, np.nan
        if verbose:
            print("  [警告] 未检测到稳定涡脱:统计窗内周期数不足或升力几乎为零。"
                  "\n         请增大 --steps(建议 >= 30000)后重跑,St 才有意义。")

    result = dict(nx=nx, ny=ny, diameter=diameter, re=re, u_in=u_in, nu=nu,
                  tau=tau, omega=omega, steps=n_steps, cd_mean=cd_mean,
                  cd_rms=cd_tail.std(), cl_amp=cl_amp, st=st,
                  f_shed=f_shed, cx=cx, cy=cy, radius=radius,
                  cl=cl_hist, cd=cd_hist, frames=gif_frames,
                  frame_iters=gif_iters, solid=solid, fluid=fluid,
                  wall_time=time.time() - t0)

    result["ux_f"], result["uy_f"], result["rho_f"] = ux_f, uy_f, rho_f
    result["u_gap"] = float(np.nanmean(np.where(fluid[:, int(cx)], ux_f[:, int(cx)], np.nan)))
    result["k_gap"] = result["u_gap"] / u_in       # 间隙速度与来流之比(阻塞效应)

    if record:
        os.makedirs(outdir, exist_ok=True)
        save_outputs(result, outdir)
    return result


# ----------------------------------------------------------------------------
# 6. 结果输出
# ----------------------------------------------------------------------------
def save_outputs(res, outdir):
    nx, ny = res["nx"], res["ny"]
    solid = res["solid"]

    # ---- (1) 涡量场快照 ----
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=140)
    if res["frames"]:
        w = res["frames"][-1].copy()
    else:
        w = np.zeros((ny, nx))
    wm = np.nanpercentile(np.abs(w), 99)
    im = ax.imshow(w, origin="lower", cmap="RdBu_r", vmin=-wm, vmax=wm,
                   extent=[0, nx, 0, ny], interpolation="bilinear")
    ax.contour(solid.astype(float), levels=[0.5], colors="k", linewidths=0.8,
               extent=[0, nx, 0, ny], origin="lower")
    ax.set_title(f"Vorticity,  Re={res['re']:.0f},  "
                 f"Cd={res['cd_mean']:.3f},  St={res['st']:.3f}")
    ax.set_xlabel("x / lattice units")
    ax.set_ylabel("y / lattice units")
    fig.colorbar(im, ax=ax, label=r"$\omega$")
    fig.tight_layout()
    p1 = os.path.join(outdir, "vorticity.png")
    fig.savefig(p1)
    plt.close(fig)

    # ---- (2) Cd / Cl 时间历程 ----
    cd, cl = res["cd"], res["cl"]
    t = np.arange(len(cd))
    tconv = t * res["u_in"] / res["diameter"]      # 无量纲时间 t*U/D
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), dpi=140, sharex=True)
    axes[0].plot(tconv, cd, lw=0.8, color="C0")
    axes[0].set_ylabel(r"$C_D$")
    axes[0].axhline(res["cd_mean"], ls="--", lw=1, color="k",
                    label=f"mean = {res['cd_mean']:.3f}")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.3)
    axes[1].plot(tconv, cl, lw=0.8, color="C3")
    axes[1].set_ylabel(r"$C_L$")
    axes[1].set_xlabel(r"$t^{*} = tU/D$")
    axes[1].grid(alpha=0.3)
    axes[0].set_title(f"Force history,  Re={res['re']:.0f},  "
                      f"St={res['st']:.3f},  |Cl|max={res['cl_amp']:.3f}")
    fig.tight_layout()
    p2 = os.path.join(outdir, "forces.png")
    fig.savefig(p2)
    plt.close(fig)

    # ---- (3) 涡量演化 GIF ----
    p3 = None
    if len(res["frames"]) >= 2:
        from matplotlib.animation import FuncAnimation, PillowWriter
        frames = res["frames"]
        wm = np.nanpercentile(np.abs(np.concatenate([x.ravel() for x in frames])), 99)
        fig, ax = plt.subplots(figsize=(9, 3.8), dpi=110)
        im = ax.imshow(frames[0], origin="lower", cmap="RdBu_r",
                       vmin=-wm, vmax=wm, extent=[0, nx, 0, ny],
                       interpolation="bilinear")
        ax.contour(solid.astype(float), levels=[0.5], colors="k",
                   linewidths=0.8, extent=[0, nx, 0, ny], origin="lower")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        title = ax.set_title("")

        def update(j):
            im.set_data(frames[j])
            title.set_text(f"Re={res['re']:.0f}   "
                           f"step {res['frame_iters'][j]}")
            return im, title

        ani = FuncAnimation(fig, update, frames=len(frames), blit=False)
        p3 = os.path.join(outdir, "cylinder_flow.gif")
        ani.save(p3, writer=PillowWriter(fps=12))
        plt.close(fig)

    res["files"] = dict(vorticity=p1, forces=p2, gif=p3)

    # ---- (3b) 保存流场与时间历程,便于二次分析 ----
    rho_f, ux_f, uy_f = res["rho_f"], res["ux_f"], res["uy_f"]
    np.savez_compressed(
        os.path.join(outdir, "fields.npz"),
        ux=ux_f, uy=uy_f, rho=rho_f, solid=res["solid"],
        cd=res["cd"], cl=res["cl"],
        nx=res["nx"], ny=res["ny"], diameter=res["diameter"],
        u_in=res["u_in"], re=res["re"])

    # ---- (4) 文本摘要 ----
    lines = [
        "=" * 62,
        " 圆柱绕流 D2Q9-LBM 计算结果",
        "=" * 62,
        f"  网格            : {nx} x {ny}",
        f"  圆柱直径 D      : {res['diameter']:.1f}  (阻塞比 D/H = "
        f"{res['diameter']/ny:.3f})",
        f"  雷诺数 Re       : {res['re']:.1f}",
        f"  进口速度 U      : {res['u_in']:.3f}",
        f"  运动黏度 nu     : {res['nu']:.5f}   tau = {res['tau']:.4f}",
        f"  时间步数        : {res['steps']}",
        f"  平均阻力系数 Cd : {res['cd_mean']:.4f}",
        f"  升力振幅 |Cl|   : {res['cl_amp']:.4f}",
        (f"  Strouhal 数 St  : {res['st']:.4f}   (周期 "
         f"{1/res['f_shed']:.0f} 步)" if np.isfinite(res["st"])
         else "  Strouhal 数 St  : 未检测到稳定涡脱(步数不足)"),
        f"  圆柱处平均速度  : {res['u_gap']:.4f}  (来流 U = {res['u_in']:.4f})",
        f"  计算耗时        : {res['wall_time']:.1f} s",
        "-" * 62,
        # 通道阻塞使圆柱处速度高于来流,力和频率若按间隙速度归一更接近
        # 无界流动的基准值(Re=100 时 Cd≈1.3~1.4,St≈0.165)
        (f"  按间隙速度归一  : Cd≈{res['cd_mean']/res['k_gap']**2:.3f}, "
         f"St≈{res['st']/res['k_gap']:.3f}" if np.isfinite(res["st"])
         else f"  按间隙速度归一  : Cd≈{res['cd_mean']/res['k_gap']**2:.3f}"),
        "=" * 62,
    ]
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)


# ----------------------------------------------------------------------------
# 7. 命令行入口
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="D2Q9 LBM 二维圆柱绕流求解器")
    ap.add_argument("--nx", type=int, default=480, help="流向网格数")
    ap.add_argument("--ny", type=int, default=280, help="法向网格数")
    ap.add_argument("--diameter", type=float, default=20.0, help="圆柱直径(格子数)")
    ap.add_argument("--re", type=float, default=100.0, help="雷诺数")
    ap.add_argument("--u", type=float, default=0.06, help="进口速度(建议 0.05~0.1)")
    ap.add_argument("--steps", type=int, default=40000, help="时间步数")
    ap.add_argument("--outdir", type=str, default="results", help="输出目录")
    ap.add_argument("--no-record", action="store_true", help="不保存图片")
    args = ap.parse_args()

    print(f"D2Q9 LBM 圆柱绕流:网格 {args.nx}x{args.ny}, D={args.diameter}, "
          f"Re={args.re}, U={args.u}, steps={args.steps}")
    simulate(nx=args.nx, ny=args.ny, diameter=args.diameter, re=args.re,
             u_in=args.u, n_steps=args.steps, record=not args.no_record,
             outdir=args.outdir)


if __name__ == "__main__":
    main()
