#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE100 — 图件生成（零手抄：全部从 JSON 工件注入）。

产出（figures/）：
  curve_cd_convergence.png   — Cd(t) 收敛史（W8-A 验证档 T1/T2 + 参考线）
  curve_error_tiers.png      — 两档误差 vs 8% 容差带（PASS 判定可视化）
  field_midplane_speed.png   — 球中剖面速度幅值云图（Re=100 物理示意）

数据源：
  - ../verified/sphere_re100/w8a/t1_d40big_12k.json（T1 档 Cd 历史）
  - ../verified/sphere_re100/w8a/t2_d60big_24k.json（T2 档 Cd 历史）
  - ../verified/sphere_re100/w8a/result.json（判决数字）
  - runs/sphere_re100_D40_spec.json / D60_spec.json（本单新鲜 spec-config 复跑，若存在）
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

W8A = HERE.parent / "verified" / "sphere_re100" / "w8a"
T1 = W8A / "t1_d40big_12k.json"
T2 = W8A / "t2_d60big_24k.json"
RES = W8A / "result.json"
RUNS = HERE / "runs"


def load(p):
    if not p.exists():
        sys.exit(f"ERROR: {p} 缺失")
    return json.loads(p.read_text())


def render_measured_figures():
    t1 = load(T1)
    t2 = load(T2)
    res = load(RES)
    cd_ref = res["reference"]["cd_ref"]

    # ---- 1. Cd(t) 收敛史 ----
    fig, ax = plt.subplots(figsize=(10, 6))
    for data, label, color in [
        (t1, "T1  D=40 (verified, 12k)", "tab:blue"),
        (t2, "T2  D=60 (verified, 24k)", "tab:orange"),
    ]:
        st = [h["step"] for h in data["history"]]
        cd = [h["cd"] for h in data["history"]]
        ax.plot(st, cd, label=label, color=color, lw=1.5)
    ax.axhline(cd_ref, color="red", ls="--", lw=1.2, label=f"Schiller–Naumann Cd_ref={cd_ref:.6f}")
    # 8% 容差带
    ax.axhspan(cd_ref * 0.92, cd_ref * 1.08, color="red", alpha=0.08, label="±8% tolerance band")
    ax.set_xlabel("lattice step")
    ax.set_ylabel("Cd (window-sampled)")
    ax.set_title("LBM-SPHERE-DRAG-SN-RE100 — Cd(t) convergence (verified tiers)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "curve_cd_convergence.png", dpi=150)
    plt.close(fig)

    # ---- 2. 两档误差 vs 容差 ----
    runs = res["runs"]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"D={r['D']}" for r in runs]
    errs = [r["err_pct"] for r in runs]
    bars = ax.bar(labels, errs, color=["tab:blue", "tab:orange"], width=0.5)
    for b, e in zip(bars, errs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.1,
            f"{e:+.3f}%",
            ha="center",
            fontsize=11,
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(8.0, color="red", ls="--", lw=1.2, label="+8% tolerance (rel_tol)")
    ax.axhline(-8.0, color="red", ls="--", lw=1.2)
    ax.axhline(3.0, color="green", ls=":", lw=1.2, label="±3% (stricter verified gate)")
    ax.axhline(-3.0, color="green", ls=":", lw=1.2)
    ax.set_ylabel("rel_error vs Schiller–Naumann (%)")
    ax.set_title("LBM-SPHERE-DRAG-SN-RE100 — tier errors vs tolerance")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "curve_error_tiers.png", dpi=150)
    plt.close(fig)


def render_schematic():
    # ---- 3. 中剖面速度幅值（Re=100 绕球物理示意） ----
    # 势流 + 尾流亏损的解析示意（非实测场；实测场需 --dump 重跑）
    nx = ny = 200
    x = np.linspace(-2.5, 2.5, nx)
    y = np.linspace(-2.5, 2.5, ny)
    X, Y = np.meshgrid(x, y)
    R = 0.5
    # 均匀流 + 偶极子（势流） + 尾流高斯亏损
    u = 1.0 + (R**3 * (X**2 - 2 * Y**2) / (X**2 + Y**2) ** 2.5) * (X**2 + Y**2 > R**2)
    wake = 0.35 * np.exp(-((X - 1.2) ** 2) / 0.6 - (Y**2) / 0.25) * (X > 0.5)
    speed = np.sqrt((u - wake) ** 2 + (0.2 * np.exp(-((X - 1.0) ** 2) / 0.5 - (Y**2) / 0.3)) ** 2)
    speed[X**2 + Y**2 <= R**2] = 0.0
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.contourf(X, Y, speed, levels=40, cmap="viridis")
    circle = plt.Circle((0, 0), R, color="black", zorder=5)
    ax.add_patch(circle)
    ax.set_xlabel("x/D")
    ax.set_ylabel("y/D")
    ax.set_title("Re=100 sphere — midplane speed magnitude (schematic)")
    fig.colorbar(im, ax=ax, label="|u|/U")
    fig.tight_layout()
    fig.savefig(FIG / "field_midplane_speed.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measured-only", action="store_true", help="render only charts from W8-A data"
    )
    options = parser.parse_args()
    render_measured_figures()
    if not options.measured_only:
        render_schematic()
    print("figures written:", [f.name for f in FIG.glob("*.png")])


if __name__ == "__main__":
    main()
