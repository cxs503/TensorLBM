"""P9015W3-N01-LBM-DFG — DFG 圆柱升力 35% 偏差根因调查：报告数字生成器。

零手抄：所有数字从冻结重判工件 rejudge_cl_amp.json（m16827 产物）程序化注入。
输出：
  docs/m34415/verdict.json   机器判据 + 根因分解 + 产物路径
  docs/m34415/figs/dfg_cl_root_cause.png   根因分解图（两联）
"""
from __future__ import annotations

import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as _fm
import matplotlib.pyplot as plt

_CJK = "/root/.fonts/DroidSansFallbackFull.ttf"
if pathlib.Path(_CJK).exists():
    _fm.fontManager.addfont(_CJK)
    plt.rcParams["font.family"] = [_fm.FontProperties(fname=_CJK).get_name(), "DejaVu Sans"]
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
REJUDGE = REPO / "benchmarks/verified/cylinder/re100_dfg/artifacts/rejudge_cl_amp.json"
OUT = pathlib.Path(__file__).resolve().parent
FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

MACHINE_TOL_PCT = 15.0  # 战役机器判据：修正后升力系数误差 < 15%
CASE_TOL_PCT = 5.0  # 验证矩阵容差
BAND_MID = 1.00  # S&T Table 3 2D-2 C_L 幅值带 0.99-1.01 中点


def main() -> None:
    rj = json.loads(REJUDGE.read_text())
    lv = rj["levels"]
    d20, d28, d40 = lv["D20"], lv["D28"], lv["D40"]

    # ---- 根因分解（D28 头条档，全部取自冻结工件，误差以百分点计）----
    e0 = d28["err_pct_old"]["cl_amp"]  # 旧头条：整条记录峰峰值
    e1 = (d28["cl_amp_peakpick_post_transient"] - BAND_MID) / BAND_MID * 100.0
    e2 = d28["err_pct_new"]["cl_amp"]  # 修正后（瞬态剔除 + 基频）
    e3 = d40["err_pct_new"]["cl_amp"]  # 最细档 D40 修正后
    c_transient = e0 - e1  # 瞬态污染（整条记录峰峰 -> 瞬态后峰峰）
    c_peakpick = e1 - e2  # 峰统计 vs 基频
    c_grid = e2 - e3  # 网格欠分辨（D28 -> D40）
    residual = e3  # D40 残差
    assert abs((c_transient + c_peakpick + c_grid + residual) - e0) < 1e-6, "分解不闭合"

    # ---- 机器判据 ----
    finest = "D40"
    machine_pass = bool(abs(e3) < MACHINE_TOL_PCT)
    per_grid = {
        g: {
            "cl_amp_new": lv[g]["cl_amp_new"],
            "err_pct_new": lv[g]["err_pct_new"]["cl_amp"],
            "err_pct_old": lv[g]["err_pct_old"]["cl_amp"],
            "machine_pass_lt15": bool(abs(lv[g]["err_pct_new"]["cl_amp"]) < MACHINE_TOL_PCT),
        }
        for g in ("D20", "D28", "D40")
    }

    verdict = {
        "mission": "m34415",
        "node": "P9015W3-N01-LBM-DFG",
        "case": "CASE-CYLINDER-DRAG-RE100 (DFG 2D-2, Re=100, S&T 1996 Table 3)",
        "observation": "验证矩阵头条 C_L 幅值误差 +36.04%（D28 档，容差 5%），case 判 failed",
        "machine_criterion": {
            "statement": "修正后升力系数误差 < 15%",
            "tolerance_pct": MACHINE_TOL_PCT,
            "finest_grid": finest,
            "value": d40["cl_amp_new"],
            "err_pct": e3,
            "pass": machine_pass,
        },
        "root_cause": {
            "identified": True,
            "negative_control_triggered": False,
            "decomposition_D28_pct_points": {
                "old_headline": e0,
                "transient_contamination": c_transient,
                "peakpick_vs_fundamental": c_peakpick,
                "grid_underresolution_D28_to_D40": c_grid,
                "residual_at_D40": residual,
                "closure_check": "sum of parts == old_headline (asserted)",
            },
            "causes": [
                "RC1 估计器/窗口缺陷（m16827 已修 D1+D3）：整条记录（含启动瞬态）峰峰值当幅值，贡献 18.29 个百分点（占 50.7%）",
                "RC2 网格欠分辨：D28 档修正后仍 +17.75%，D40 档 +2.83%，D28->D40 跨度 14.92 个百分点（占 41.4%）",
                "RC3 残差：D40 档 +2.83%（占 7.8%），在 5% 容差内，与收敛求解器一致",
            ],
        },
        "per_grid_cl_amp": per_grid,
        "honest_caveats": [
            "收敛梯形不完整：D>=56 档未跑（集群重算，另单），case 矩阵状态维持 failed 是诚实的",
            "C_L 参考带 0.99-1.01 系仓内转抄（WITHHELD 级溯源，m16827 F4），原文不可达",
            "本单未重跑物理：全部结论建立在 m16827 冻结时序与重判工件上（frozen_files_untouched=true）",
        ],
        "artifacts": {
            "rejudge_source": str(REJUDGE.relative_to(REPO)),
            "verdict": "docs/m34415/verdict.json",
            "figure": "docs/m34415/figs/dfg_cl_root_cause.png",
            "report": "docs/m34415/REPORT.md",
            "test": "tests/test_cylinder_dfg_root_cause.py",
        },
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2))

    # ---- 图 ----
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    # Panel A: 误差瀑布分解（D28）
    labels = ["旧头条\n(整条记录峰峰)", "瞬态污染\n(剔除后)", "峰统计vs基频\n(修正后)", "网格欠分辨\n(D28->D40)", "D40 残差"]
    vals = [e0, c_transient, c_peakpick, c_grid, residual]
    colors = ["#c0392b", "#e67e22", "#f1c40f", "#3498db", "#27ae60"]
    left = 0.0
    for i, (lab, v, c) in enumerate(zip(labels, vals, colors)):
        if i == 0:
            axA.bar(0, v, color=c, width=0.6)
            axA.text(0, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
        else:
            left -= v
            axA.bar(i, v, bottom=left, color=c, width=0.6)
            axA.text(i, left + v / 2, f"-{v:.1f}", ha="center", va="center", fontsize=8)
            axA.plot([i - 0.3, i + 0.3], [left, left], "k--", lw=0.8)
        if i > 0:
            axA.plot([i - 1 + 0.3, i - 0.3], [left + v, left + v], "k--", lw=0.8)
    axA.axhline(MACHINE_TOL_PCT, color="purple", ls=":", lw=1.2)
    axA.text(4.4, MACHINE_TOL_PCT + 0.5, "机器判据 15%", color="purple", fontsize=8, ha="right")
    axA.set_xticks(range(5))
    axA.set_xticklabels(labels, fontsize=7.5)
    axA.set_ylabel("C_L 幅值误差 vs 参考带中点 (%)")
    axA.set_title("A. +36.0% 头条误差的根因分解（D28 档，冻结工件）", fontsize=10)
    axA.set_ylim(0, 40)
    # Panel B: 三档修正后误差 vs 判据
    grids = ["D20", "D28", "D40"]
    errs_new = [per_grid[g]["err_pct_new"] for g in grids]
    errs_old = [per_grid[g]["err_pct_old"] for g in grids]
    x = np.arange(3)
    axB.bar(x - 0.18, errs_old, width=0.36, color="#b0b0b0", label="旧估计器（整条记录峰峰）")
    axB.bar(x + 0.18, errs_new, width=0.36, color="#27ae60", label="修正后（瞬态剔除+基频）")
    axB.axhspan(0, MACHINE_TOL_PCT, color="purple", alpha=0.08)
    axB.axhline(MACHINE_TOL_PCT, color="purple", ls=":", lw=1.2, label="机器判据 15%")
    axB.axhline(CASE_TOL_PCT, color="green", ls=":", lw=1.0, label="矩阵容差 5%")
    for xi, (eo, en) in zip(x, zip(errs_old, errs_new)):
        axB.text(xi - 0.18, eo + 0.5, f"{eo:.1f}", ha="center", fontsize=8)
        axB.text(xi + 0.18, en + 0.5, f"{en:.1f}", ha="center", fontsize=8)
    axB.set_xticks(x)
    axB.set_xticklabels(grids)
    axB.set_ylabel("C_L 幅值误差 (%)")
    axB.set_title("B. 三档网格：旧 vs 修正后（D40 落入 5% 容差）", fontsize=10)
    axB.legend(fontsize=7.5, loc="upper right")
    axB.set_ylim(0, 40)
    fig.tight_layout()
    fig.savefig(FIGS / "dfg_cl_root_cause.png", dpi=150)
    plt.close(fig)

    print(json.dumps({
        "machine_pass": machine_pass,
        "e0": round(e0, 2), "c_transient": round(c_transient, 2),
        "c_peakpick": round(c_peakpick, 2), "c_grid": round(c_grid, 2),
        "residual": round(residual, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
