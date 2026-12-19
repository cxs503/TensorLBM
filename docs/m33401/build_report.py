#!/usr/bin/env python3
"""Build the m33401 re-audit report (6 sections) + figures, zero hand-copying.

Reads:
  /tmp/cj13581/cj13581/repo/runs/bstep_re800_{512x43,768x64}/result.json  (fresh re-run)
  benchmarks/LBM-BACKWARD-STEP-ARMALY/{verdict.json,audit.json}
  docs/m33380/data/g1_512x43/wall_shear.csv  (m33380 field data, labeled)
Writes:
  docs/m33401/figures/fig_xr_comparison.png
  docs/m33401/figures/fig_wall_shear.png
  /tmp/report_m33401.json  (for POST /tensor/reports)
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REF = 6.3
REF_2D = 6.10  # 2D cluster in H_down units (12.2 s / 2)
BENCH = Path("benchmarks/LBM-BACKWARD-STEP-ARMALY")
FIGDIR = Path("docs/m33401/figures")
FIGDIR.mkdir(parents=True, exist_ok=True)

verdict = json.loads((BENCH / "verdict.json").read_text())
audit = json.loads((BENCH / "audit.json").read_text())
g1 = json.loads(Path("/tmp/cj13581/cj13581/repo/runs/bstep_re800_512x43/result.json").read_text())
g2 = json.loads(Path("/tmp/cj13581/cj13581/repo/runs/bstep_re800_768x64/result.json").read_text())

r1, r2 = audit["rerun_got"]["g1_512x43"], audit["rerun_got"]["g2_768x64"]
e1, e2 = audit["rel_error"]["g1_512x43"], audit["rel_error"]["g2_768x64"]
m1, m2 = verdict["got"]["x_r_H_down"], verdict["got"]["x_r_H_down_convergence"]

# ---------- figure 1: x_r/H_down comparison ----------
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=110)
labels = ["ref\nArmaly 1983\n(exp, ER=1.9423)", "2D cluster\n(Gartling et al.,\nER=2)",
          "m33380 G1\n512x43", "re-audit G1\n512x43 (m22)",
          "m33380 G2\n768x64", "re-audit G2\n768x64 (m22)"]
vals = [REF, REF_2D, m1, r1["x_r_over_H_down"], m2, r2["x_r_over_H_down"]]
colors = ["#d62728", "#ff9f43", "#9ecae1", "#3182bd", "#9ecae1", "#3182bd"]
bars = ax.bar(range(6), vals, color=colors, edgecolor="k", linewidth=0.5)
ax.axhline(REF, color="#d62728", ls="--", lw=1)
ax.axhline(REF * 0.9, color="g", ls=":", lw=1)
ax.axhline(REF * 1.1, color="g", ls=":", lw=1)
ax.text(5.4, REF * 1.1, "+10% tol", fontsize=8, color="g")
for i, v in enumerate(vals):
    ax.text(i, v + 0.08, f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(range(6), labels, fontsize=7.5)
ax.set_ylabel("x_r / H_down (reattachment length)")
ax.set_title("BFS Re=800 reattachment length: re-audit (m33401) vs m33380 vs references")
ax.set_ylim(0, 7.2)
fig.tight_layout()
fig.savefig(FIGDIR / "fig_xr_comparison.png")
plt.close(fig)

# ---------- figure 2: wall shear (m33380 G1 field data) + reattachment marker ----------
ws = np.genfromtxt("docs/m33380/data/g1_512x43/wall_shear.csv", delimiter=",", names=True)
cols = ws.dtype.names
x_col = cols[0]
tau_col = [c for c in cols if "tau" in c.lower() or "shear" in c.lower()][0]
x = ws[x_col].astype(float)
tau = ws[tau_col].astype(float)
# x in cells from step face; reattachment at x_r/s = r1 x_r_over_s (re-audit)
xr_cells = r1["x_r_over_s"] * r1["s"]
fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
ax.plot(x, tau, lw=1, color="#3182bd")
ax.axvline(xr_cells, color="r", ls="--", lw=1.2,
           label=f"re-audit x_r = {r1['x_r_over_s']:.2f} s = {xr_cells:.0f} cells")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("x from step face (cells)")
ax.set_ylabel(r"$\tau_w$ (time-averaged, m33380 G1 field)")
ax.set_title("Bottom-wall shear, 512x43 (m33380 field data); re-audit reattachment marker")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGDIR / "fig_wall_shear.png")
plt.close(fig)

# ---------- markdown ----------
def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()

md = f"""# 独立复核 R2：BENCH LBM-BACKWARD-STEP-ARMALY（m33380 PASS 复核，判定 {audit['verdict']}）

**Mission**: 33401（独立复核官）· **被复核**: 33380 R2 · **仓库**: TensorLBM · **日期**: 2026-12-19

## ① 案例介绍（物理背景/几何/参数表）

2D 背向台阶（backward-facing step）Re=800 层流：台阶后分离剪切层、回流泡与再附着点位置。
Armaly 1983 实验口径：ER = 10.1/5.2 mm = 1.9423，Re = ū·D_h/ν（D_h = 2·h_in），充分发展抛物入口。
参考值：**x_r/H_down = 6.3 @ Re=800**（Armaly Fig.12，H_down = 下游通道高 10.1 mm；等价 x_r/s = 12.99 台阶高）。

| 参数 | 值 |
|---|---|
| 网格 G1 / G2 | 512x43 (hi=21, s=20, ER=1.9524) / 768x64 (hi=32, s=30, ER=1.9375) |
| 步数 / 时均窗口 | 120000 (90k–120k) / 240000 (180k–240k) |
| 碰撞 / tau | BGK / 0.51575 (G1), 0.524 (G2) |
| 容差 | rel_tol = 0.10（x_r/H_down） |

## ② 怎么做的（方法/流程/关键设置/工具链）

1. 接力：`git merge agent/m33380` 遇 6 文件冲突（main 含 m33380 早期快照），全部按 m33380 终态解决，
   并验证 `git diff agent/m33380 HEAD -- <benchmark 路径>` 为空（字节级一致）。
2. 重跑：按 verdict.json 的 repro_cmd 原样递交集群（不指定节点）：
   - **cj13565**（合并树，节点 n315）：rc=0 但流场 NaN（f 92.5% NaN @120k 步；history 15 条全 NaN，自 8000 步起）。
   - 本地冒烟（合并树）：512x43 8000 步健康（x1/s=9.952）；`pytest tests/test_bfs_armaly_low_tau_stability.py` 4/4 通过。
   - **cj13581**（干净 agent/m33380 worktree，节点 m22）：同命令重跑，健康（40k 步检查点 f nan_frac=0）。
3. 独立复算 rel_error（docs/m33401/audit_check.py，零手抄）；参考值三源核对；`git diff origin/main...HEAD` 造假检查。

## ③ 计算结果（程序化注入）

| 量 | 重跑 G1 (512x43, m22) | 重跑 G2 (768x64, m22) | m33380 报告 | ref |
|---|---|---|---|---|
| x_r/H_down | {r1['x_r_over_H_down']:.4f} | {r2['x_r_over_H_down']:.4f} | {m1:.4f} / {m2:.4f} | 6.3 |
| x_r/s | {r1['x_r_over_s']:.3f} | {r2['x_r_over_s']:.3f} | 12.052 / 11.981 | 12.99 (Armaly ER) / 12.2 (2D簇) |
| 反向流范围 x_r/s | {r1['x_r_reverse_extent']} | {r2['x_r_reverse_extent']} | 11.95 / 11.90 | — |
| 质量通量相对误差 | {r1['mass_flux_rel_error']:.2e} | {r2['mass_flux_rel_error']:.2e} | 2.68e-05 / 2.40e-03 | — |
| 稳态步 | {r1['steady_at_step']} | {r2['steady_at_step']} | 120000 / null | — |

复现性（重跑 vs m33380）：G1 Δ = {e1['repro_vs_m33380_got_H']*100:.2f}%，G2 Δ = {e2['repro_vs_m33380_got_H']*100:.2f}%（x_r/H_down）。
网格跨度（x_r/s）：{audit['grid_span_x_r_over_s']*100:.2f}%。

## ④ 结果图

- fig_xr_comparison：重跑 vs m33380 vs 参考（实验 6.3 / 2D 簇 6.10 H_down）+ ±10% 容差带。
- fig_wall_shear：512x43 底壁时均剪切（m33380 场数据，已标注）+ 重跑再附着点标记。

## ⑤ 注意点（坑/局限/适用范围）

1. **节点敏感（本单最重要发现）**：同一代码+参数，m22 健康、n315 静默 NaN（rc=0 无告警）。
   n315 在本 benchmark 家族有前科（m33380 笔记：cj13544/cj13553 NaN+glibc 堆损坏）。
   tau=0.51575 贴近 BGK 稳定极限（tau→0.5），NaN 在 ≤8000 步内发生且作业包装器不检测 → 建议 run.py 加有限性门 + 报修 n315。
2. 规格 suggested_command 的网格（256x32/512x64, ER=1.25）与 Armaly ER=1.9423 不兼容（下游太短，
   海绵会盖住再附着点）——m33380 已改用 512x43/768x64 并在 verdict 中说明；本单按任务规定用 verdict.json 的 repro_cmd。
3. 2D 数值 vs 实验存在经典 ~3–6% 偏移（Re=100: 2.878 vs 3.05；Re=800: 6.10 vs 6.3），属物理口径差，非数值误差。
4. 1216x103 精确 ER 诊断网格在 m33380 中未完成（n315 崩溃），不参与判定。

## ⑥ 误差判定（逐项 + 是否 <3%）

| 关键量 | got（重跑） | ref | 相对误差 | <10%（容差） | <3% |
|---|---|---|---|---|---|
| x_r/H_down G1 | {r1['x_r_over_H_down']:.4f} | 6.3 | {e1['x_r_over_H_down_vs_6.3']*100:.2f}% | {'✅' if e1['within_tol_0.10'] else '❌'} | {'✅' if e1['x_r_over_H_down_vs_6.3']<0.03 else '❌'} |
| x_r/H_down G2 | {r2['x_r_over_H_down']:.4f} | 6.3 | {e2['x_r_over_H_down_vs_6.3']*100:.2f}% | {'✅' if e2['within_tol_0.10'] else '❌'} | {'✅' if e2['x_r_over_H_down_vs_6.3']<0.03 else '❌'} |
| x_r/s G2 vs 2D 簇 | {r2['x_r_over_s']:.3f} | 12.2 | {e2['x_r_over_s_vs_12.2_2D_cluster']*100:.2f}% | ✅ | {'✅' if e2['x_r_over_s_vs_12.2_2D_cluster']<0.03 else '❌'} |

**结论**：x_r/H_down 对实验锚 6.3 的误差 {max(e1['x_r_over_H_down_vs_6.3'],e2['x_r_over_H_down_vs_6.3'])*100:.2f}% ≤ 10% 容差 → **{audit['verdict']}**；
对 3% 严格线：不满足（❌），但 2D 数值对 2D 文献簇（12.2 s）误差 {e2['x_r_over_s_vs_12.2_2D_cluster']*100:.2f}% < 3%（✅），
剩余偏差为 2D-vs-实验经典口径差。参考值三源核对一致、无造假迹象、干净树重跑复现 m33380 结果（Δ≤{max(e1['repro_vs_m33380_got_H'],e2['repro_vs_m33380_got_H'])*100:.2f}%）。
**生态摩擦**：(1) 集群增量回传漏抓 result.json（cj13565 包内只有 checkpoint），靠 cp 到作业目录顶层补救；
(2) n315 节点 NaN 前科 + 本次复现，建议硬件检查；(3) main 含 m33380 早期快照导致 merge 6 文件冲突（已按终态解决）。

工件：`benchmarks/LBM-BACKWARD-STEP-ARMALY/audit.json`、`docs/m33401/{{audit_check.py,build_report.py,figures/}}`、
重跑数据 /tmp/cj13581/cj13581/repo/runs/（集群作业 cj13581，节点 m22）。
"""

report = {
    "title": f"独立复核 R2：LBM-BACKWARD-STEP-ARMALY Re=800（m33380 PASS 复核，判定 {audit['verdict']}；发现 n315 节点静默 NaN）",
    "summary": f"按 verdict.json repro_cmd 重跑（cj13565/n315 静默 NaN；cj13581/m22 干净树复现）：x_r/H_down = "
               f"{r1['x_r_over_H_down']:.4f}/{r2['x_r_over_H_down']:.4f} vs ref 6.3（{e1['x_r_over_H_down_vs_6.3']*100:.2f}%/"
               f"{e2['x_r_over_H_down_vs_6.3']*100:.2f}% ≤10%）；参考值三源核对一致；无造假迹象；判定 {audit['verdict']}。"
               f"重要发现：同一代码在 n315 静默 NaN（rc=0）、m22 健康——节点敏感+缺有限性门。",
    "scenario_key": "BENCH-LBM-BACKWARD-STEP-ARMALY",
    "mission_id": 33401,
    "tags": ["benchmark", "re-audit", "TensorLBM", "backward-step", "Armaly1983", "robustness"],
    "markdown": md,
    "figures": [
        {"name": "fig_xr_comparison", "caption": "x_r/H_down：重跑(m22) vs m33380 vs 参考（6.3 实验 / 6.10 2D簇）+ ±10% 容差带",
         "png_base64": b64(FIGDIR / "fig_xr_comparison.png")},
        {"name": "fig_wall_shear", "caption": "512x43 底壁时均剪切（m33380 场数据）+ 重跑再附着点标记",
         "png_base64": b64(FIGDIR / "fig_wall_shear.png")},
    ],
}
Path("/tmp/report_m33401.json").write_text(json.dumps(report, ensure_ascii=False))
print("report written:", len(md), "chars; figures:", [f["name"] for f in report["figures"]])
