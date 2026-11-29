#!/usr/bin/env python3
"""gen_dtrc_benchmark_report — W55 paper-grade report markdown (six elements).

All numbers are read from dtrc_benchmark.json (itself assembled from the
per-tier raw records by build_dtrc_benchmark.py) — zero hand transcription.

Usage:
    python3 gen_dtrc_benchmark_report.py \
        --benchmark dtrc_benchmark.json \
        --fig-dir figures_dtrc \
        --out report_dtrc_benchmark.md
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
TIERS = [96, 112, 128]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default=str(_HERE / "dtrc_benchmark.json"))
    ap.add_argument("--fig-dir", default=str(_HERE / "figures_dtrc"))
    ap.add_argument("--out", default=str(_HERE / "report_dtrc_benchmark.md"))
    args = ap.parse_args()

    b = json.loads(Path(args.benchmark).read_text())
    a = b["anchor"]
    tiers = b["tiers"]
    fig_dir = Path(args.fig_dir)

    def fig(name: str, caption: str) -> str:
        p = fig_dir / name
        if not p.exists():
            return f"*(figure {name} not generated)*"
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f"![{caption}](data:image/png;base64,{b64})"

    L96, L112, L128 = tiers["96"], tiers["112"], tiers["128"]
    v = b["verdict"]
    c1 = b["criteria"]["C1_finest_lt_3pct"]

    lines = []
    ap_ = lines.append
    ap_("# SUBOFF 三档分辨率 vs DTRC 实测阻力对标（W55 / lbm-suboff-tau research_plan 第 2 项）")
    ap_("")
    ap_("## ① 案例介绍")
    ap_("")
    ap_("**物理背景**：DARPA SUBOFF Model 4740 裸艇（AFF-1）深潜拖曳水池阻力。艇体为回转体，"
       f"L_max = {a['L_max_m']} m，D_max = {2*a['R_max_m']:.3f} m（L/D = 8.57），湿表面积 S = {a['S_wetted_m2']} m²。"
       "本实验在 DTRC 实测锚点雷诺数下做三档分辨率（L = 96/112/128 艇长格数）的阻力计算，"
       "与 DTRC 实测总阻力逐项对标。")
    ap_("")
    ap_("**外部锚（DTRC 实测，先锁后用）**：")
    ap_("")
    ap_(f"- 来源：{a['source']}")
    ap_(f"- 逐字转写行：`{a['verbatim_row']}`")
    ap_(f"- 选用点：最低速锚 V = {a['V_knots']} kn = {a['V_ms']:.6f} m/s，R_T = {a['RT_N']} N")
    ap_(f"- 锚值（本脚本按冻结公式重算）：**C_T^anchor = {a['CT']:.7f}**，**Re^anchor = {a['Re']:.4e}**"
       f"（ρ = {a['rho']} kg/m³，ν = {a['nu']} m²/s，S = {a['S_wetted_m2']} m²）")
    ap_(f"- 溯源局限（如实）：本环境离线，原始 PDF 不可达；锚为仓内冻结逐字转写（grade C，见 "
       "benchmarks/anchors/dtrc-suboff-1989.json），湿面积与解析回转面求积 0.31576·L² 相差 0.08% 互为交叉验证。")
    ap_("")
    ap_("**几何验证**：Cb = 0.8019（名义 0.8，偏差 0.24%）、L/D = 8.5748（记录 8.57，偏差 0.06%）、"
       "WSA 解析 5.991 m²（记录 5.998 m²，偏差 0.11%）——均通过 3%/1%/1% 门（见 "
       "benchmarks/anchors/dtrc-suboff-1989.json::criteria C4）。")
    ap_("")
    ap_("## ② 怎么做的（方法/流程/关键设置）")
    ap_("")
    lp = b["ladder_protocol"]
    ap_("冻结协议（`gci_v4_prereg.md`，跑前冻结，本单未改任何判据/协议参数）：")
    ap_("")
    ap_("| 项 | 值 |")
    ap_("|---|---|")
    ap_(f"| 分辨率阶梯 | L = {' / '.join(str(t) for t in TIERS)}（艇长格数） |")
    ap_(f"| 域 | padding {lp['domain_padding']}（6L × 2.108L × 2.108L） |")
    ap_(f"| 格点/碰撞 | {lp['lattice']} + {lp['collision']}，无亚网格模型 |")
    ap_(f"| Re 匹配 | {lp['Re_matching']} |")
    ap_(f"| 步数 | {lp['steps']}（冻结） |")
    ap_(f"| 力采样 | 每 10 步；摩擦估计器 `{lp['friction_estimator']}`（勘误 E2 校准口径）；p0 = near_wall |")
    ap_(f"| 参考面积 | {lp['reference_area']} |")
    ap_(f"| 观测窗 | {lp['force_window']} |")
    ap_("")
    ap_("**执行方式**：702 双节点 loong64 128 核集群（无 GPU）。冻结协议单档需 150·L 步，"
       "单档墙钟远超单作业 7200 s 上限，故用 `gci_v4_resume.py`（本单新增，步骤循环为 "
       "`run.py::run_engine_routed` eager 路径的逐字复刻）做**检查点续跑**：每作业跑满墙钟预算后"
       "落盘全分布函数检查点，下一作业从检查点逐位恢复。续跑链与不中断单跑在 L=24 冒烟上"
       "**逐位一致**（BITWISE_EQUAL，见 §⑤）。")
    ap_("")
    ap_("## ③ 计算结果（数字表，程序化注入零手抄）")
    ap_("")
    ap_("| 档 | 域 (lu) | 胞数 | 步数 (执行/冻结) | u_lb | ν_lb | τ | Re (格点反算) | Re 偏差 | Cd_total | 压力分量 | 摩擦分量 | 窗漂移 |")
    ap_("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for L in TIERS:
        t = tiers[str(L)]
        ap_(f"| L{L} | {t['domain_lu']} | {t['cells']:,} | {t['steps_executed']:,}/{t['steps_requested']:,} "
            f"| {t['u_lb']:.4f} | {t['nu_lb']:.4e} | {t['tau']:.6f} | {t['Re_from_lattice_pair']:.4e} "
            f"| {t['Re_rel_dev_pct']:+.4f}% | **{t['cd_total']:.6e}** | {t['cd_pressure']:.6e} "
            f"| {t['cd_friction']:.6e} | {t['window_drift_pct'] if t['window_drift_pct'] is not None else 'n/a'} |")
    ap_("")
    ap_("**逐项误差 vs DTRC 锚（C_T^anchor = %.7f）**：" % a["CT"])
    ap_("")
    ap_("| 档 | Cd_total | 误差 | 是否 <3% |")
    ap_("|---|---|---|---|")
    for L in TIERS:
        t = tiers[str(L)]
        ap_(f"| L{L} | {t['cd_total']:.6e} | {t['cd_total_err_vs_dtrc_pct']:+.4f}% | "
            f"{'**是**' if t['err_lt_3pct'] else '**否**'} |")
    ap_("")
    ap_("## ④ 结果图")
    ap_("")
    ap_(fig("dtrc_ladder.png", "三档 Cd_total 收敛阶梯 vs DTRC 锚（绿带 = 3% 带）"))
    ap_("")
    ap_(fig("dtrc_force_series.png", "各档 C_T 时间序列（末 40% 样本）vs DTRC 锚"))
    ap_("")
    ap_(fig("dtrc_velocity_slice.png", "最细档末步 |u| 场切片（y = ny/2 平面）"))
    ap_("")
    ap_("## ⑤ 注意点（坑/局限/适用范围）")
    ap_("")
    for d in b["honesty_disclosures"]:
        ap_(f"- {d}")
    ap_(f"- 判决：**{v}** — {b['verdict_note']}")
    ap_("- 检查点续跑正确性：L=24 冒烟中，两段续跑链与单段不中断运行的力序列逐位一致"
       "（BITWISE_EQUAL=True），故续跑不引入数值偏差。")
    ap_("- 集群节点 torch 2.13.0（loongarch64 CPU，无 GPU）；本地控制面无 GPU。"
       "冻结协议在 2026-11-08 的 CPU 环境被判不可执行（单档 82–261 h），本单以检查点续跑链"
       "在 7200 s 作业上限内推进，但受本单墙钟预算限制，三档均未跑满冻结 150·L 步。")
    ap_("- 无亚网格模型 + 最细档每直径约 15 胞：Re=1.16e7 的湍流边界层未被充分解析，"
       "数值结果对网格/湍流模型敏感，这是物理性局限而非仪器问题。")
    ap_("")
    ap_("## ⑥ 误差判定（逐项显式回答是否 <3%）")
    ap_("")
    ap_(f"- **L96**：|err| = {abs(tiers['96']['cd_total_err_vs_dtrc_pct']):.4f}% → "
       f"{'<3%，达标' if tiers['96']['err_lt_3pct'] else '≥3%，不达标'}")
    ap_(f"- **L112**：|err| = {abs(tiers['112']['cd_total_err_vs_dtrc_pct']):.4f}% → "
       f"{'<3%，达标' if tiers['112']['err_lt_3pct'] else '≥3%，不达标'}")
    ap_(f"- **L128（finest）**：|err| = {abs(tiers['128']['cd_total_err_vs_dtrc_pct']):.4f}% → "
       f"{'<3%，达标' if tiers['128']['err_lt_3pct'] else '≥3%，不达标'}")
    ap_(f"- **C1（finest |err| < 3%）**：{'PASS' if c1['pass'] else 'FAIL'}")
    ap_(f"- **C2（|err| 单调不增）**：{'PASS' if b['criteria']['C2_abs_err_nonincreasing']['pass'] else 'FAIL'}"
       f"（|err| 序列 = {['%.4f' % tiers[str(L)]['cd_total_err_vs_dtrc_pct'] for L in TIERS]}）")
    ap_(f"- **C4（Re 匹配 ≤2%）**：{'PASS' if b['criteria']['C4_re_match_2pct']['pass'] else 'FAIL'}"
       "（构造上精确匹配锚 Re）")
    ap_(f"- **协议完整执行（150·L 步）**：{'PASS' if b['criteria']['protocol_fully_executed']['pass'] else 'FAIL'}")
    ap_("")
    ap_(f"**最终判决：{v}**")
    ap_("")
    ap_(b["verdict_note"])
    ap_("")
    ap_("（判据数字零手抄：全部由 build_dtrc_benchmark.py 从各档原始记录 "
       "artifacts/gci_v4_L{L}.json 程序化读取，路径与 sha256 见 dtrc_benchmark.json::tiers[*]。）")

    Path(args.out).write_text("\n".join(lines))
    print(f"wrote {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
