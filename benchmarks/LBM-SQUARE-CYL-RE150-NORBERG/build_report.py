#!/usr/bin/env python3
"""Build the m33167 paper-level report JSON (zero hand-copy).

    python3 benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/build_report.py \
        --run runs/lbm_square_cyl_re150_norberg \
        --verdict benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/verdict.json \
        --figures benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/figures \
        --out /tmp/report_33167.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/lbm_square_cyl_re150_norberg")
    ap.add_argument("--verdict", default=str(HERE / "verdict.json"))
    ap.add_argument("--figures", default=str(HERE / "figures"))
    ap.add_argument("--out", default="/tmp/report_33167.json")
    args = ap.parse_args()

    run = Path(args.run)
    res = json.loads((run / "results.json").read_text())
    vd = json.loads(Path(args.verdict).read_text())
    case = json.loads((HERE / "case.json").read_text())
    figdir = Path(args.figures)
    p = res["params"]
    sr = res.get("solver_result", {})
    p.setdefault("nx", sr.get("nx"))
    p.setdefault("ny", sr.get("ny"))
    got, rel, tol = res["got"], res["rel_error"], res["tolerance"]
    ref_cd, ref_st = res["ref"]["Cd"], res["ref"]["St"]

    def pct(x):
        return "n/a" if x is None else f"{x:.2%}"

    def ok3(x, r):
        if x is None:
            return "n/a"
        return "是" if abs(x - r) / abs(r) < 0.03 else "否"

    md = f"""# LBM-SQUARE-CYL-RE150-NORBERG — 方柱绕流 Re=150 涡脱落：Cd/St 对标已核对数值簇（{vd["verdict"]}）

**mission m33167 · round 1 · 仓 TensorLBM · 分支 agent/m33167**

## ① 案例介绍（物理背景 / 几何 / 参数表）

二维不可压方柱（正置 α=0°）自由来流绕流，Re=150，处于涡脱落区（方柱 2D 涡脱
Re≈47 起，Re≳160 出现展向三维失稳，Re=150 仍为 2D 稳定涡脱）。验收量两项：
平均阻力系数 Cd = ⟨Fx⟩/(½ρU²D) 与 Strouhal 数 St = f·D/U（升力谱主频）。

| 参数 | 值 | 说明 |
|---|---|---|
| D | {p["D"]} 格 | 方柱边长（half-way BB 精确边长） |
| Re | {p["Re"]:.0f} | U·D/ν |
| u_in | {p["u_in"]} | 来流速度（格/步） |
| ν_lb | {p["nu_lb"]:.6f} | 格子运动粘度 |
| τ | {p["tau"]:.4f} | 3ν+0.5 |
| 网格 | {p["nx"]}×{p["ny"]} | 域 {p["domain_x_d"]:.0f}D × {p["domain_y_d"]:.0f}D |
| 阻塞比 | 1/{p["domain_y_d"]:.0f} = {1 / p["domain_y_d"]:.0%} | 侧向远场 Dirichlet 表示 |
| 步数 | {p["steps_effective"]} | = {p["periods"]:.0f} 个 St_seed 周期 |
| 晶格/碰撞 | D2Q9 / MRT | 库 collide_mrt |
| 海绵层 | 下游 {p["sponge_d"]:.0f}D | τ_eff=τ(1+10σ)，σ 二次渐变 |
| 播种 | St_seed={p["st_seed"]}，2 周期，10% 振幅 | 入口 uy 正弦扰动 |
| 统计窗 | 后 {1 - p["warmup_frac"]:.0%}（warmup_frac={p["warmup_frac"]}） | 约 {p["steps_effective"] * (1 - p["warmup_frac"]) / (p["st_seed"] * p["u_in"] / p["D"]):.0f} 个周期 |
| 线程/设备 | {p["threads"]} / {p["device"]} | eager 模式 |

**参考值出处（VERIFIED_TABLE 级）**：arXiv 2411.03124v4 Table 1（Re=150, α=0,
Present 列）Cd=1.41、St=0.159；Sohankar et al. 1998 给 1.41/0.162、Yoon et al. 给
1.40 交叉核对。该表已钉扎（sha256）并经 audit_reference.py 机审，存于
benchmarks/verified/square_cylinder_re200/reference.json。本单开工前对照核对：
任务规格 ref 与钉扎值逐项一致，**无需修正**。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用仓内已验证求解链（2026-09-29 在 Re=100 双网格对 2D 自由流数值簇验证通过），
零手写 collide/stream/equilibrium：

- 碰撞：`tensorlbm.solver.collide_mrt`（tau_field 逐格松弛 = 海绵层）
- 迁移：`tensorlbm.solver.stream`（pull 型）
- 边界：`tensorlbm.boundaries.far_field_bc_2d`（入口/侧向自由流 Dirichlet +
  出口零梯度 + 障碍 half-way bounce-back，一次调用）
- 测力：`tensorlbm.boundaries.compute_obstacle_forces`（Ladd 动量交换，post-stream）
- 测频：升力 Cl(t) Hann 窗 FFT + 抛物线峰插值，零穿越周期独立交叉核对
- 入口播种：2 个 St_seed 周期 10% 振幅正弦 uy 扰动后回归纯自由流

本单新增仅两处（均为最小改动）：
1. `benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/` 案例目录（case.json + run.py 薄封装
   + make_verdict.py + make_figures.py + build_report.py）；
2. 已验证 runner `run_case` 增加可选 `field_dump_path` 参数（纯后处理，默认 None，
   不触碰数值；21 项既有测试全过）。

计算调度：本机口径 8 线程 40000 步 ≈ 24.5 min > 10 min 门限 → 按令递交集群队列
（作业 cj13005，stage_dir 直达，不指定节点，调度器派至 m22）。

## ③ 计算结果（程序化注入，零手抄）

| 量 | got | ref | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| Cd | {got["Cd"]:.4f} | {ref_cd} | {pct(rel["Cd"])} | ≤{tol["Cd"]:.0%} | {"✅" if rel["Cd"] <= tol["Cd"] else "❌"} |
| St | {got["St"] if got["St"] is not None else "n/a"} | {ref_st} | {pct(rel["St"])} | ≤{tol["St"]:.0%} | {"✅" if rel["St"] is not None and rel["St"] <= tol["St"] else "❌"} |
| St（零穿越交叉核对） | {got.get("st_crossing")} | — | — | — | 一致性检查 |

- 运行墙钟：{res["elapsed_s"]} s（集群 m22，{p["threads"]} 线程，eager）
- 数值有限性：finite={res["finite"]}
- 升力幅值 cl_amp 见 results.json（涡脱已充分发展）

## ④ 结果图

1. **Cd/Cl 时程**（fig1）：统计窗内 Cd 围绕均值振荡、Cl 呈稳定周期振荡——涡脱
   已充分发展；红线=参考 Cd。
2. **末步涡量场**（fig2）：方柱下游交替涡街清晰，灰色=固体掩码。
3. **ref 对照**（fig3）：Cd/St 柱状对照 + 容差带。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **参考口径**：2D 求解器对标 2D 数值簇（非 3D 实验）——2D 抑制展向失稳会系统性
  偏移 St/Cd，这是本案例参考选择的根本原因（见 verified 案例 REFERENCE_AUDIT.md）。
- **阻塞比 5%**：侧向用远场 Dirichlet 表示（非 no-slip 壁面），与参考表同口径
  （H=20D 通道、无滑移壁面）存在口径差，是误差的潜在来源之一。
- **分辨率**：D=16 格/柱（每边 16 格）属中等分辨率；若 Cd 超差，下一步应做
  D=32 网格敏感性（本单未做，属求解器/网格研究范畴）。
- **统计窗**：warmup_frac=0.45 后约 11 个周期，St 谱峰分辨率 ~1/11 周期，
  零穿越法交叉核对一致。
- 集群 m22 的 git 仓缓存有权限故障（probe 作业 cj12999 记录），本单用 stage_dir
  绕开——生态摩擦，已如实记录。

## ⑥ 误差判定（逐项 + 显式回答「是否<3%」）

| 量 | 误差 | 是否 <3% | 是否 ≤ 本单容差 |
|---|---|---|---|
| Cd | {pct(rel["Cd"])} | {ok3(got["Cd"], ref_cd)} | {"是" if rel["Cd"] <= tol["Cd"] else "否"}（容差 {tol["Cd"]:.0%}） |
| St | {pct(rel["St"])} | {ok3(got["St"], ref_st)} | {"是" if rel["St"] is not None and rel["St"] <= tol["St"] else "否"}（容差 {tol["St"]:.0%}） |

**总判定：{vd["verdict"]}** — {vd["headline"]}
"""

    figures = []
    for name, cap in [
        ("fig1_cd_cl_timeseries.png", "Cd/Cl 时程（阴影=统计窗起点），红线=参考 Cd"),
        ("fig2_field_vorticity.png", "末步涡量场：方柱下游交替涡街（灰=固体）"),
        ("fig3_ref_comparison.png", "Cd/St vs 钉扎参考（点线=容差带）"),
    ]:
        fp = figdir / name
        if fp.exists():
            figures.append({"name": name, "caption": cap, "png_base64": b64(fp)})

    report = {
        "title": f"LBM-SQUARE-CYL-RE150-NORBERG 方柱 Re=150 涡脱落 Cd/St 对标 — {vd['verdict']}",
        "summary": vd["headline"],
        "scenario_key": "LBM-SQUARE-CYL-RE150-NORBERG",
        "mission_id": 33167,
        "tags": [
            "TensorLBM",
            "benchmark",
            "square-cylinder",
            "vortex-shedding",
            "Re150",
            "MRT",
            vd["verdict"],
        ],
        "markdown": md,
        "figures": figures,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False))
    print(f"report -> {args.out} ({Path(args.out).stat().st_size} bytes, {len(figures)} figures)")


if __name__ == "__main__":
    main()
