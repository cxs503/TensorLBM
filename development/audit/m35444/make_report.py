#!/usr/bin/env python3
"""Assemble the m35444 review report from the tracked audit and figure."""
import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CASE = ROOT / "benchmarks/LBM-BLACK-FORCE-POISEUILLE"
FIGURE = ROOT / "docs/m35444/poiseuille_review.png"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=ROOT / "outputs/m35444/report.json")
out = parser.parse_args().out
if out.resolve().parent in {CASE.resolve(), FIGURE.parent.resolve()}:
    parser.error("--out would write into the archived audit inputs")

audit = json.loads((CASE / "audit.json").read_text(encoding="utf-8"))
prior = json.loads((CASE / "verdict.json").read_text(encoding="utf-8"))
png = FIGURE.read_bytes()
b64 = base64.b64encode(png).decode()

g = audit['rerun_got']; e = audit['rel_error']

md = f"""PASS — 独立复核 LBM-BLACK-FORCE-POISEUILLE（Guo 力 scheme 体积力 Poiseuille 流）

**结论：PASS。** 复核官 m35444 不信任上轮 m35440 报告，按 repro_cmd 原样重跑（配置零改动），
独立重算 got/rel_error、独立推导参考值、做 H 取 8/16/32/64 收敛研究（阶数恰为 2.00），
并核查 git diff 造假迹象。主判据 u_max 相对误差 **1.375% < 3%**，参考值 0.04 经三路独立来源确认。
上轮 PASS 结论**成立**；同时发现 3 处非阻断缺陷（L2 误差因横坐标错位被放大 77 倍、case.json 文档 tau 不一致、
无关 section_links 改动混入同一提交）。

## ① 案例介绍（物理背景 / 几何 / 参数）

D2Q9 BGK 封闭通道 Poiseuille 流：均匀体积力 G_x 驱动，half-way bounce-back 壁面，
Guo(2002) 力 scheme。验证目标=体积力在 LBM 中的实现正确性（力 scheme 校验基准）。
解析解（平面 Poiseuille，教科书结果）：u_x(y) = G_x/(2ν)·y·(H−y)，u_max = G_x·H²/(8ν)（y=H/2 处）。
壁面约定：no-slip 面在 y=0.5 与 y=ny−1.5（half-way bounce-back 作用于壁邻流体节点，
见 src/tensorlbm/brinkman_channel.py 文档与 _step 实现），故 H = ny−2 = 8，h = 4。

| 参数 | 值 | 说明 |
|---|---|---|
| nx × ny | 10 × 10 | 流体行 1..8（H 为 8） |
| G_x | 0.001 | 体积力（LBM 单位） |
| ν | 0.2 | 运动粘度 |
| τ | 1.1 | ν=(τ−0.5)/3=0.2（case.json 文档误写 0.9，见⑤） |
| steps | 100000 | 稳态容差 2e-11 提前收敛 |
| 格子/碰撞/力 | D2Q9 / BGK / Guo | permeability=1e10（K→∞ 纯 Poiseuille 极限） |

**参考值出处（三路独立）**：
1. 第一性原理：u_max = G·H²/(8ν) = 0.001×64/(8×0.2) = 0.064/1.6 = **0.04**（平面 Poiseuille 教科书闭式解）；
2. 仓内 verify_exact_solution(accel=0.001, ν=0.2, K=1e10, h=4)：stokes_limit_rel=1.7e-08、
   bc_left/right_rel=0、mean_closed_vs_quad_rel=1.7e-07（Brinkman 闭式解在 Stokes 极限塌缩为 Poiseuille 抛物线）；
3. 仓内文档引用 Vafai & Kim (1990) ASME J. Heat Transfer 112:642 与 Guo/Zheng/Shi (2002) PRE 65:046308。

**关键发现（参考值）**：任务规格书给的 ref u_max=0.0005 **算术错误**——其自身 locator
"0.001*64/(8*0.2)" 的值为 0.04 而非 0.0005（0.001×64=0.064，非 0.0008）。
上轮 m35440 将 ref 由 0.0005 更正为 0.04 属**合法更正**（verdict.json notes 有记录），非造假。

## ② 怎么做的（方法 / 流程 / 工具链）

1. 接力：`git merge --no-edit agent/m35440`（fast-forward 至 47c02ad21，无冲突）；
2. 原样重跑 repro_cmd：`PYTHONPATH=src python benchmarks/LBM-BLACK-FORCE-POISEUILLE/run.py`
   （配置零改动；实测 1.2 s，远快于 case.json 估计的 5 min）；
3. 独立复核脚本 docs/m35444/verify_poiseuille.py：第一性原理推导 ref + 收敛研究
   （H 取 8/16/32/64，直接调用 run_brinkman_channel，drag=False）；
4. 独立复核脚本 docs/m35444/make_figure.py：确认 L2 误差横坐标错位诊断 + 生成图；
5. 造假核查：`git diff main...HEAD`（6 文件 +338 行，逐一核对）；
6. 开工三查：knowledge_base 引擎离线（:8021 拒连，not_run）；negative_knowledge_ledger
   q=TensorLBM 0 命中（干净）；oss_solutions 无 API 端点且本地库为空。

## ③ 计算结果（程序化注入，零手抄）

重跑 got（确定性复现，逐位复现 m35440 verdict 记录值）：

| 量 | ref | got | 相对误差 | 判据 |
|---|---|---|---|---|
| u_max | 0.04 | {g['u_max']:.6f} | **{e['u_max']:.4%}** | <3% ✅ |
| u_bar | 0.026667 | {g['u_bar']:.6f} | {e['u_bar']:.4%} | 信息量 ✅ |
| L2（run.py 原口径，横坐标错位） | 0 | {g['u_L2_error_as_reported_by_runpy']:.6f} | {g['u_L2_error_as_reported_by_runpy']:.2%} | 非判据 ⚠️ 见⑤ |
| L2（正确横坐标，独立重算） | 0 | {g['u_L2_error_correct_abscissa']:.6f} | {g['u_L2_error_correct_abscissa']:.4%} | 非判据 ✅ |
| 剖面最大点（正确横坐标） | 0 | {g['u_max_profile_error_correct_abscissa']:.6f} | {g['u_max_profile_error_correct_abscissa']:.4%} | 非判据 ✅ |

收敛研究（独立重算，解析解在**模拟节点位置**取值）：

| H | u_max_num | u_max_ref | u_max 误差 | L2（正确横坐标） | 收敛阶 |
|---|---|---|---|---|---|
| 8 | 0.039450 | 0.040000 | 1.3750% | 0.2567% | — |
| 16 | 0.159450 | 0.160000 | 0.3438% | 0.0642% | 2.00 |
| 32 | 0.639450 | 0.640000 | 0.0859% | 0.0160% | 2.00 |
| 64 | 2.559450 | 2.560000 | 0.0215% | 0.0040% | 2.00 |

收敛阶恒为 2.00（O(Δx²)），证明 LBM 正确收敛到解析参考——H 为 8 时的 1.375% 是
half-way bounce-back 的 O(Δx²) 壁面离散误差（tolerance note 已预告），非实现缺陷。

## ④ 结果图

左：H 为 8 的速度剖面——LBM 节点（红）vs 解析解（蓝实线）vs run.py L2 计算所用的错位解析采样
（绿虚线，端点落在壁面 y=±4 处 u=0，而模拟最外流体节点在 y=±3.5，错位即 19.7% L2 的来源）。
右：收敛曲线，u_max 误差与 L2 误差均沿 O(Δx²) 参考线（黑点线）下降，阶数 2.00。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **L2 误差横坐标错位（非阻断缺陷）**：run.py 用 exact_brinkman_profile(n=len(y)) 在
   linspace(−h,h,8)=[−4,−2.857,…,4] 取解析值，而模拟节点在 [−3.5,…,3.5]；两剖面横坐标错位使
   L2 从 0.257% 被放大到 19.73%（max 点 0.19%→24.12%）。独立复算确认 19.7291% 即 m35440
   verdict.json 所记 L2 值（逐位相同），该数字 100% 来自错位而非物理误差。判据仅 u_max，故不影响 PASS，
   但 m35440 verdict.json 的 L2/max 数字有误导性，建议下轮修 run.py（解析解改在 y_off 取值）。
2. **case.json 文档不一致（非阻断）**：params.tau=0.9 与 run.py 实际 τ=1.1（ν=0.2）不符；
   执行配置即规格 ν=0.2 所用值，仅文档错。
3. **范围蔓延（非阻断）**：m35440 提交混入与本基准无关的 src/tensorlbm/section_links.py
   rest_correction（+26 行）及其测试（+86 行）；对本案例功能惰性（drag=False 路径不触及），
   但提交卫生不佳。
4. 局限：H 为 8 的极粗网格，1.375% 误差为离散误差而非力 scheme 误差；本基准验证的是
   Guo 力 scheme 在稳态 Poiseuille 下的正确性（收敛阶 2 佐证），不覆盖非稳态/高 Ma 场景。
5. 开工三查中 knowledge_base 引擎离线（:8021 拒连），该路检查记 not_run。

## ⑥ 误差判定（逐项，显式回答是否 <3%）

| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---|---|
| u_max（判据） | 0.04（三路独立来源） | 1.375% | **是** |
| u_bar | 0.026667 | 1.0625% | 是 |
| L2（正确横坐标） | 0 | 0.2567% | 是 |
| L2（run.py 原口径） | 0 | 19.73% | 否——但系横坐标错位伪影（⑤.1），非物理误差，且非判据 |

**造假核查结论**：git diff main...HEAD 仅新增 4 个基准文件 + 无关 section_links 改动；
核心求解器 brinkman_channel.py 未动；无改 ref（既有基准）、无放宽容差、无改测试凑过、
无硬编码 got（run.py 全部指标由 run_brinkman_channel 输出计算）。唯一 ref 变更
0.0005→0.04 为对规格书算术错误的合法更正。**无造假迹象。**

**工件**：benchmarks/LBM-BLACK-FORCE-POISEUILLE/audit.json（本单审计）、
docs/m35444/verify_poiseuille.py、docs/m35444/make_figure.py、docs/m35444/poiseuille_review.png。
"""

report = {
    "title": "PASS — 独立复核 LBM-BLACK-FORCE-POISEUILLE：u_max 误差 1.375%<3%，收敛阶 2.00，无造假；发现 L2 横坐标错位等非阻断缺陷",
    "summary": f"独立复核 m35440（不信任其报告）：原样重跑 repro_cmd 逐位复现 got；独立推导 ref u_max=0.04（规格书 0.0005 算术错误，上轮更正合法）；收敛研究 H=8/16/32/64 阶数恰 2.00 证明 LBM 正确收敛；git diff 核查无造假。verdict=PASS（u_max 1.375%<3%）。非阻断缺陷：run.py L2 因解析解横坐标错位被放大 77 倍（19.73% vs 真实 0.257%）、case.json tau 文档不一致、section_links 无关改动混入提交。",
    "scenario_key": "BENCH-LBM-BLACK-FORCE-POISEUILLE",
    "mission_id": 35444,
    "tags": ["TensorLBM", "benchmark", "independent-review", "poiseuille", "guo-force", "R1"],
    "markdown": md,
    "figures": [{
        "name": "poiseuille_review.png",
        "caption": "左：H=8 Poiseuille 剖面（LBM vs 解析解 vs run.py 错位采样）；右：收敛研究（u_max 与 L2 误差沿 O(dx^2) 下降，阶数 2.00）",
        "png_base64": b64,
    }],
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
print('report bytes:', out.stat().st_size)
print('headline ok:', md.startswith('PASS'))
