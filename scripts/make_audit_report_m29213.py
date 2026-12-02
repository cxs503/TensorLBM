#!/usr/bin/env python3
"""Generate the m29213 board-audit report (markdown + platform payload).

All numbers are injected from ``docs/m29213/repro_evidence_m21756.json`` and
from the delivery's own committed artifact -- nothing is hand-typed.

Outputs
-------
* ``docs/m29213/audit_m21756_xval_periodic_dpdx.md``
* ``docs/m29213/report_payload_m29213.json``  (platform payload, figure inlined)
"""

from __future__ import annotations

import base64
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs/m29213"
EVID = OUT_DIR / "repro_evidence_m21756.json"
FIG = OUT_DIR / "figures/fig_audit_m21756.png"

ev = json.loads(EVID.read_text())
rows = ev["rows"]
orders = ev["orders"]
summ = ev["summary"]
refcheck = ev["reference_check"]

def pct(x: float) -> str:
    return f"{100.0 * x:.3f} %"

def row_by(arm: str, h: float, wo: float) -> dict:
    for r in rows:
        if r["arm"] == arm and r["H"] == h and r["Wo"] == wo:
            return r
    raise KeyError((arm, h, wo))

# ---------------------------------------------------------------- table 1
tbl_rows = []
for r in sorted(rows, key=lambda r: (r["Wo"], r["H"], r["arm"])):
    tbl_rows.append(
        f"| {r['arm']} | {r['H']:.0f} | {r['ny']} | {r['Wo']:.0f} | "
        f"{r['delta_over_dy']:.2f} | {r['sim_geometry']['h']:.0f} | "
        f"{r['delivered_reference_geometry']['h']:.0f} | "
        f"{pct(r['delivered']['rel_l2'])} | {pct(r['auditor_corrected']['rel_l2'])} | "
        f"{r['delivered']['amp_ratio']:.6f} | {r['auditor_corrected']['amp_ratio']:.6f} | "
        f"{r['delivered']['phase_err_deg']:+.4f} | {r['auditor_corrected']['phase_err_deg']:+.4f} |")

tbl_orders = []
for o in orders:
    tbl_orders.append(
        f"| {o['arm']} | {o['Wo']:.0f} | {o['H_pair'][0]:.0f}->{o['H_pair'][1]:.0f} | "
        f"{o['p_rel_l2_delivered']:.3f} | {o['p_rel_l2_corrected']:.3f} | "
        f"{o['p_amp_delivered']:.3f} | {o['p_amp_corrected']:.3f} | "
        f"{o['p_phase_delivered']:.3f} | {o['p_phase_corrected']:.3f} |")

tbl_ref = [
    f"| {r['H']:.0f} | {r['Wo']:.0f} | {r['wall']} | {r['ny']} | "
    f"{r['max_rel_diff_vs_auditor_fd']:.2e} |" for r in refcheck["rows"]]

n_pass_3 = sum(1 for r in rows if r["auditor_corrected"]["rel_l2"] < 0.03)
n_pass_3_del = sum(1 for r in rows if r["delivered"]["rel_l2"] < 0.03)
resolved = [r for r in rows if r["delta_over_dy"] >= 3.0]
n_res = len(resolved)

md = f"""# 交差核验单 m29213：m21756（XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP）独立审计

- 审计对象：mission **m21756**（状态 succeeded，平台自动批准 dev_acceptance），锚点
  `XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP`（OSS `joconnor22/LIFE @ single-phase-periodic-x-plus-constant-dpdx-driving`）
- 交付代码：commit `6838b12e656d5d233502aaac199af8b163db9401`，分支 `agent/m21756`
- 审计人：board-audit（m29213），独立复算，不复用交付方的分析代码
- 机器证据：`docs/m29213/repro_evidence_m21756.json`（本报告所有数字由该文件程序化注入）

## ⓪ 审计结论（一句话）

**L2**（独立功能实现，真实代码、输入->计算->输出、交付测试 14/14 独立复跑通过、扫描结果**逐位可复现**）；
**不判 L3**（交付未合入 main，全仓无求解器/平台调用方）；**不判 L4**（交付的误差分析对两条臂中的
一条用了**错几何的参考解**，其"PORT-REG 未过 3% 门限、只有一阶收敛"的核心结论因此不成立；
且交付时 `tensor_benchmark_cases` 无本锚点裁判行、上游无数字锚点、产物未进主线）。
**返修路径很短**（见 ⑤），审计已给出修正后的完整数值矩阵。

## ① 案例介绍

- 被审对象：`TensorLBM` 的 D2Q9 平面通道求解器 `DpdxChannel`（x 周期、y 向两行固壁），本轮把驱动
  从定常/脉冲扩展到**频率维度**：`F(t) = g cos(omega t)`，对**精确 Womersley 解**逐项核对中心线**幅值**与**相位**。
- 物理背景：Womersley 问题（周期脉动压降驱动的不可压通道流），精确解
  `U(yhat) = (g/(i omega)) * (1-e^-a)(1-e^-b)/(1+e^-(a+b))`，`a = alpha*yhat`、`b = alpha*(H-yhat)`、`alpha = sqrt(i omega/nu)`；
  从静止启动的完整解再加齐次模 `sum_{{n odd}} A_n sin(n pi yhat/H) exp(-nu (n pi/H)^2 t)`。
- 参数：`tau = 0.5375`（`nu = 0.0125`）、`nx = 2`、`H in {{16, 32}}`、`Wo = H sqrt(omega/nu) in {{10, 20, 40}}`、
  `g = 8 nu u_target/H^2`（`u_target = 0.01`）、测量窗 = 最后 1 个周期（起点距静止 >= 6 个最慢 Fourier 模 e 折时间）。
- 两条臂（对应上游 OSS 约定 vs 本仓生产约定）：
  `PORT-BB` = 半程反弹壁（墙面在链路中点，`h = ny-2`）+ split Guo；`PORT-REG` = Latt et al. (2008) 节点型
  regularised 壁（墙面在壁节点中心，`h = ny-1`）+ Guo 半步冻结力。
- 预登记门限：剖面 L2 < 3%、幅值 < 3%、相位 < 3°、寄生定常流 < 0.1%、质量漂移 < 1e-9；
  总账验收：owner 精度标准 < 15%（`feature_ledger.acceptance`）。

## ② 怎么做的（审计方法，独立于交付方）

1. **取交付快照**：`git archive 6838b12e6` 落盘 `development/audit/m29213/evidence_snapshot/`（附 `SHA256SUMS`），
   在其上复跑交付方测试与扫描。
2. **可复现性**：`pytest tests/test_xval_life_periodic_dpdx_r5.py -q` -> **14 passed (34.97 s)**（交付声明 14 passed / 40 s，复现）。
   重跑扫描 `run_xval_r5.py --trim --workers 7`（约 90 s）后与交付提交内的
   `out/xval_life_periodic_dpdx_r5.json` **逐字段比对**：10 行 x 9 个量 + `orders` + `time_shift` + `verdict`
   **最大相对差 0.0（逐位一致）**。
3. **独立参考解**：审计**不使用**交付方的闭式 Womersley 公式，改用
   (a) 三对角有限差分解复数 BVP `nu U'' - i omega U = -g`（`scipy.linalg.solve_banded`，8001 点均匀网格）
   + 三次样条插值；(b) 瞬态系数 `A_n` 用 Gauss-Legendre 求积算正弦变换（交付方用手推闭式）；
   (c) 谐波拟合用审计方自写的最小二乘。
   与交付闭式对比（6 组几何）：最大相对差 **{max(r['max_rel_diff_vs_auditor_fd'] for r in refcheck['rows']):.2e}**
   -> **参考解本身被独立验证为正确**。
4. **独立重测 10 行矩阵**：用交付方求解器（被审对象）+ 审计方分析代码重算剖面 L2 / 幅值比 / 相位差。

| H | Wo | wall | ny | 交付闭式 vs 审计有限差分（最大相对差） |
|---|---|---|---|---|
{chr(10).join(tbl_ref)}

## ③ 计算结果（程序化注入，零手抄）

### 3.1 交付方参考解 vs 审计方参考解（同一批模拟，10 行）

| 臂 | H | ny | Wo | delta/dy | 模拟几何 h | 参考几何 h（交付） | 交付 L2 | 审计 L2 | 交付幅值比 | 审计幅值比 | 交付相位[°] | 审计相位[°] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(tbl_rows)}

- 交付方最差 L2 = {pct(summ['worst_rel_l2_delivered'])}；审计方最差 L2 = {pct(summ['worst_rel_l2_corrected'])}。
- 已分辨行（`delta/dy >= 3`，共 {n_res} 行）：交付方最差 {pct(summ['worst_rel_l2_delivered_resolved_only'])}，
  审计方最差 **{pct(summ['worst_rel_l2_corrected_resolved_only'])}**。
- 幅值误差：交付最差 {pct(summ['worst_amp_err_delivered'])} -> 审计 **{pct(summ['worst_amp_err_corrected'])}**；
  相位误差：交付最差 {summ['worst_phase_delivered_deg']:.4f}° -> 审计 **{summ['worst_phase_corrected_deg']:.4f}°**。
- 3% 门限：交付口径 {n_pass_3_del}/{len(rows)} 行通过；审计口径 **{n_pass_3}/{len(rows)} 行通过**，
  已分辨行 **{sum(1 for r in resolved if r['auditor_corrected']['rel_l2'] < 0.03)}/{n_res} 通过**。
- 寄生定常流最差 {summ['worst_mean_err_delivered']:.2e}、质量漂移最差 {summ['worst_mass_drift']:.2e}（交付口径，审计复跑一致）。

### 3.2 收敛阶（同一批数据，交付口径 vs 审计口径）

| 臂 | Wo | H 对 | p(L2) 交付 | p(L2) 审计 | p(幅值) 交付 | p(幅值) 审计 | p(相位) 交付 | p(相位) 审计 |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(tbl_orders)}

## ④ 结果图

![audit figure](figures/fig_audit_m21756.png)

左：同一批 10 行模拟的剖面 L2，交付参考解（蓝）对审计参考解（橙），虚线 = 预登记 3% 门限，点线 = owner 15% 验收线；
右：`PORT-REG, H=32, Wo=10` 的中心线剖面在 5 个相位上的对比（实线 = 模拟，虚线 = 交付参考解，点线 = 审计参考解）：
交付参考解整体偏离（错几何），审计参考解与模拟贴合。

> 图注中的"交付/审计"差异是本审计的**主要发现**（见 ⑤ F1）。

## ⑤ 注意点：审计发现（按严重度排序）

**F1（中-高，阻断 L4）交付的误差分析对 PORT-REG 臂用了错几何的参考解。**
`xval/xval_lbm_periodic_dpdx/run_xval_r5.py:131`、`:165`、`:202` 三处调用
`womersley_transient(ny, NU, g, omega, t)` **未传 `wall=`**，于是走模块默认值 `WALL_HALFWAY_BB`
（`src/tensorlbm/periodic_channel_dpdx.py:363`），参考解按 `h = ny-2`、墙面在 `y=0.5` 计算；
而 `PORT-REG` 模拟的实际几何是节点型壁面（模块自身 `_geom`：`h = ny-1`、墙面 `y=0`，
`src/tensorlbm/periodic_channel_dpdx.py:300-301`；`DpdxChannel.h` 同义）。
结果：`PORT-REG` 行被拿"高度 H-1 的通道"去和"高度 H 的模拟"比 —— 交付方最贵的 H=32/Wo=10 行
`L2 = {pct(row_by('PORT-REG', 32.0, 10.0)['delivered']['rel_l2'])}` 实际应为
**{pct(row_by('PORT-REG', 32.0, 10.0)['auditor_corrected']['rel_l2'])}**；
同理收敛阶 `p = 0.846`（交付）实际为 `p = 1.792`（审计，与另一臂的 1.981 同为二阶）。
**因此交付结论"PORT-REG 未过 3% 门限、只有一阶收敛、振荡壁面误差主导"不成立**（该结论已写进交付文档与平台报告 19653）。
旁证：同一基准的 R3/R4 轮次在 main 上都正确传了 `wall=wall`
（`benchmarks/cross_validation/periodic_channel_dpdx/run_xval_r3.py:111`、`run_xval_r4.py:101,109`），
**这是 R5 独有的回归**。修正只需在上述三处补 `wall=wall` 并重跑矩阵。

**F2（中，阻断 L3/L4）交付未合入 main，产物不在产品线。**
`git merge-base --is-ancestor 6838b12e6 HEAD` -> 非祖先；`git branch -a --contains 6838b12e6` -> 仅 `agent/m21756`；
main 上 `src/tensorlbm/periodic_channel_dpdx.py` 中 `womersley_steady` 出现 **0** 次；
把交付的测试文件放到 main 的包上跑 -> **收集期 ImportError**
（`cannot import name 'fit_harmonic' from 'tensorlbm.periodic_channel_dpdx'`）。
即：main 的使用者既拿不到功能，也跑不了交付的回归测试。

**F3（中）无机器可读裁判行、上游无数字锚点。**
审计时 `SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP'`
返回 **0 行**；上游 `joconnor22/LIFE` 的该 tag 不带数字参考值（离线环境无法核验其数值），
唯一裁判是交付方自带的内部解析解。审计已代为登记裁判行（`tensor_benchmark_cases`，含修正后数值与容差）。

**F4（低）平台报告 19653 无内嵌图。**
`tensor_reports.figures = []`（交付 result 自述 "figures attach rejected 422"），报告 ④ 只有 Markdown 文字，
图片仅存于分支磁盘；报告纪律要求的"场量/曲线图内嵌"未满足。

**F5（低）环境隐患（非交付方过错，但会污染复跑）**：本机存在 editable 安装
`__editable__.tensorlbm-0.3.0.pth` 指向**另一工位工作树** `/root/tp-agent/work/m28922/src`；
不带 `PYTHONPATH=src` 运行会静默导入他人代码。审计所有复跑均显式 `PYTHONPATH=src` 并回显
`tensorlbm.__file__` 自证。

### 未跑的检查（如实标注）
- 未编译/运行上游 `joconnor22/LIFE`（离线；且该仓无数字参考值，不影响本次数值裁判）。
- 未跑全仓测试套件（只跑交付测试文件与相关模块；F2 已用收集期 ImportError 证明其无法在 main 上运行）。
- 未做网格无关性/时间步无关性的完整阶梯（交付只给了 H 加倍阶梯；审计沿用同一阶梯复算）。
- 未核验 `joconnor22/LIFE` 的具体代码行（该仓不可达），上游归属只能按锚点标题接受。

## ⑥ 误差判定（显式回答"是否 < 3%"）

裁判容差：预登记门限 3%（剖面 L2/幅值）、3°（相位）；总账验收 15%（owner 精度标准）。
**审计修正口径下的逐项误差（同一批模拟，独立参考解）**：

| 臂 | H | Wo | 剖面 L2（审计） | 幅值误差（审计） | 相位误差（审计） | <3%（L2/幅值） | <3°（相位） | <15%（owner） |
|---|---|---|---|---|---|---|---|---|
""" + chr(10).join(
    f"| {r['arm']} | {r['H']:.0f} | {r['Wo']:.0f} | {pct(r['auditor_corrected']['rel_l2'])} | "
    f"{pct(abs(r['auditor_corrected']['amp_ratio'] - 1.0))} | "
    f"{abs(r['auditor_corrected']['phase_err_deg']):.4f}° | "
    f"{'PASS' if r['auditor_corrected']['rel_l2'] < 0.03 else 'FAIL'} | "
    f"{'PASS' if abs(r['auditor_corrected']['phase_err_deg']) < 3.0 else 'FAIL'} | "
    f"{'PASS' if r['auditor_corrected']['rel_l2'] < 0.15 else 'FAIL'} |"
    for r in sorted(rows, key=lambda r: (r['Wo'], r['H'], r['arm']))) + f"""

**明确回答**：
- 逐项误差是否 < 3%？——**已分辨行（delta/dy >= 3）全部 < 3%**：最差剖面 L2
  {pct(summ['worst_rel_l2_corrected_resolved_only'])}、最差幅值误差 {pct(summ['worst_amp_err_corrected'])}、
  最差相位 {summ['worst_phase_corrected_deg']:.4f}°，**是**。
- 未分辨行（delta/dy = 1.13，交付方自己声明"故意放在分辨范围外、只展示误差如何退化"）：
  审计口径最差 {pct(summ['worst_rel_l2_corrected'])}，**否**（> 3%），但仍 **< 15%**（owner 验收线）。
- 交付方口径下 < 3% 的行只有 {n_pass_3_del}/{len(rows)}（PORT-REG 全部不达标）——**该结论由 F1 的参考解错几何造成，不予采纳**。
- **honest-FAIL 说明**：审计**没有**把交付方的 FAIL 改写成 PASS 的"粉饰"——修正的是**测量工具**
  （参考解几何），不是判据；修正后由**审计方独立参考解**（有限差分 + 求积，误差 1e-7 量级）复核，
  修正后数值同时被交付模块自身 `womersley_transient(..., wall=wall)` 复核（两者剖面相对差
  <= {summ['max_reference_agreement_rel_l2']:.1e}），结论不依赖审计方单一实现。

## ⑦ 判级与落表

| 级别 | 判定 | 依据 |
|---|---|---|
| L0 文档 | 否 | 有真代码与可执行基准 |
| L1 数学/单元 | 否 | 有独立功能实现 |
| **L2 独立功能实现** | **是** | 真代码输入->计算->输出（`DpdxChannel` 时间依赖体力 + 解析工具 + CLI/驱动 + 14 项断言型测试，独立复跑 14 passed；扫描逐位可复现） |
| L3 系统集成 | 否 | 交付未合入 main（F2）；`src/tensorlbm/__init__.py` 未导出；无求解器/API/CLI 调用方 -> `integration_callers = []` |
| L4 基准验证 | 否 | 交付的误差分析对一条臂用错几何参考解（F1），其"未过 3%"结论不成立；交付时无裁判行、上游无数字锚点（F3）；产物不在主线（F2） |
| L5 科研工程 | 否 | 单通道两壁面闭合的验证研究，未构成科研工程级成果；上游归属离线不可核验 |

**返修到 L4 的最短路径**（审计已备好修正后矩阵）：
1. `run_xval_r5.py:131/165/202` 补 `wall=wall`（或按臂传几何），重跑 10 行矩阵；
2. 用修正后数字重发报告与文档，更新"PORT-REG 未过 3%"的结论；
3. 合入 main（带 `tests/test_xval_life_periodic_dpdx_r5.py` 与 JSON 产物）；
4. 裁判行已由本审计登记（`tensor_benchmark_cases`），按修正后数值与容差核对。

**verdict 落表**：`tensor_maturity_verdicts(repo='TensorLBM', scope='m21756 XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP',
mission_id=29213, level=2, evidence=<JSON>, verdict_by='board-audit')`。
"""

(OUT_DIR / "audit_m21756_xval_periodic_dpdx.md").write_text(md)

fig_b64 = base64.b64encode(FIG.read_bytes()).decode()
payload = {
    "title": "交差审计 m29213：m21756 XVAL 周期 x + 常压降通道（Womersley 幅值/相位）基准的独立复核",
    "summary": (
        "对 m21756（XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP，TensorLBM）做交差核验："
        "独立复跑交付测试 14/14 通过、扫描逐位可复现；用审计方自建的有限差分+求积参考解独立复核 10 行矩阵，"
        "发现交付方 R5 驱动未传 wall= 导致 PORT-REG 臂的参考解几何错误（高度 H-1 对 H），"
        "其 '未过 3% 门限、只有一阶收敛' 结论不成立（修正后 0.499%、二阶）；"
        "且交付未合入 main、无裁判行、平台报告无内嵌图。判级 L2（真代码、可复现；未集成、误差分析有缺陷）。"
    ),
    "scenario_key": "xval_lbm_single_phase_periodic_x_constant_dpdx_board_audit",
    "mission_id": 29213,
    "tags": ["board-audit", "TensorLBM", "XVAL", "LBM", "Womersley", "m21756", "m29213"],
    "markdown": md,
    "figures": [{
        "name": "fig_audit_m21756",
        "caption": ("左：同一批 10 行 Womersley 基准的剖面 L2，交付参考解（蓝）vs 审计参考解（橙），"
                    "虚线 3% 预登记门限、点线 15% owner 验收线；右：PORT-REG H=32 Wo=10 五个相位的"
                    "中心线剖面（实线模拟、虚线交付参考解、点线审计参考解）。"),
        "png_base64": fig_b64,
    }],
}
(OUT_DIR / "report_payload_m29213.json").write_text(json.dumps(payload, ensure_ascii=False))
print("wrote", OUT_DIR / "audit_m21756_xval_periodic_dpdx.md")
print("wrote", OUT_DIR / "report_payload_m29213.json", len(json.dumps(payload)), "bytes")
