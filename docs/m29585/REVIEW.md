# m29585 — 独立复核 LBM-MCMP-POISEUILLE-2LAYER（R1）

**判定：PASS**（复核对象：m29421 的 PASS 报告；本单不信任上轮，全部独立重算/重跑）

## 裁决要点

上轮 PASS 的命门是「参考值修正」：设计参考 Q_total=1.1264（cell-centre 约定 H=32, h=16）
→ verified 参考 1.024066（half-way 约定 H=31, h=15.5）。本单独立核实三步：

1. **参考值算术**（`audit_independent_ref.py`，从零推导，不 import 仓内 analytic.py）：
   - cell-centre：Q_total=1.126400, u_ifc=0.051200 → 与 spec 的 1.1264/0.0512 **逐位吻合**
   - half-way：Q_total=1.024066 → 与上轮 verified 值**逐位吻合**
   - 两个参考值都算对了；差别只在壁面约定。
2. **壁面约定**（裁决关键）：仓内单相 wall-calibration 控制实验
   （`benchmarks/verified/mcmp_stratified_poiseuille/REPORT.md` §2、
   `docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md` §13 C1）实测 post-streaming bounce-back
   的无滑移面在 **half-way**（H=ny-2）：单相 Q 误差 H=ny-1 为 -9.2%，H=ny-2 为 -0.12%（ny=33）。
   本单独立重跑佐证：got Q_mix=1.006035 距 half-way 参考 -1.76%、距 cell-centre 参考 -10.69%，
   interface_crossing=15.60≈15.5 → 仿真实现的是 half-way 几何，设计参考是错误几何。
   参考值修正=文档化可复现测量，**非造假**。
3. **造假检查**：`git show d63ce1b03 --stat` → m29421 仅新增 4 文件（全在
   `benchmarks/LBM-MCMP-POISEUILLE-2LAYER/` 内）；harness（analytic.py/run_sweep.py）
   相对 origin/main 零改动；run.py 无硬编码 got（独立重跑逐位复现 1.006035327911377）；
   容差未放宽（5%）；spec 参考值未改。

## 误差（独立重跑 got vs 参考）

| 参考 | Q_ref | err Q_total | <3% | <5% gate |
|---|---|---|---|---|
| half-way/component | 1.024066 | -1.761% | 是 | 是 |
| half-way/mixture | 0.997527 | +0.853% | 是 | 是 |
| cell-centre/component（设计参考，透明性） | 1.126400 | -10.686% | 否 | 否 |
| cell-centre/mixture（透明性） | 1.097209 | -8.310% | 否 | 否 |

u_interface（half-way）：component +0.094% / mixture -0.321%，均 <3%。

## 局限

- 30000 步未达稳态（steady=False）；仓内 109200 步记录 cp_ny33_viscous_guo_long 达稳态
  Q_mix=1.0038（err -2.0%/+0.6%），与本判定一致。
- 未独立复跑单相 wall-calibration 控制实验（依赖仓内已归档记录 REPORT.md §2）。

## 工件

- `audit.json`（判定与证据索引）· `audit_independent_ref.py`（独立闭式解）
- `rerun_output.json`（独立重跑原始输出）· `audit_figure.png`（剖面+误差图）
- 论文级报告已发布（id 26782）
