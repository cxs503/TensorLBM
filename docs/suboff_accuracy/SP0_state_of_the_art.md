# SUBOFF 阻力算准专项 SP0：现状盘点、归一化核实、误差预算与算力预算

**Headline — DONE —** 盘点 317 个仓内资产；主锚 Re=1.1647e7 下无可接受定常配置。数值最近的是 `S0-A1`：C_T=0.087989930，相对冻结参考 +2700.384%，CI95=32.600%，未定常；墙钟 107.268 s。归一化混用最大面积差为 16.093%。

状态：**待独立复核**。本单只读盘点与核算，未运行任何算例、未申请远程机时。

## 1. 案例、冻结判据与范围

对象为 DARPA SUBOFF 裸艇 AFF-1，L=4.356 m；主锚速度 3.045508480 m/s，Re=1.1647e7。冻结实验参考 C_T=0.003142，验收门为 ≤5%；同时显式回答严格 <3% 问题。参考数只来自仓内 `examples/suboff_experimental_resistance.py` 与 `benchmarks/LBM-SUBOFF-BENCH/case.json` 的转录。

盘点覆盖 317 个文件：benchmark_asset=74、documentation=164、example=27、registered_benchmark=20、script=32。包含指定 examples/benchmarks/scripts 路径、`docs/` 下全部 suboff 命名资产，以及 PR #3906、#3973、#3978 引入的文档。每个文件记录短提交号、日期、PR、SHA-256 与协议 §5 字段；缺失或歧义字段为 `null`，不猜测。机器清单见 `docs/suboff_accuracy/SP0_inventory.json`。

## 2. 方法与执行路径

1. 用 `tools/suboff_accuracy/sp0_inventory.py` 枚举范围并读取 git 历史；不执行求解器。
2. 对 JSON 递归提取协议字段，保留 JSON pointer；多值歧义不强行选值。对 Python 仅提取模块级字面量与静态命中行号。
3. 用 `tools/suboff_accuracy/sp0_report.py` 从原始 JSON 重新计算归一化、误差预算与墙钟，生成机器分析 `SP0_analysis.json` 和本报告；数字不手抄。
4. 对抗性自检：寻找反例、检查测试是否只执行代码、把未运行项标为 `not_run`，不把诊断当验证。

## 3. C_T 归一化核实

| 项目 | 取值 | 来源/结论 |
|---|---|---|
| 冻结 case 湿表面积 S_case | 5.998000000 m² | `benchmarks/LBM-SUBOFF-BENCH/case.json`；实验 Table 1 转录 |
| 解析裸艇湿表面积 S_analytic | 5.991554684 m² = 0.315764851 L² | `src/tensorlbm/suboff_cad.py::suboff_analytic_wetted_area`；与 `examples/suboff_experimental_resistance.py` 的 `wetted_area_lu2 * dx_m**2` 一致 |
| AD/部分 tournament 的 πDL | 6.955763270 m² = 1.160928 S_analytic | `src/tensorlbm/suboff_ad.py::SuboffAdConfig.drag_coefficient`；不是湿表面积 S |
| L² 口径 | 18.974736000 m² | 仅作换算基准；不是本专项 C_T 分母 |
| 2D 轴对称口径 | A_ref=D_lb×1 | `scripts/s0_suboff_2d_axisymmetric.py`；单位展向，不能与 3D C_T 直接比较 |

统一口径采用 **S_analytic**：`C_T=R_T/(0.5 rho V² S_analytic)`。冻结门参考仍为 0.003142，不因换算而改判。case WSA 对应的实验 C_T=0.003142066271；解析 S 对应 0.003145446297，相对位移 +0.108%。

| 原口径 | 换算到 S_analytic 的 C_T | 说明 |
|---|---|---|
| πDL | × 1.160927946 | 同力下 πDL 口径比解析 S 口径低 13.862% |
| case WSA=5.998 m² | × 1.001075734 | 用于冻结参考；差异很小但必须记录 |
| engineering WSA=5.922697 m² | × 0.988507545 | `examples/suboff_engineering_resistance.py` 的摩擦力口径 |
| L² | × 3.166913598 | 只有明确声明 L² 基准时才可换算 |
| 体素湿表面积 | × S_voxel/S_analytic | 必须用每次运行的 S_voxel；没有通用常数 |

混用清单：AD 与 shape-optimization 脚本用 πDL；tournament 证据把 πDL 标为 wetted area；DG/convergence/domain 脚本用体素湿表面积；2D 轴对称脚本用 D×1；engineering 脚本用 5.922697 m²；LBM bench 用 5.998 m²；experimental resistance 脚本用解析裸艇 S。上述口径不得直接互比。

## 4. 现有最优配置与反例

**主锚 Re=1.1647e7：无合格最优配置。** 只有 LBM-SUBOFF-BENCH 的 S0-A1 与 S0-A1-G0 明确记录该 Re；两者均未定常，且 C_T 误差远超 15% 不可接受门槛。

| 配置 | C_T | 相对 0.003142 | 热身流经 | 两半差 | CI95 | 定常 | 墙钟 s | 进程 |
|---|---|---|---|---|---|---|---|---|
| S0-A1 | 0.087989930 | +2700.384% | 0.450 | 22.366% | 32.600% | 否 | 107.268 | 8 threads |
| S0-A1-G0 | 0.093029891 | +2860.787% | 0.600 | 18.536% | 58.183% | 否 | 76.712 | 8 threads |

最近但**不参与排名**的诊断是 `suboff-v9-equivalent-l120-16k`：源记录未写 Re，不能冒充主锚。其 16k 均值在 case 口径 C_T=0.003115925、解析 S 口径 C_T=0.003119277，源误差 -0.832%；热身 3.0 流经、两半差 0.904%、CI95 9.905%，仍**未定常**。延长到 32k 后均值 75.641394 N、误差 -13.454%、CI95 32.122%，表观吻合被证伪。

## 5. 误差预算表

证据等级：A=同配置对照；B=跨配置推断；C=文献/转录。量级是现有证据能支持的范围，不是可相加的误差分解。

| 误差源 | 贡献估计（符号/量级） | 等级 | 车道 | 证据路径 |
|---|---|---|---|---|
| 分辨率/边界层 | 未知；跨配置诊断 L150/L120 阻力比 +17.043%，但两者均未定常且 v8 配置未记录，不能作为网格误差 | B | H1 | `docs/evidence/suboff-v8-equivalent-l150-rejected-r1.json`<br>`docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json` |
| 壁面处理与 ν_floor | 同配置交换高度 A/B：总阻力 -3.901%，压力 +35.669%，剪切 -13.521%；候选 y+ 失效且未定常。ν_floor 仅有 Re=1e5 的 NaN 失败，阻力贡献未知 | A（交换高度）；ν_floor 未知 | H2 | `docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json`<br>`docs/evidence/suboff-cd-blockage-normalized-r1.json` |
| 几何保真 | L120 体素/旋转体重面积 -2.350%、体积 -0.902%；若力不变，面积分母偏差给 C_T +2.407%。总阻力效应未知 | A | H5 | `docs/evidence/ad_opt120/eval_part_L120_baseline_r1.json`<br>`docs/evidence/ad_opt1/geometry_check.json` |
| Ma/压缩性 | 主锚 Re 的 Ma 阶梯贡献未知；仓内只有低 Re 或未定常敏感性，不能外推为 1–2% | B/未知 | H3 | `docs/suboff_hullform_campaign_20260824.md`<br>`docs/suboff-cfd-development-log-2026-08-01.md` |
| 计域与远场边界 | 固定 hull L24 的诊断域 48→64→80：Ct 相对变化 -0.974%、-0.692%（域增大使 Ct 下降）；仅诊断，生产计域贡献未知 | A（同配置除域）；外推 B | H4 | `docs/assets/suboff-domain/suboff_domain_convergence_artifact.json`<br>`docs/suboff_domain_convergence_study_r1.md` |
| 碰撞格式/闭合 | Cs=0.10→0.20 时一级加密面涡黏/分子黏比 2.024→3.062，无阻力结果，符号未知；保守力闭合数值误差约 0.012%，不等于物理闭合误差 | B | H7 | `docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json`<br>`docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json` |
| 统计不确定度 | v9 L120 16k 的表观误差 -0.832%、CI95 9.905%；32k 延长后误差 -13.454%、CI95 32.122%，均值移动 -12.728% | A | H6 | `docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json`<br>`docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json` |
| 归一化/参考口径 | πDL 面积比解析 S 大 16.093%；同力下 πDL 口径 C_T 低 13.862%。case WSA 口径相对解析 S 的参考 C_T 位移 +0.108%；2D 轴对称口径不可与 3D C_T 直接比较 | A（定义）；实验转录 C | H5/H3 | `src/tensorlbm/suboff_ad.py`<br>`examples/suboff_experimental_resistance.py`<br>`benchmarks/LBM-SUBOFF-BENCH/case.json`<br>`scripts/s0_suboff_2d_axisymmetric.py` |
| 吞吐（H8） | 直接物理误差贡献为 0/未知；只决定可负担的采样时长与分辨率，不能替代误差源对照 | B | H8 | `docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json`<br>`docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json`<br>`docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json` |

## 6. 算力预算粗表

只引用仓内读数。`墙钟=s/步×步数`；标为 extrapolated 的行不是新实验。不同代码、Re、精度、批次的读数不能当作同一 A/B，也不能把共享节点读数当独占。

| 类别 | L | 配置 | 批次 | 进程/卡 | 步数 | s/步 | 墙钟 s | 12000 步投影 h | 读数性质 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU | 40 | LBM G1, 8 threads | 未记录 | 8 | 1200 | 0.089390 | 107.268 | 0.298 | measured | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| CPU | 30 | LBM G0, 8 threads | 未记录 | 8 | 1200 | 0.063927 | 76.712 | 0.213 | measured | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| CPU | 240 | fast path, 1 node, P=16 | fast | 16 | 2000 | 0.244847 | 489.694 | 0.816 | extrapolated from carried-over mean | `docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json` |
| CPU | 240 | fast path, 1 node, P=16 | slow | 16 | 2000 | 0.628251 | 1256.502 | 2.094 | extrapolated from same-batch reference | `docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json` |
| CPU | 240 | fast path, 2 nodes, P=32 (16/node) | slow | 32 | 2000 | 0.384829 | 769.700 | 1.283 | measured | `docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json` |
| CPU | 120 | AD fast path, P=16 | fast | 16 | 200 | 0.437192 | 87.438 | 1.457 | timed loop; source wall_s includes setup | `docs/evidence/ad_opt120/timing.json` |
| GPU | 120 | AFF-1 four-level, finest L960, 3 devices | 未记录 | 3 | 1 | 27.157058 | 27.157 | 90.524 | one-step allocation smoke; not steady-state | `docs/evidence/suboff-l120-aff8-low-memory-allocation-r1.json` |
| GPU | 90 | AFF-1 four-level mixed precision, Re=1e6 | 未记录 | null | 180 | 4.438118 | 798.861 | 14.794 | measured pilot; no resistance result | `docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json` |
| GPU | 80 | tournament cumulant, Re=1000, 1 device | 未记录 | 1 | 5000 | 0.396615 | 1983.077 | 1.322 | measured low-Re reference | `benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json` |

CPU 快/慢批必须分列：fast 1 节点 P=16 的 0.244847 s/步与 slow 1 节点 P=16 的 0.628251 s/步来自不同批次/作业，不能据此声称批次加速比。唯一同批次跨节点对照是 slow 1→2 节点：0.628251→0.384829 s/步，源码效率 0.8163。GPU 的一步分配冒烟不能当稳态性能；mixed-precision pilot 无阻力结果；tournament 行是低 Re 参照。

## 7. 给 H1–H8 的“别做”清单

- H1：不要把 L90/L120/L150 的未定常诊断当网格收敛；先保证同配置、同统计窗口、同壁面源签名。
- H2：不要用移动交换高度把阻力拟合到实验；v23/v29 已证明压力与剪切会反向抵消，且 y+ 失效。
- H3：不要把低 Re 的 u_in 敏感性外推成主锚 Ma 误差；fp32 碰撞黏性恢复失败必须先排除。
- H4：不要把 48/64/80 域的诊断 <1% 变化外推成生产远场边界已收敛。
- H5：不要混用 πDL、L²、体素 S、5.998 m² 与解析 S；几何面积偏差和力偏差必须分开。
- H6：不要报 16k 窗口的 0.83% 表观误差；32k 延长已将其变成 -13.45%，CI95 32.12%。
- H7：不要把保守力代数闭合 0.012% 当物理闭合误差；SGS 黏性比已到 3.06，需独立敏感性。
- H8：不要用跨批次/跨代码读数排硬件优劣；只用同作业 A/B 或明确标为估算的预算。

## 8. 误差判定、限制与未做项

显式回答：主锚候选 S0-A1 是否 <3%？**否**（+2700.384%）；S0-A1-G0 是否 <3%？**否**（+2860.787%）。仓内 `verdict.json` 总判定为 `FAIL`，三个主锚 5% 通过数为 0。

精度诊断：v37 native fp32 在 Re=1e6 的力误差 +28.198%，各层碰撞黏性恢复误差最大 65.485%；该记录不是主锚阻力结果。

限制：部分历史证据缺 Re、批号、进程数、壁钟或完整配置；v8/v9 等记录不能强行补全。实验参考为仓内二次转录（等级 C）。本单未做求解器运行、远程作业、网格/时间收敛新实验、独立复核；这些均标为 `not_run`/`pending`，不是 passed。

自检与验证：清单脚本 `py_compile` 通过；317 条记录协议键齐全且路径唯一；每个新增文件执行严格站点扫描，输出 `[]`。报告数字由 `SP0_analysis.json` 程序化注入。纯文档任务不生成场量云图或误差曲线图，因为任务明确禁止跑算例，且本单产物是盘点/预算表而非新的场解。

## 9. 证据索引

- `docs/suboff_accuracy/SP0_inventory.json`：317 文件逐项清单、git 短史、JSON pointer。
- `docs/suboff_accuracy/SP0_analysis.json`：本报告所有数字的机器源。
- `docs/suboff_accuracy/SP0_state_of_the_art.md`：本报告。
- `tools/suboff_accuracy/sp0_inventory.py`、`tools/suboff_accuracy/sp0_report.py`：可复现盘点/核算脚本。

**处置：批准作为后续车道的公共起点；任何“已算准/已收敛/最优配置”结论仍需新实验与独立复核。**
