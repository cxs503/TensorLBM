# X02：仓内 SUBOFF C_T 对照表与来源审计

**DONE —** 26 条模拟 C_T 记录、6 个实验锚、15 个模拟来源已完成指针绑定；主锚可比记录 4 条（2 个构型），定常 0 条，过门 0 条。

状态：**待独立复核**。本单只读取仓内归档 JSON，不运行求解器、不申请远端机时。

## 1. 任务、对象与冻结判据

对象为 AFF-1 裸艇。主锚 Re=11647000，冻结门 C_T=0.003142；仓内 P1 转录为 Re=11647265.0912、C_T=0.003142066270531，与冻结门相差 0.002109183%。误差门为 ≤5%，严格带为 ≤3%。

Benchmark 源记录反算湿表面积为 5.991554683621 m²；本表据此确认其归一化属于解析裸艇湿表面积，而非 pi*D*L 代理。

## 2. 方法与可复现路径

1. 显式注册每个 C_T 的源文件与 JSON pointer；不做启发式抽取。
2. 逐行读取 Re、构型、分辨率、碰撞/壁面或摩擦估计、归一化和已有定常诊断。
3. 以冻结 C_T=0.003142 独立复算相对误差；只有构型、Re、归一化均匹配且定常的行才可过门。
4. 对 benchmark 主值/runner 全窗口均值、warmup 字段和 SP0 清单选字段做交叉审计。

复现：`python tools/suboff_accuracy/x02_literature_table.py --check`；测试：`pytest -q tools/suboff_accuracy/x02_test_literature_table.py`。

## 3. 模拟 C_T 对照表

| row_id | C_T | Re | L | 构型/归一化 | 定常 | 误差 % | 主锚可比 | 来源 pointer |
|---|---|---|---|---|---|---|---|---|
| bench:S0-A1:primary | 0.0879899299215 | 11647265.0912 | 40 | bare_hull/analytic_bare_wetted_area | 未定常 | 2700.44334569 | True | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/0/Ct_sim_primary |
| bench:S0-A1:runner_full_window | 0.0781502042591 | 11647265.0912 | 40 | bare_hull/analytic_bare_wetted_area | 未定常 | 2387.27575618 | True | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/0/Ct_sim_cv |
| bench:S0-A3:primary | 0.085631905679 | 23294530.1824 | 40 | bare_hull/analytic_bare_wetted_area | 未定常 | 2625.39483383 | False | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/1/Ct_sim_primary |
| bench:S0-A3:runner_full_window | 0.0749249615026 | 23294530.1824 | 40 | bare_hull/analytic_bare_wetted_area | 未定常 | 2284.62640046 | False | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/1/Ct_sim_cv |
| bench:S0-A5:primary | 0.0657192001533 | 31479094.8411 | 40 | bare_hull/analytic_bare_wetted_area | 未定常 | 1991.63590558 | False | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/2/Ct_sim_primary |
| bench:S0-A5:runner_full_window | 0.0358752631473 | 31479094.8411 | 40 | bare_hull/analytic_bare_wetted_area | 未定常 | 1041.79704479 | False | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/2/Ct_sim_cv |
| bench:S0-A1-G0:primary | 0.0930298908501 | 11647265.0912 | 30 | bare_hull/analytic_bare_wetted_area | 未定常 | 2860.849486 | True | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/3/Ct_sim_primary |
| bench:S0-A1-G0:runner_full_window | 0.111807828941 | 11647265.0912 | 30 | bare_hull/analytic_bare_wetted_area | 未定常 | 3458.49232785 | True | benchmarks/LBM-SUBOFF-BENCH/results.json#/solver_runs/3/Ct_sim_cv |
| tournament:re1000_cumulant | 0.0417859360045 | 1000 | 80 | bare_hull/piDL | WITHHELD | 1229.91521338 | False | benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json#/Cd_total |
| tournament:re1e5_rans_ke | 0.00662250008911 | 100000 | 80 | bare_hull/piDL | WITHHELD | 110.773395579 | False | benchmarks/tournament_suboff/evidence/sdaa/suboff_bench2_rans_re1e5_sdaa21.json#/Cd_total |
| tournament:re1e4_rans_ke | 0.010648626923 | 10000 | 80 | bare_hull/piDL | WITHHELD | 238.912378198 | False | benchmarks/tournament_suboff/evidence/sdaa/suboff_bench3_rans_re1e4_sdaa22.json#/Cd_total |
| re1000:L80:mix50 | 0.041513302 | 1000 | 80 | bare_hull/piDL | WITHHELD | 1221.23812858 | False | benchmarks/verified/suboff_re1000/result.json#/grids/0/Cd_tot |
| re1000:L48:mix50 | 0.040663808 | 1000 | 48 | bare_hull/piDL | WITHHELD | 1194.20140038 | False | benchmarks/verified/suboff_re1000/result.json#/grids/1/Cd_tot |
| re1000:L48:standard | 0.037925324 | 1000 | 48 | bare_hull/piDL | WITHHELD | 1107.04404838 | False | benchmarks/verified/suboff_re1000/result.json#/grids/2/Cd_tot |
| sail:formal:L96:mix50 | 0.0426486612928 | 1000 | 96 | with_sail/piDL_plus_appendage | WITHHELD | 1257.37305197 | False | benchmarks/verified/suboff_sail_resistance/formal_L96/result_L96.json#/Cd_total |
| sail:formal:L112:mix50 | 0.0444848717228 | 1000 | 112 | with_sail/piDL_plus_appendage | WITHHELD | 1315.81386769 | False | benchmarks/verified/suboff_sail_resistance/formal_L112/result_L112.json#/Cd_total |
| sail:formal:L128:mix50 | 0.045862176545 | 1000 | 128 | with_sail/piDL_plus_appendage | WITHHELD | 1359.64915802 | False | benchmarks/verified/suboff_sail_resistance/formal_L128/result_L128.json#/Cd_total |
| sail:ey2:L96:standard | 0.0385703619256 | 1000 | 96 | with_sail/piDL_plus_appendage | WITHHELD | 1127.57358134 | False | benchmarks/verified/suboff_sail_resistance/ey2_L96/result_L96.json#/Cd_total |
| sail:ey2:L112:standard | 0.0407686707737 | 1000 | 112 | with_sail/piDL_plus_appendage | WITHHELD | 1197.5388534 | False | benchmarks/verified/suboff_sail_resistance/ey2_L112/result_L112.json#/Cd_total |
| sail:ey2:L128:standard | 0.0423957734103 | 1000 | 128 | with_sail/piDL_plus_appendage | WITHHELD | 1249.32442426 | False | benchmarks/verified/suboff_sail_resistance/ey2_L128/result_L128.json#/Cd_total |
| sail:diag_bare:L96:mix50 | 0.0421102175211 | 1000 | 96 | bare_hull/piDL | WITHHELD | 1240.23607642 | False | benchmarks/verified/suboff_sail_resistance/diag_bare_L96/result_L96.json#/Cd_total |
| sail:diag_bare:L112:mix50 | 0.0440023541424 | 1000 | 112 | bare_hull/piDL | WITHHELD | 1300.45684731 | False | benchmarks/verified/suboff_sail_resistance/diag_bare_L112/result_L112.json#/Cd_total |
| sail:diag_bare:L128:mix50 | 0.0453056917217 | 1000 | 128 | bare_hull/piDL | WITHHELD | 1341.93799242 | False | benchmarks/verified/suboff_sail_resistance/diag_bare_L128/result_L128.json#/Cd_total |
| domain:domain_48 | 0.489985169358 | 200 | 24 | bare_hull/voxel_wetted_area | 未定常 | 15494.6903042 | False | docs/assets/suboff-domain/suboff_domain_convergence_artifact.json#/per_level_results/0/Ct |
| domain:domain_64 | 0.485215071548 | 200 | 24 | bare_hull/voxel_wetted_area | 未定常 | 15342.8730601 | False | docs/assets/suboff-domain/suboff_domain_convergence_artifact.json#/per_level_results/1/Ct |
| domain:domain_80 | 0.481858019698 | 200 | 24 | bare_hull/voxel_wetted_area | 未定常 | 15236.0286346 | False | docs/assets/suboff-domain/suboff_domain_convergence_artifact.json#/per_level_results/2/Ct |

## 4. 实验锚（只引仓内转录）

| id | configuration | hull_type | speed_kn | Re | C_T | source pointer |
|---|---|---|---:|---:|---:|---|
| AFF1-P1 | 1 | AFF-1 bare hull | 5.92 | 11647265.0912 | 0.00314206627053 | benchmarks/anchors/lbm-suboff-tau.json#/anchor_points/0 |
| AFF1-P2 | 1 | AFF-1 bare hull | 10 | 19674434.2757 | 0.00305155681549 | benchmarks/anchors/lbm-suboff-tau.json#/anchor_points/1 |
| AFF1-P3 | 1 | AFF-1 bare hull | 11.84 | 23294530.1824 | 0.00299197328793 | benchmarks/anchors/lbm-suboff-tau.json#/anchor_points/2 |
| AFF1-P4 | 1 | AFF-1 bare hull | 13.92 | 27386812.5117 | 0.00293580094261 | benchmarks/anchors/lbm-suboff-tau.json#/anchor_points/3 |
| AFF1-P5 | 1 | AFF-1 bare hull | 16 | 31479094.8411 | 0.00283927785478 | benchmarks/anchors/lbm-suboff-tau.json#/anchor_points/4 |
| AFF1-P6 | 1 | AFF-1 bare hull | 17.99 | 35394307.2619 | 0.00271342469297 | benchmarks/anchors/lbm-suboff-tau.json#/anchor_points/5 |

## 5. 关键反例与来源选择风险

### 5.1 主值 vs runner 全窗口均值

| run | primary C_T | runner C_T | primary−runner % |
|---|---:|---:|---:|
| S0-A1 | 0.0879899299215 | 0.0781502042591 | 12.5907868772 |
| S0-A3 | 0.085631905679 | 0.0749249615026 | 14.2902231269 |
| S0-A5 | 0.0657192001533 | 0.0358752631473 | 83.1880643873 |
| S0-A1-G0 | 0.0930298908501 | 0.111807828941 | -16.7948329458 |

S0-A1 的 post-warmup 主值比 runner 全窗口均值高 12.590786877224%。两者不是同一统计窗口，不能互换。

### 5.2 warmup 字段矛盾

| run | top-level warmup | averaging_window warmup | case frozen warmup |
|---|---:|---:|---:|
| S0-A1 | 0 | 600 | 600 |
| S0-A3 | 0 | 600 | 600 |
| S0-A5 | 0 | 600 | 600 |
| S0-A1-G0 | 0 | 600 | 600 |

### 5.3 SP0 清单选字段风险

SP0 清单对 solver_run 的 `C_T` 实际取到 `Ct_cv`（runner 全窗口均值），`C_T_ref` 取到 `ct_reference`（AFF-8 的 0.003667）。本表改用 `results.json` 的 `Ct_sim_primary` 与 `CT_ref_S0`，并保留 SP0 记录 pointer 供审计。

## 6. 定常性与可比性判定

26 条中：定常 0，未定常 11，证据不足 WITHHELD 15。主锚可比 4 条均为未定常；因此过门 0 条。主锚可比记录 4 条对应 2 个构型（每个构型含 primary 与 runner 两种窗口）。

本单不重算 CI95，只把协议 §4 阈值应用到源文件已记录的 split-half、trend、CI95 与可计算的热身/采样比例；缺失项写 `WITHHELD`，不补猜测值。

## 7. 误差判定

主锚最近可比行 `bench:S0-A1:primary`：C_T=0.087989929921516，相对冻结门误差 2700.443345688%，定常性=未定常。是否 <3%：**否**；是否 ≤5%：**否**。

全表算术 ≤5% 行数 0，≤3% 行数 0；低 Re 或不同归一化行即使算术接近也不得替代主锚。

## 8. 限制与未做项

- 未运行求解器；所有数值均来自仓内归档记录。
- 未重算置信区间；缺失诊断保留为 WITHHELD。
- 低 Re、带附体、pi*D*L 或体素面积归一化的行只作算术对照。
- 只报告总 C_T，不使用压差/摩擦分解作为判据。
- 未做新的网格/时间收敛、壁面模型或远场边界实验；未独立复核源记录本身的物理正确性。
- 未生成场量云图：本单没有新场解；结果图定位为 C_T–Re 对照图，仅在进展报告中生成，不作为仓内证据文件。

## 9. 证据索引

- `docs/suboff_accuracy/X02_literature_table.json`：机器表、全部 pointer、SHA-256、汇总与风险审计。
- `docs/suboff_accuracy/X02_literature_table.md`：本报告。
- `tools/suboff_accuracy/x02_literature_table.py`：确定性生成器与 `--check`。
- `tools/suboff_accuracy/x02_test_literature_table.py`：指针、算术、反例与门资格测试。

**处置：请求独立复核；当前证据不支持任何“主锚已算准/已定常”的结论。**
