# SUBOFF AFF-1 OpenFOAM 12 reference band for the LBM accuracy campaign: normalization-safe conversion tool and comparison table (third attempt)

**Headline — DONE —** 交付 OpenFOAM Foundation 12 与 TensorFVM 独立求解器的湿面积口径参照带、可复跑换算工具和三张对照表；本单未运行算例，也不作精度验收结论。

## 1. 案例、来源与口径

对象为 DARPA SUBOFF AFF-1 裸艇，L=4.356 m、D=0.508 m、零攻角。OpenFOAM Foundation 12 工况为 U=3.046 m/s、ρ=998.2 kg/m³、μ=0.001002 Pa·s、Re_L=13,218,056.8096；阻力 Cd 的源口径为迎流面积 A_ref=πD²/4。独立求解器四档沿用同一物理工况，源表直接给出 F(N)。实验不确定度尚未建立。

本仓 SP0 的统一口径为解析裸艇湿面积 **S_analytic=5.991554683620843 m²**，定义 **C_T=R_T/(0.5ρU²S_analytic)**；冻结实验门参考仍为 0.003142，case WSA=5.998 m² 对应 C_T=0.0031420662705313055。来源：`docs/suboff_accuracy/SP0_state_of_the_art.md` §3 与 `docs/suboff_accuracy/SP0_analysis.json`。实验力值只从 `examples/suboff_experimental_resistance.py` 导入的 `src/tensorlbm/suboff_reference_data.py::SUBOFF_TOW_TANK_RESISTANCE_TABLE14` 读取。

换算关系：q=0.5ρU²=4630.7076956 N/m²，A_ref=πD²/4=0.2026829916389991 m²。OpenFOAM 行先算 F=Cd·q·A_ref，再算 C_T=F/(q·S_analytic)=Cd·A_ref/S_analytic；独立求解器行直接用源表 F 计算 C_T。RANS 的 Re_L 与 LBM 主锚 1.164726509120281e7 不同，因此只并排列出，不计算相对主锚的误差、偏差或通过判定。

来源记录以原表格单元格字符串保存于 `docs/suboff_accuracy/X181_of12_band_source.json`，并逐条绑定 TensorFVM 提交、源路径、整文件 SHA-256、表格行号、原文片段及片段 SHA-256。来源提交：`4cc3550ab06be362214e6fb51787cee2ffc0aa63`。

- OpenFOAM 源：`docs/verification-openfoam-suboff/grid-study/README.md`，SHA-256 `3717a9f7e78ef3f1835a246f37aa65e6c06159b0297cb74f63ae3ad18da06801`。
- 独立求解器源：`docs/verification-openfoam-suboff/standalone.md`，SHA-256 `0238fc5b46cce063578f20a7a22c1bd482fcc09284b391a4c413f2d37167fbb4`。

## 2. 计算方法与复现

工具：`tools/suboff_accuracy/x181_of12_band.py`。它严格校验来源字段、原始字符串与数值的一致性、来源片段 SHA-256；可选 `--source-root` 时还校验整文件 SHA-256 与片段存在性。缺来源、哈希不符或原始值不一致均 fail-closed。输出机读 JSON：`docs/suboff_accuracy/X181_of12_band.json`。

```bash
python3 tools/suboff_accuracy/x181_of12_band.py
python3 tools/suboff_accuracy/x181_of12_band.py --check
python3 -m pytest -q tests/test_suboff_of12_band.py
```

## 3. 计算结果

### 表 (a) OpenFOAM Foundation 12 四网格

Cd 三分量均为迎流面积口径；F 与相对 87.40 N 偏差由工具从 Cd 复算。C_T 为 SP0 湿面积口径。

| record_id | 网格 | 单元 | 迭代 | Cd | 压力 Cd | 黏性 Cd | F (N) | 相对 87.40 N (%) | C_T (SP0) | Re_L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| of12:382279 | 原网格 | 382279 | 800 | 0.091811496 | 0.013889513 | 0.077921983 | 86.1711200151 | -1.40604117262 | 0.00310580970362 | 13218056.8096 |
| of12:404467 | 尾端修正粗网格 | 404467 | 600 | 0.091734124 | 0.013815218 | 0.077918906 | 86.0985013106 | -1.48912893521 | 0.00310319235482 | 13218056.8096 |
| of12:835814 | 中网格 | 835814 | 1000 | 0.091320777 | 0.011392361 | 0.079928417 | 85.7105479987 | -1.93301144312 | 0.00308920960561 | 13218056.8096 |
| of12:1379617 | 细网格 | 1379617 | 1000 | 0.091206551 | 0.010317542 | 0.080889009 | 85.6033393943 | -2.05567575022 | 0.00308534555552 | 13218056.8096 |

四网格 C_T(SP0) 范围 0.00308534555552–0.00310580970362，均值 0.00309588930489；F 范围 85.6033393943–86.1711200151 N。

### 表 (b) TensorFVM 独立求解器四档

F 为源表值；C_T 由该 F 按 SP0 湿面积口径换算。

| record_id | 目录 | 分辨率 | 单元 | 步 | Cd | 压力 Cd | 黏性 Cd | F (N) | 相对 87.40 N (%) | C_T (SP0) | Re_L |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standalone:64512 | clean | 96×16×42 | 64512 | 700 | 0.093804546 | 0.010440026 | 0.08336452 | 88.042 | 0.734553775744 | 0.00317324061562 | 13218056.8096 |
| standalone:94208 | body2-a | 128×16×46 | 94208 | 700 | 0.092497194 | 0.009090886 | 0.083406308 | 86.815 | -0.669336384439 | 0.00312901665166 | 13218056.8096 |
| standalone:153600 | clean-fine | 160×20×48 | 153600 | 1100 | 0.092246501 | 0.008604742 | 0.083641759 | 86.579 | -0.939359267735 | 0.00312051065696 | 13218056.8096 |
| standalone:192000 | xfine-resumed | 192×20×50 | 192000 | 940 | 0.09190783 | 0.008259746 | 0.083648084 | 86.262 | -1.30205949657 | 0.00310908523188 | 13218056.8096 |

四档 C_T(SP0) 范围 0.00310908523188–0.00317324061562，均值 0.00313296328903；F 范围 86.262–88.042 N。

### 表 (c) 本仓已归档 LBM C_T

29 行中，26 行来自 `docs/suboff_accuracy/X02_literature_table.json`，3 行来自 `docs/suboff_accuracy/H2_archived_reanalysis.json`。其中 8 行 `normalization_class=analytic_bare_wetted_area`，使用 SP0 统一口径；其余 21 行保留源归档的 πDL、πDL+附体、体素湿面积或 H2 的 wetted_area_lu2 口径，不静默换算，`SP0 canonical=no`。定常三件为 half-mean drift、linear trend、CI95 half-width；源缺诊断时保留 WITHHELD。

| row_id | C_T | Re | normalization | SP0 canonical | half-drift (%) | trend (%) | CI95 (%) | 状态 | 源路径 |
|---|---:|---:|---|---|---:|---:|---:|---|---|
| bench:S0-A1:primary | 0.0879899299215 | 11647265.0912 | analytic_bare_wetted_area | yes | 22.365572 | 17.887122 | 32.600039 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A1:runner_full_window | 0.0781502042591 | 11647265.0912 | analytic_bare_wetted_area | yes | 25.070518 | 26.308942 | 116.604156 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A3:primary | 0.085631905679 | 23294530.1824 | analytic_bare_wetted_area | yes | 25.006904 | 66.557253 | 37.513531 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A3:runner_full_window | 0.0749249615026 | 23294530.1824 | analytic_bare_wetted_area | yes | 123.147589 | 174.785705 | 56.965908 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A5:primary | 0.0657192001533 | 31479094.8411 | analytic_bare_wetted_area | yes | 90.822581 | 170.203659 | 62.050087 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A5:runner_full_window | 0.0358752631473 | 31479094.8411 | analytic_bare_wetted_area | yes | 8.824265 | 15.623025 | 4.683922 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A1-G0:primary | 0.0930298908501 | 11647265.0912 | analytic_bare_wetted_area | yes | 18.535988 | 44.901697 | 58.183183 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| bench:S0-A1-G0:runner_full_window | 0.111807828941 | 11647265.0912 | analytic_bare_wetted_area | yes | 73.353840 | 110.369643 | 53.385750 | 未定常 | `benchmarks/LBM-SUBOFF-BENCH/results.json` |
| tournament:re1000_cumulant | 0.0417859360045 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json` |
| tournament:re1e5_rans_ke | 0.00662250008911 | 100000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/tournament_suboff/evidence/sdaa/suboff_bench2_rans_re1e5_sdaa21.json` |
| tournament:re1e4_rans_ke | 0.010648626923 | 10000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/tournament_suboff/evidence/sdaa/suboff_bench3_rans_re1e4_sdaa22.json` |
| re1000:L80:mix50 | 0.041513302 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_re1000/result.json` |
| re1000:L48:mix50 | 0.040663808 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_re1000/result.json` |
| re1000:L48:standard | 0.037925324 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_re1000/result.json` |
| sail:formal:L96:mix50 | 0.0426486612928 | 1000 | piDL_plus_appendage | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/formal_L96/result_L96.json` |
| sail:formal:L112:mix50 | 0.0444848717228 | 1000 | piDL_plus_appendage | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/formal_L112/result_L112.json` |
| sail:formal:L128:mix50 | 0.045862176545 | 1000 | piDL_plus_appendage | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/formal_L128/result_L128.json` |
| sail:ey2:L96:standard | 0.0385703619256 | 1000 | piDL_plus_appendage | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/ey2_L96/result_L96.json` |
| sail:ey2:L112:standard | 0.0407686707737 | 1000 | piDL_plus_appendage | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/ey2_L112/result_L112.json` |
| sail:ey2:L128:standard | 0.0423957734103 | 1000 | piDL_plus_appendage | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/ey2_L128/result_L128.json` |
| sail:diag_bare:L96:mix50 | 0.0421102175211 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/diag_bare_L96/result_L96.json` |
| sail:diag_bare:L112:mix50 | 0.0440023541424 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/diag_bare_L112/result_L112.json` |
| sail:diag_bare:L128:mix50 | 0.0453056917217 | 1000 | piDL | no | WITHHELD | WITHHELD | WITHHELD | WITHHELD | `benchmarks/verified/suboff_sail_resistance/diag_bare_L128/result_L128.json` |
| domain:domain_48 | 0.489985169358 | 200 | voxel_wetted_area | no | WITHHELD | WITHHELD | WITHHELD | 未定常 | `docs/assets/suboff-domain/suboff_domain_convergence_artifact.json` |
| domain:domain_64 | 0.485215071548 | 200 | voxel_wetted_area | no | WITHHELD | WITHHELD | WITHHELD | 未定常 | `docs/assets/suboff-domain/suboff_domain_convergence_artifact.json` |
| domain:domain_80 | 0.481858019698 | 200 | voxel_wetted_area | no | WITHHELD | WITHHELD | WITHHELD | 未定常 | `docs/assets/suboff-domain/suboff_domain_convergence_artifact.json` |
| H2:wm60_re12e6 | 0.0108240510707 | 12000000 | archived_h2_wetted_area_lu2 | no | 0.018002 | 0.045250 | 0.024129 | stationary | `docs/suboff_accuracy/H2_archived_reanalysis.json` |
| H2:wm60_re12e6_nf5 | 0.201365589674 | 12000000 | archived_h2_wetted_area_lu2 | no | 7.606211 | 22.195120 | 5.197139 | not_stationary | `docs/suboff_accuracy/H2_archived_reanalysis.json` |
| H2:wm120_re12e6_archived_partial | -0.0238729055343 | 12000000 | archived_h2_wetted_area_lu2 | no | 2.127940 | 21.041378 | 18.483526 | not_stationary_incomplete | `docs/suboff_accuracy/H2_archived_reanalysis.json` |

## 4. LBM 与 RANS 参照带的相对位置

OpenFOAM 12 四网格的 C_T(SP0) 为 0.00308534555552–0.00310580970362，独立求解器四档为 0.00310908523188–0.00317324061562；两者 Re_L 均约 1.32180568096e7。LBM 主锚归档行 `bench:S0-A1:primary` 的 C_T 为 0.0879899299215，Re=11647265.0912，定常三件分别为 22.365572%、17.887122%、32.600039%，状态为未定常。

这些数字仅给出相对位置：RANS 参照带与 LBM 行的 Re、求解器、壁面/湍流处理、几何与网格证据、统计成熟度均不同；本单不将 RANS 带作为 LBM 验收门，也不由并列数值推出任何精度判定。

## 5. 注意点与限制

- OpenFOAM 12 源报告明确未建立实验不确定度；本单不补造不确定度。
- RANS 与 LBM 主锚 Re 不同，未做 ITTC 或其它 Re 修正，也未直接相减。
- 非 SP0 canonical 的 LBM 行只保留原口径；缺少力、面积或 Re 的行不被强行转换。
- 缺失定常诊断保持 WITHHELD；不以零值或其它车道的数据填补。
- H1 未产生有效 C_T；H7 为含发散/不完整记录的碰撞闭合诊断，缺少完整定常三件，未提升进入本对照表。
- 本单没有运行求解器、没有生成新场解、没有做网格/时间收敛或场级对标。

## 6. 待做

TensorFVM 生产网格车道将导出参考场数据集（对称面切片、尾流站位、艇面 Cp 表）。届时可建立同 Re、同几何、同站位定义的 LBM 场级对标：先做坐标与归一化映射，再比较对称面速度/压力、尾流站位速度亏损与湍动量、艇面 Cp 曲线；力级 C_T 只作为场级比较的伴随标量，不替代场级证据。

## 7. 证据索引

- `docs/suboff_accuracy/X181_of12_band_source.json`：8 条来源记录、原始字符串、提交/路径/哈希与原文片段。
- `docs/suboff_accuracy/X181_of12_band.json`：换算结果、29 行 LBM 归档、口径与限制的机器读源。
- `tools/suboff_accuracy/x181_of12_band.py`：换算、严格来源校验、终端表与 `--check`。
- `tests/test_suboff_of12_band.py`：换算数学、来源完整性、SHA-256、fail-closed、Re 隔离、表/JSON 一致性与可复跑测试。
