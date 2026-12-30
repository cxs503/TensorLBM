# X258 — SP0 误差预算数值闭环与可加性审计

**DONE —** 12/12 项原始数值复算一致；9 个误差源中可相加项=0；主锚 0/3 通过 5%；基准 4/4 未定常。

## 1. 范围与方法

本单不运行求解器。所有数字从仓内原始 JSON 重新计算，并与 SP0 或原始证据中的记录值比较。误差源进入物理 RSS 预算必须同时满足：同配置、同参考口径、定常、物理效应可分离；任一不满足即只可作为诊断或保持未知。

## 2. 数值复算

| ID | 量 | 复算值 | 记录值 | 最大相对差 |
|---|---|---:|---:|---:|
| C01 | S0-A1 transcribed reference C_T | C_T_ref=0.00314206627053 | C_T_ref=0.00314206627053 | 0.000e+00 |
| C02 | S0-A3 transcribed reference C_T | C_T_ref=0.00299197328793 | C_T_ref=0.00299197328793 | 0.000e+00 |
| C03 | S0-A5 transcribed reference C_T | C_T_ref=0.00283927785478 | C_T_ref=0.00283927785478 | 3.055e-16 |
| C04 | S0-A1 post-warmup C_T from raw series | C_T_post_warmup=0.0879899299215 | C_T_post_warmup=0.0879899299215 | 0.000e+00 |
| C05 | S0-A3 post-warmup C_T from raw series | C_T_post_warmup=0.085631905679 | C_T_post_warmup=0.085631905679 | 0.000e+00 |
| C06 | S0-A5 post-warmup C_T from raw series | C_T_post_warmup=0.0657192001533 | C_T_post_warmup=0.0657192001533 | 0.000e+00 |
| C07 | S0-A1-G0 post-warmup C_T from raw series | C_T_post_warmup=0.0930298908501 | C_T_post_warmup=0.0930298908501 | 0.000e+00 |
| C08 | pi-D-L normalization area and C_T shift | piDL_area_excess_pct=16.0927945584, piDL_ct_drop_pct=13.8620097997 | piDL_area_excess_pct=16.0927945584, piDL_ct_drop_pct=13.8620097997 | 0.000e+00 |
| C09 | case-WSA to analytic-WSA reference shift | reference_basis_shift_pct=0.107573354822, C_T_ref_analytic=0.00314544629663 | reference_basis_shift_pct=0.107573354822, C_T_ref_analytic=0.00314544629663 | 1.379e-16 |
| C10 | v9 16k-to-32k mean and reference-error shift | mean_shift_pct=-12.7276953939, err_16k_pct=-0.831978727399, err_32k_pct=-13.4537824032 | mean_shift_pct=-12.7276953939, err_16k_pct=-0.831978727399, err_32k_pct=-13.4537824032 | 0.000e+00 |
| C11 | wall-exchange signed resistance effects | total_resistance_pct=-3.90083055166, pressure_resistance_pct=35.6686069474, wall_shear_resistance_pct=-13.5211568438 | total_resistance_pct=-3.90083055166, pressure_resistance_pct=35.6686069474, wall_shear_resistance_pct=-13.5211568438 | 0.000e+00 |
| C12 | domain 48->64->80 diagnostic C_T changes | abs_change_48_64_pct=0.973518814011, abs_change_64_80_pct=0.691868832445 | abs_change_48_64_pct=0.973518814011, abs_change_64_80_pct=0.691868832445 | 7.702e-15 |

12 项检查的最大相对差为 7.702e-15，阈值 1e-12。

## 3. 主锚与定常阻塞

| 运行 | Re | C_T | 参考 C_T | 相对偏差 % | 5% | 3% | 定常 |
|---|---:|---:|---:|---:|---|---|---|
| S0-A1 | 1.164727e+07 | 0.087989929922 | 0.003142066271 | +2700.384280 | 否 | 否 | 否 |
| S0-A3 | 2.329453e+07 | 0.085631905679 | 0.002991973288 | +2762.054485 | 否 | 否 | 否 |
| S0-A5 | 3.147909e+07 | 0.065719200153 | 0.002839277855 | +2214.644903 | 否 | 否 | 否 |

四个基准序列均因热身不足 2 FTT、完整 FTT 块数为 0 而未定常；因此 CI95 无定义，不能把表观均值吻合当作精度证据。

## 4. 误差源可加性裁决

| 来源 | 车道 | 分类 | 量化诊断 % | 可相加 | 原因 |
|---|---|---|---:|---|---|
| 分辨率/边界层 | H1 | unknown | n/a | 否 | Cross-configuration diagnostics are nonstationary; the v8 configuration is incomplete. No same-configuration stationary grid triplet exists. |
| 壁面处理与 nu_floor | H2 | diagnostic_only | 3.900831 | 否 | Only one sampling convective time is available and neither trajectory is stationary. Scaled mean y+ is outside the declared wall-model policy; nu_floor has no quantified resistance effect. |
| 几何保真 | H5 | diagnostic_only | 2.406603 | 否 | The quantified effect is area-denominator-only under fixed force. The coupled geometry-to-force effect is not measured. |
| Ma/压缩性 | H3 | unknown | n/a | 否 | Available sensitivity is low-Re or nonstationary and cannot be extrapolated to the main anchor. No fixed-Re stationary Mach ladder at the anchor is admitted. |
| 计域与远场边界 | H4 | diagnostic_only | 0.973519 | 否 | The source is a 20-step Re=200 diagnostic and explicitly withholds convergence. It is not the production far-field configuration. |
| 碰撞格式/闭合 | H7 | unknown | n/a | 否 | No stationary same-configuration C_T comparison exists. The 0.012% closure residual is bookkeeping; the 3.06 SGS ratio is a viscosity diagnostic, not resistance error. |
| 统计不确定度 | H6 | diagnostic_only | 12.727695 | 否 | Both windows are nonstationary and the mean moves materially with extension. A window-dependent shift is not an additive physical error. |
| 归一化/参考口径 | H5/H3 | diagnostic_only | 13.862010 | 否 | This is a definition conversion, not a physical error source. The experimental reference is a grade-C in-repo transcription. |
| 吞吐 | H8 | excluded | n/a | 否 | Throughput changes affordable sampling and resolution but is not itself a physical resistance error. |

分类计数：{"diagnostic_only": 5, "excluded": 1, "unknown": 3}。物理总误差界保持 `null`；最大单项诊断分量 35.668607% **不是**总误差上限，禁止求和或 RSS。

## 5. 关键反例

- v9 16k → 32k：均值偏移 -12.727695%，相对转录参考由 -0.831979% 变为 -13.453782%。
- πDL 与解析湿面积混用：面积差 16.092795%，同力 C_T 差 13.862010%。
- 壁面交换：总阻力 -3.900831%，压力 +35.668607%，剪切 -13.521157%；反向抵消且未定常。

## 6. 参考资格与误差判定

实验参考为仓内二次转录（等级 C），未对原始实验数据作独立核验。所有偏差只相对该转录值。A1 冻结门参考为 0.003142，按该值复算偏差为 +2700.443346%，5% 裁决仍为否；表内 A1 使用 case 口径 0.003142066271，与 SP0 一致。三个主锚速度点是否 <3%：**否**；是否 <5%：**否**。由于可相加误差源为 0，**无法给出物理总误差是否 <3% 的结论**，这不是通过。

## 7. 复现

```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x258_sp1_budget.py --check
PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x258_test_sp1_budget.py
```

## 8. 限制与未做项

- No flow-solver step was run; this is a reanalysis of checked-in evidence.
- The historical v9 raw per-step series is absent, so its CI95 cannot be independently rebuilt from raw samples.
- Some historical evidence lacks Reynolds number or complete configuration; those terms remain unknown.
- No different-model independent review was performed.
- 未运行：Full repository test suite。
- 未运行：New solver or remote campaign。
- 未运行：Filesystem permissions, symlink, and concurrent-writer behavior。
- 未运行：Independent review by another model。

资源：0 远端作业、0 GPU、0 节点·小时；仅容器内 JSON 复算与 focused pytest。独立复核：**待独立复核**。

处置：approve_with_notes_as_inventory; request_changes_before_physical_error_budget_use。
