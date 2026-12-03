# 交差核验审计 m29451：CASE-MCMP-LAPLACE 多组分静滴 Laplace 定律（TensorLBM）判级 L2 落表（verdict id=1176）

## ① 案例介绍

多组分（两组分 Shan–Chen MCMP）静止液滴 Young–Laplace 定律算例（算例池 `CASE-MCMP-LAPLACE`，feature_ledger 状态 open）。物理：周期域内组分 1 圆滴悬浮于组分 2 环境相，界面张力使滴内压力高于环境相，2D 圆滴满足 Δp=σ/R。几何：2D 周期方域，圆滴初始半径 R∈{12,16,20,24}（全协议）/ {12,16,20}（QUICK），n=96（全协议）/ 64（QUICK）。基准出处：ref=Δp=σ/R（Laplace 解析律，2D 圆滴/圆柱界面），容差 <5%（owner 算例池令，经 feature_ledger CASE-MCMP-LAPLACE 总账）。外部锚：Shan & Chen 1993 PRE 47 1815；Yuan & Schaefer 2006 Phys. Fluids 18 042101。

**审计对象**：m29451（task_key=case-mcmp-laplace-r2-rework4，返修轮 4，status=succeeded，PR #3204 已并入 main，merge commit ce976f617）。本单为交差核验——非重做。

## ② 怎么做的

审计流程（独立复核，非采信报告自述）：

1. **取证**：读 m29451 的 mission result（tensor_dev_missions.id=29451）、工作树 /root/tp-agent/work/m29451、origin/main 上 mcmp_laplace 目录的 git 历史（PR #3202/#3204 并入 + 治理合并 #3190 恢复历史工件）。

2. **基准裁判**：`SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='CASE-MCMP-LAPLACE'` 返回 **0 行**——该锚点从未登记进 tensor_benchmark_cases；判据回落到算例池总账（feature_ledger：ref Δp=σ/R，容差 <5%）。

3. **独立复算**：把 mcmp_laplace 目录复制到审计工作树，运行 `python benchmarks/case_pool/mcmp_laplace/run_case_v2.py --quick`（exit=0，约 2 min，128 核 loongarch64 本机短跑），与 m29451 工作树 summary.json 逐位比对。

4. **测试**：`pytest tests/benchmarks/test_case_mcmp_laplace_report.py tests/test_scmc_closed_virial.py tests/test_mcmp_laplace_anchor_gate.py` → 21 passed（30.7 s）。

5. **判级落表**：INSERT tensor_maturity_verdicts（verdict id=1176，level=2，verdict_by=board-audit）。

## ③ 计算结果（数字全部程序化注入自两份 summary.json，零手抄）

### 表 1｜全协议运行（2026-11-13，git_sha 9bcc6db6，n=96，steps 12000/20000；当前 origin/main 官方状态，治理合并 #3190 恢复）

| G12 | σ_fit（过原点） | R² | 逐点最大相对误差 | <5% |
|---|---|---|---|---|
| -2.5 | 0.18777 | 0.999636 | 2.54% | ✅ |
| -2.75 | 0.20435 | 0.999964 | 1.75% | ✅ |
| -3.0 | 0.21188 | 0.999980 | 1.76% | ✅ |

全协议 12 点最大逐点误差 = **2.54%**（<5% ✅；<3%：是）。

### 表 2｜m29451 交付的 QUICK v2 运行（2026-12-02，n=64，steps 2500/3000；审计员独立复算逐位一致）

| 指标 | got | 容差 | 判定 |
|---|---|---|---|
| cross_route_rel_err（per-interface，σ_flat/2） | 9.52% | <5% | ❌ |
| cross_route_rel_err（raw，σ_flat） | 45.24% | <5% | ❌ |
| max_rel_err_law（逐半径 σ 离散） | 25.00% | <5% | ❌ |
| r2（Δp vs 1/R 过原点拟合） | -0.1518 | ≥0.99（护栏） | ❌ |
| σ_laplace / σ_flat | 0.01936 / 0.03536 | — | — |
| tol_family_pass | false | — | ❌ |

mission 自带 checks 字段：`Cross-route error 9.52% > 5% tolerance (FAIL)`——与复算一致，honest FAIL。

## ④ 结果图

图 1：全协议 Laplace 律验证（Δp vs 1/R 与 σ_fit/R 参考线；逐点误差，最大 2.54%）。
![fig1](figures/fig1_laplace_full_protocol.png)

图 2：m29451 QUICK v2 运行——hero 液滴 rho1 场 + 三项判据 vs 5% 容差（全部 FAIL）。
![fig2](figures/fig2_m29451_quick_v2_fail.png)

## ⑤ 注意点

1. **双工件状态**：m29451 工作树 summary.json=QUICK v2（FAIL）；origin/main 当前 summary.json=全协议 round-3（Laplace 律 PASS，2.54%），系治理合并 #3190「Preserve historical bitwise evidence」恢复的 2026-11-13 历史工件（env.git_sha=9bcc6db6），**非 m29451 产出**。判级以 m29451 自身交付为准。

2. **基准裁判缺位**：tensor_benchmark_cases 无 CASE-MCMP-LAPLACE 行（0 行），判据只能回落到 feature_ledger 算例池总账；建议后续把本案登记进 tensor_benchmark_cases 以便机器复核。

3. **前审计 m29578（failed）的 L4 主张不成立**：其报告（tensor_reports id=26760）引用的 2.54%/0.39–1.18% 数字来自全协议 round-3 工件（更早 mission），与 m29451 自身 QUICK v2 交付（25%/9.52%）不符；且该审计单未落 verdict 表即 failed。

4. **绝对 σ 锚定不可达（honest negative，round-3 结论）**：闭合 virial 张量使平界面 flatness 0.39–1.18%（<5% ✅），但 σ_mech_closed 与 σ_Laplace 差 -84.1%、σ_EOS 差 +29.3%——本库总力为纯梯度力（无 Korteweg 应力），表面张力是格点尺度效应，绝对锚定在本力离散下不可达；半径无关性判据对公共倍数误差免疫，不受影响。

5. **QUICK v2 与全协议结果背离的归因**：QUICK 协议 n=64、steps 2500（液滴未充分松弛，commit 5f7bb9091 自述 spurious_u=0.0098），且 v2 的 cross-route 公式在最终代码中未应用 per-interface /2 修正（per_level 9.52% vs verdict 45.24% 同文件内不一致）——v2 路线本身未收敛到可判 PASS 的状态。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

| 关键量 | 基准 | got（m29451 交付 QUICK v2） | 误差 | <5%？ | <3%？ |
|---|---|---|---|---|---|
| Laplace 律逐半径 σ 离散 | <5%（算例池） | 25.00% | 25.00% | ❌ | ❌ |
| cross-route（per-interface） | <5%（算例池） | 9.52% | 9.52% | ❌ | ❌ |
| Δp vs 1/R 拟合 R² | ≥0.99（自设护栏） | -0.1518 | — | ❌ | ❌ |
| （对照）全协议 round-3 逐点最大误差 | <5%（算例池） | 2.54% | 2.54% | ✅ | 是 |

**结论**：m29451 自身交付（QUICK v2）对算例池判据 **honest FAIL**（9.52%/25% > 5%）；三件套中 run_artifacts 真实存在且审计员独立复算逐位一致、repro_cmd 可执行、impl 为真代码（非占位），但 benchmark ref vs got 未达容差 ⇒ **判级 L2（独立功能实现），不达 L4（基准验证）**。落表 verdict id=1176（level=2，board-audit），待 maturity_gate 自动裁定（预期 reopened=返修：需以全协议重跑 v2 路线或修复 v2 cross-route 公式后重新交差）。
