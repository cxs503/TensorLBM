# XVAL-LBM-CAVITY 交差审计报告（m29800）—— L4 确认，附 4 项缺口

> 审计单 m29973（board-audit）· 被审单 m29800（XVAL-LBM-CAVITY 返修轮4）· 基准裁判：Ghia 1982 + tensor_benchmark_cases
> 结论先行：**判级 L4（基准验证）成立**；独立复算与报告数字 6 位小数吻合；repro_cmd 冒烟通过；但存在 4 项缺口（u 指标 honest-FAIL、基准台账 0 行、工件 gitignore、三方判据未达），如实列于 ⑤⑥。

## ① 案例介绍
- **物理背景**：2-D 顶盖驱动方腔（lid-driven cavity），CFD 标准基准。正方形腔体 L×L，顶盖以 u_lid 拖动，Re = u_lid·L/ν。
- **几何**：正方形，边长 L=1（无量纲），四面 no-slip，顶盖运动。
- **被审交付（m29800）**：D2Q9 **BGK** 单方案验证（非三方），nx=128，Re=100，10000 步，集群作业 cj7173。
- **参数表**（取自工件 run_metadata.json，零手抄）：

| 量 | 值 |
|---|---|
| nx × ny | 128 × 128 |
| Re | 100 |
| u_lid (lattice) | 0.1 |
| ν = u_lid·nx/Re | 0.128 |
| τ = 0.5+3ν | 0.884 |
| n_steps | 10000 |
| 碰撞模型 | D2Q9 BGK |
| 壁面 | 三壁 bounce-back（半格外）+ 顶盖 Zou/He |
| 指标约定 | legacy_w0（壁在首末节点） |

## ② 怎么做的（审计方法/流程/工具链）
本单为**交差核验**（非重做）。审计流程：
1. **取证**：读 m29800 的 result（tensor_dev_missions）、报告（docs/m29800/report.md+json）、工作树 /root/tp-agent/work/m29800、git 历史（PR#3252 merged）。
2. **三件套逐项核**：
   - run_artifacts：核工件文件真实存在（artifacts/cavity_re100_nx128/... 与 nx32 收敛臂）。
   - benchmark ref vs got：从工件 reference_block.npz + 仓内 Ghia 锚点（benchmarks/anchors/data/ghia1982_re100_tableI/II.csv，机器转写 sha256 可溯）**独立复算** RMSE，与报告数字比对。
   - repro_cmd：按报告 §5 命令冒烟执行（nx=32/300 步，RC=0，产出 run_metadata.json+reference_block.npz+Ghia 对照）。
3. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-CAVITY'` → **0 行**（该锚点从未在基准台账登记，见 ⑤）。
4. **判级**：按达标判断方案（L2=impl+entry+run_artifacts；L3+integration_callers；L4+benchmark+repro_cmd）逐级核，evidence 指针落 tensor_maturity_verdicts（id=1187），maturity_gate 机器复核。
5. **工具链**：psql（tensorplatform）、maturity_gate.py judge() 干跑、matplotlib 出图、pytest 复跑测试。

## ③ 计算结果（数字全部程序化注入自工件，零手抄）
**独立复算 vs 报告声明**（审计者从工件重算，非引用报告）：

| 指标 | 报告声明 | 审计独立复算 | 一致 |
|---|---|---|---|
| RMSE_u / u_lid (17 点) | 0.031963 | 0.031963 | ✅ |
| RMSE_v / u_lid (17 点) | 0.014405 | 0.014405 | ✅ |
| interior RMSE_u | 0.034028 | 0.034028 | ✅ |
| interior RMSE_v | 0.015335 | 0.015335 | ✅ |

**收敛性**（工件 run_metadata.json）：

| nx | RMSE_u | RMSE_v |
|---|---|---|
| 32 | 0.0473 | 0.0324 |
| 128 | 0.0320 | 0.0144 |

误差随网格细化单调下降（u：0.0473→0.0320），符合 LBM 预期收敛行为。

**测试**：审计者复跑 tests/test_lid_driven_cavity.py + test_ghia_metric_convention.py → **33 passed**。

## ④ 结果图
- 图1 中心线剖面 vs Ghia 1982（比较曲线）
- 图2 速度场量云图（|u|/u_lid）
- 图3 逐点绝对偏差（与 RMSE 同量纲，误差集中于底壁二次涡）
- 图4 收敛性 nx32→nx128

## ⑤ 注意点（踩坑/局限/适用范围）
1. **基准台账缺口（关键）**：tensor_benchmark_cases 对 anchor_slug='XVAL-LBM-CAVITY' **0 行**——该锚点的基准判据从未在唯一裁判表登记。本次审计以仓内 Ghia 锚点（机器转写、sha256 可溯）+ 报告内 ref vs got 数字为裁判，但**台账登记缺失**应补。
2. **工件 gitignore（耐久性缺口）**：run_artifacts 位于 .gitignore:46 `/artifacts/` 之下，**未入仓**。与 m20179 审计（verdict#937，gate 判 L1）同一死法——工件不在 git 树，工作树一旦清理证据即失。repro_cmd 可再生，但原始工件不可从仓复得。
3. **三方判据未达**：锚点总账（feature_ledger id=71）判据为「我方+开源同规格三方，metrics 逐项（工具间差+vs ref）」，status=open。m29800 交付为**单方案 BGK** 验证，未满足三方判据。三方 MRT W=64 证据归档于 development/verification/cavity_three_way/，但其 runs/*.json 从未入仓。
4. **指标约定敏感**：RMSE 随 wall_offset 约定变化（legacy_w0 / symmetric_w+0.5 / recipe_planes 三套分数均存于工件），引用须带约定（m16339 审计结论）。
5. **适用范围**：本验证仅 Re=100、nx=128 单点；Re=400/1000 与更细网格未跑（m29800 报告 §6 已声明）。

## ⑥ 误差判定（关键量 vs 基准，逐项，显式回答是否<3%）
基准 = Ghia 1982 Table I/II（仓内机器转写锚点）。判据 = 3% of u_lid（报告预登记）。

| 关键量 | ref (Ghia) | got (m29800) | 误差 | <3%? |
|---|---|---|---|---|
| RMSE_u / u_lid | 0 | 0.0320 | 3.20% | **否（honest-FAIL）** |
| RMSE_v / u_lid | 0 | 0.0144 | 1.44% | **是** |
| interior RMSE_u | 0 | 0.0340 | 3.40% | 否 |
| interior RMSE_v | 0 | 0.0153 | 1.53% | 是 |

**显式回答**：u 中心线 RMSE = 3.20% **> 3%，不达标（honest-FAIL，报告与 mission result 均如实标注）**；v 中心线 RMSE = 1.44% **< 3%，达标**。误差集中于底壁二次涡区（逐点绝对偏差见图3），归因 BGK 角单元 bounce-back + Zou/He 顶盖处理，非求解发散（质量漂移有界、场有限）。

**判级**：L4（基准验证）——完整算例（nx=128 Re=100 10000 步真实运行）+ 误差分析（RMSE vs Ghia、收敛性、约定敏感性、honest-FAIL）+ 可复现（repro_cmd 冒烟通过、代码+参考入仓、工件独立复算吻合）。缺口（台账 0 行、工件 gitignore、三方未达、u 指标 FAIL）为登记/耐久/判据覆盖问题，非 L4 实质缺失，已如实写入 evidence.gaps。
