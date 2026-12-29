# Board Audit m23120: XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE (R2) 交差核验

审计单: m29206 (board-audit) · 被审计: m23120 (succeeded, PR #2611/#2733 merged)
锚点: `XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE` (feature_ledger status=open, acceptance `<15%`)
基准裁判: `tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE'` → **0 行**

## ① 案例介绍

m23120 是该锚点的 Round 2：把 m18190（R1，board audit m18308 判 L4）的
Swift–Osborn–Yeomans 自由能两相 D2Q9 内核从 `xval/` 散件升级为库内可复用模块
`src/tensorlbm/phasefield/soy_two_phase.py`，并声称：R1 的 5.46% 误差被证伪为
壁面格式缺陷（in-place 反射别名），改正后相场通道解 0.04%（黏度对比 3:1 臂 1.52%），
新增 13 条 pytest 全绿。物理背景：两相分层 Poiseuille 流，均匀体力 G_x 驱动，
解析解=界面处速度与剪切应力连续的分段抛物线。

## ② 审计方法（独立复现，不采信自述）

1. 取证：mission result / PR gate / git 历史（ca811ed27, PR #2611 2026-11-16, #2733 2026-11-17）
2. 基准裁判：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug=...` → 0 行
3. 独立跑测试：`pytest tests/test_soy_two_phase_poiseuille.py -q`（本机短测试道，60.44s）
4. 独立复跑 R2 脚本 arm D（round-1 binding，集群 cj6942，8 核，n330）
5. 壁面臂收敛轨迹探针（集群 cj6944，steps 1k–16k 阶梯）
6. 黏度对比臂探针（集群 cj6948，ny=34/4000 与 ny=66/6000）
7. 三件套逐项核 + 报告六段核（`tensor_reports WHERE mission_id=23120` → 0 行，report_owed=t）

## ③ 三件套核验结果

| 检查项 | 状态 | 证据 |
|---|---|---|
| 真代码（输入→计算→输出） | ✅ | `src/tensorlbm/phasefield/soy_two_phase.py` 486 行，已并入 main（PR #2611/#2733） |
| 测试（不变式级） | ✅ | `tests/test_soy_two_phase_poiseuille.py`；审计独立跑 **14 passed in 60.44s**（交付时 13 条，第 14 条为 2026-11-27 cf231aa4f 后补） |
| repro_cmd 可执行 | ✅ | `PYTHONPATH=src python3 scripts/xval_phasefield_mcmp_poiseuille_r2.py [arm]`；arm D 集群复跑 cj6942 rc=0 |
| run_artifacts 持久化 | ❌ | `runs/phasefield_mcmp_poiseuille_r2/` 交付时在盘但未入 git；m23120 工作树已回收，**R2 results.json 全仓不存在**；mission result 自认「H=46/64 三臂阶梯与 1:3 臂（作业 cj4629 排队未取回）」 |
| benchmark 台账 | ❌ | `tensor_benchmark_cases` 该锚点 0 行——基准裁判无 ref/tolerance 可裁 |
| 平台报告 | ❌ | `tensor_reports WHERE mission_id=23120` 0 行；`report_owed=t`；R2 文档从未渲染/提交（fail_stage=budget_exhausted+forced_finish） |

## ④ 数值核验（claimed vs 审计独立复现，H=46/ny=48）

| 量 | mission result 声称 | 审计独立复现 | 判定 |
|---|---|---|---|
| R1 内核 as-shipped L2 | 5.46%, u_max=1.6176e-2 | **5.4612%**, u_max=1.6176e-2（cj6942） | ✅ 精确复现 |
| R2 内核 + 改正壁面 L2 | 0.04% | 4.44%@4000 → 0.18%@8000 → **0.021%@16000**（cj6944 轨迹） | ✅ 量级复现（收敛中，0.04% 对应 ~1e4 步） |
| R2 内核 + R1 壁面 L2 | 9.14% | 2.61%@4000 → 5.99%@8000 → **6.23%@16000**（非单调，cj6944） | ⚠️ 9.14% 未精确复现；定性结论（legacy ≫ corrected，16k 步 6.23% vs 0.021%）成立 |
| 黏度对比 3:1 L2 | 1.52% | **1.5328%** (ny=34/4000)；7.43% (ny=66/6000，未收敛)（cj6948） | ✅ 测试网格精确复现 |
| Laplace 曲界面臂 | honest FAIL/WITHHELD（0.08/−0.63） | 未复跑（arm E 未递交） | 如实声明，不采信也不推翻 |

## ⑤ 判级（L0–L5）

**判定: L2（独立功能实现）**

| 级别 | 标准 | 是否满足 |
|---|---|---|
| L0 文档 | — | ✅（但无报告可引） |
| L1 数学/单元验证 | 不变式测试 | ✅ 14/14 绿（审计独立跑） |
| L2 独立功能实现 | 真代码 输入→计算→输出 | ✅ 486 行 SOY 内核 + 386 行 campaign 脚本，已并入 main |
| L3 系统集成 | 接入主求解器/平台 | ❌ 全仓 grep：src/app/examples 无任何 integration_callers 导入 soy_two_phase |
| L4 基准验证 | 完整算例+误差分析+可复现 | ❌ 三件套缺二：run_artifacts 未持久化（已丢失）、benchmark 台账 0 行、报告未发 |
| L5 科研工程 | — | ❌ |

级别=功能实质：内核真实且测试绿（L2 成立）；核心科学主张（壁面缺陷证伪 +
改正后 ~0.04%）经审计独立复现成立；但「基准验证」的证据链断裂——数字只存在于
mission result 文本，无在盘工件、无台账行、无报告可裁。
虚标差异：mission headline 以 0.04% 收尾暗示 L4 交付，实际交付态为
budget_exhausted+forced_finish，report_owed=t。

## ⑥ 误差判定与返修要求

- owner 精度标准 <15%：测试级证据（uniform 臂断言 <1%、对比臂断言 <15%）全绿，
  审计复现方向一致；但**基准裁判（tensor_benchmark_cases）无行可裁**，不能记 passed。
- 是否 <3%：uniform 臂测试断言 <1%（观察 ≈4e-4）→ 是；改正壁面 H=46 收敛值 0.021%@16k → 是；
  对比臂 1.52% 声称值复现为 1.5328%（ny=34/4000，cj6948）→ 是。
- 返修（reopened 条件）：
  1. 重跑 R2 全臂并把 `runs/phasefield_mcmp_poiseuille_r2/results.json` + 图归档入仓（benchmarks/ 证据目录）；
  2. 向 `tensor_benchmark_cases` 注册该锚点行（case_name/metric/tolerance/ref_source）；
  3. 发布平台报告（六要素）并销 report_owed；
  4. 补 arm E（Laplace）honest-FAIL 的在盘证据；
  5. 澄清 9.14%（legacy 壁面）的测量步数/口径——审计轨迹 2.61%@4k→6.23%@16k 非单调，9.14% 未在任何阶梯点复现。


## Audit probe entry points

Run the audit probes from the repository root with the solver dependencies installed.

- [audit_m29206_contrast_probe.py](../../development/audit/m29206/audit_m29206_contrast_probe.py)
- [audit_m29206_r2wall_probe.py](../../development/audit/m29206/audit_m29206_r2wall_probe.py)

```bash
PYTHONPATH=src python development/audit/m29206/audit_m29206_contrast_probe.py
PYTHONPATH=src python development/audit/m29206/audit_m29206_r2wall_probe.py
```

New output goes to the ignored `runs/audit_m29206_*/` directories. The three tracked cluster receipts are the independent m29206 audit results. The original m23120 full payload is unavailable.

See the [Round 1 case](../../benchmarks/phasefield_mcmp_poiseuille/README.md) for the original comparison.

Use the [current Round 2 Benchmark commands](../../benchmarks/cross_validation/phasefield_mcmp_poiseuille_round2_audit/README.md) to launch the campaign or render its report. The command in the audit table records the historical invocation.
