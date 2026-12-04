# 交差审计 m15399 · GAP-PP-4-opt-loop（可微 LBM τ/Re 反演，TensorLBM）

审计单：m30016（board-audit，2026-12-04）· 对象：m15399（task_key=gap-pp-4-opt-loop-r2，succeeded，PR #1957 merged）
裁定：**L4（基准验证）** · verdict 落表 tensor_maturity_verdicts（verdict_by=board-audit）

## ① 案例介绍（物理背景/几何/参数）

Taylor–Green 衰减（周期方盒，一个波长横跨 n 格距，k=2π/n）是 Navier–Stokes 的精确解
（Taylor & Green 1937, Proc. R. Soc. A 158:499；衰减率 2νk² 推导见 Pope, Turbulent Flows §9）。
反问题：已知几何 (n,k)、u0、观测时刻，从（含噪）速度场观测恢复 τ（→ν、Re），初始幅值 A 为 nuisance。
参数（格距单位）：u0=0.05，τ_true=0.55，ν_true=1/60，n∈{16,32}，Re_true∈{48,96}，
观测时刻 [21,78,137,195]/[79,311,545,778]（跨 1 个 e-folding，跳前 10% 启动瞬态），
噪声档 0 / 0.2%·u0 / 1.0%·u0，3 种子。验收判据（任务书，先于动手）：
(a) 端到端跑通+机读收敛 JSON；(b) TG 衰减 Re 恢复 <3%；(c) 3 种子可复现。

## ② 怎么做的（审计方法/流程/工具链）

审计=独立复算，不采信自述：
1. **取证**：tensor_dev_missions.result（PR #1957 merged、on_disk_changes 19 项）、tensor_reports #14481（published，六段齐全）、
   当前 main（769549068）文件存在性逐项核对。
2. **测试独立复跑**：`python -m pytest tests/test_opt_loop_tau_recovery.py -q` → **10 passed（34.98 s）**。
3. **repro_cmd 独立复跑（缩减臂）**：`PYTHONPATH=$PWD/src python -m tensorlbm.opt_loop_tau_recovery --out ... --tracks twin16 --seeds 0`
   （30.0 s）→ 机读 JSON（schema tensorlbm/opt-loop-tau-recovery/v1，逐迭代 12 条收敛记录）。
4. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='GAP-PP-4-opt-loop'`
   → **0 行**（该锚点无 DB 基准案）；ref 取解析解（Taylor & Green 1937），逐项核 got vs ref。
5. **判级**：按 L0–L5 功能实质（级别=功能实质，附百页报告不改变级别）。

## ③ 计算结果（数字表，全部程序化注入自复跑 JSON，零手抄）

| 量 | 报告 #14481 声称 | 审计复跑（twin16 seed0） | 判定 |
|---|---|---|---|
| τ_hat | 0.550000 | 0.5499999999872159 | 一致 |
| Re_hat | 48.000 | 48.000000012272714 | 一致 |
| 相对误差 | −0.0000% | −2.5568e-08% | 一致（<3% PASS） |
| converged / passed_under_3pct | — | True / True | PASS |
| 测试 | 9 passed | 10 passed（34.98 s） | 全绿（+1 为后续提交新增） |

报告受门各臂（18 次反演，6 轨×3 种子）：analytic16 +0.1796%、analytic32 −0.0999%、twin16 0.0000%、
twin16_noise0.2 最差 0.1001%、twin16_noise1.0 最差 0.4988%——全部 <3%；
控制臂（幅值钉死）−3.4163% 超门，为**故意保留的方法选型反证**（非回归）。

## ④ 结果图

`audit_repro_convergence.png`：审计复跑 twin16 seed0 的逐迭代 |误差|（log 纵轴+3% 门线）与 τ 恢复轨迹
（0.5629→0.550000）。原图 figures/opt_loop_tau_recovery.png 未入库（artifacts/figures 按规则不上 GitHub），
本图为审计独立复跑产物，非原图。

## ⑤ 注意点（坑/局限/适用范围）

1. **run_artifacts 不在仓**：artifacts/opt_loop_tau_recovery.json（18 次反演原件）未入 GitHub（artifacts 排除规则），
   m15399 工作树已回收，maturity_gate 第 1 轮据此判 L1 并派返修 m15479——**m15479 failed**，原件不可再取回。
   但 repro_cmd 可完整再生（审计已验证缩减臂；整跑 ≈20 min/核），且 main 已有 scripts/produce_opt_loop_artifact.py。
   此为**留痕缺口，非功能缺口**——L4 的「可复现」判据由审计独立复跑满足。
2. **tensor_benchmark_cases 无该锚点行**：基准裁判退化为解析解对照（已在 evidence 如实记录）；
   建议后续把 6 轨 ref/got/tolerance 补录 tensor_benchmark_cases 以恢复 DB 侧机器裁判。
3. 前轮 m15358 honest-FAIL（fail_stage 未留）；m15399 任务书 ①（oss-cache 横向）与 ③（oss_solutions 写入）
   因 DB 权限 denied 未完成（报告 ⑥ 已如实声明），仅 ②+④ 完成。
4. 已有旧 verdict id=316（level 2，mission_id 15449，2026-11-12）：本审计以独立复跑证据更新为 L4。
5. 适用范围：低 Ma（≈0.087）不可压 TG 衰减、单模态、周期盒；多模态/非周期域外推未验证。

## ⑥ 误差判定（显式回答是否 <3%）

**是。** 审计独立复跑 twin16 seed0：Re_hat 48.000000012272714 vs ref 48.0 → 误差 2.6e-08%，<3%（PASS）。
报告受门 5 臂最差 0.4988%（1% 观测噪声臂），距 3% 门 6× 余量；唯一超门者为故意保留的控制臂 +3.4163%（选型反证）。
基准出处：Taylor & Green 1937 解析解（非 DB 基准案，原因见 ⑤.2）。

## 验收三件套核对

| 项 | 状态 | 指针 |
|---|---|---|
| impl_files | ✅ 在 main | src/tensorlbm/opt_loop_tau_recovery.py（877 行）；src/tensorlbm/inverse/{optimizer,losses,convergence,seed}.py |
| entry | ✅ 可执行 | opt_loop_tau_recovery.py:792 main()；`python -m tensorlbm.opt_loop_tau_recovery`（审计实跑 30.0 s） |
| run_artifacts | ⚠️ 原件不在仓 | 审计复跑件 docs/m30016/audit_repro_twin16_seed0.json（schema v1，12 条逐迭代记录） |
| tests | ✅ 独立复跑 | tests/test_opt_loop_tau_recovery.py → 10 passed（34.98 s，2026-12-04） |
| integration_callers | ✅ | src/tensorlbm/inverse/__init__.py:11；src/tensorlbm/diff3d.py:5；scripts/produce_opt_loop_artifact.py |
| benchmark | ⚠️ DB 0 行 | ref=解析 TG 衰减（Taylor & Green 1937）；got 复跑一致（见 ③） |
| repro_cmd | ✅ 已验证 | 见 ②.3（缩减臂实跑，数字与报告逐项一致） |
| external_anchor | ✅ | JOUR-DIFFLBM §4 反演实验；Taylor & Green 1937, Proc. R. Soc. A 158:499 |

## 判级论证（L4）

- L2（独立功能：输入→计算→输出）：✅ 877 行真代码+CLI，审计实跑产出机读 JSON。
- L3（系统集成）：✅ 消费主求解器可微路径 tensorlbm.autograd_path.rollout；tensorlbm.inverse 包
  （optimizer/losses/convergence/seed）已入 main 且以本 demo 为参考消费者（后续 m18039/m23029 沉淀）。
- L4（基准验证：完整算例+误差分析+可复现）：✅ 完整算例（6 轨×3 种子=18 次反演）；误差分析
  （网格收敛 n=16→32 偏差 +0.1796%→−0.0999%、噪声两档近似线性、优化器对照 L-BFGS 抛光、梯度校验 2.06e-06/8.86e-06）；
  可复现（审计独立复跑 twin16 seed0 与报告逐项一致，3 种子由测试固化）。
- L5（科研工程成果）：未达——论文 JOUR-DIFFLBM §4 尚未成稿引用本 demo 作为正式实验，
  且 run_artifacts 原件留痕缺口未补（返修 m15479 failed）。
**裁定 L4。** 与 gate 第 1 轮 L1 的差异：gate 机器复核以仓内工件指针存在性为准（artifacts 按规则不上 GitHub，
指针必断）；本审计以独立复跑数字为准（级别=功能实质），差异已如实写入 evidence。
