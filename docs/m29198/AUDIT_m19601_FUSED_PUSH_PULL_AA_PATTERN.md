# 交差审计 m19601 · XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN（TensorLBM）

**审计单**: m29198（board-audit）· **被审计单**: m19601（succeeded，auto-approve，server_quality_audit.gate_valid=false）
**判级**: **L2**（独立功能实现）· **verdict**: tensor_maturity_verdicts id=998（verdict_by=board-audit）

## ① 案例介绍（物理背景 / 几何 / 参数）

被审计锚点 = lbm-principles-practice/code（Krueger et al. 2016）ch.13 的 fused push-pull A-A 模式：
单场原地（A-A）融合 push-pull 核，与 AB（stream-then-collide 参考路径）做等价性 + 精度双裁判。
m19601 为两轮法第 2 轮，声称：(a) 发现并修复 m18115 重构（df50a1bce）删除 `step_stream_collide`/`STEP_KERNELS`
造成的真实回归；(b) 2-D 裁判 18 项全绿；(c) 新增 3-D D3Q19 扩展（核 + 基准 + 测试）；(d) 3-D verify 部分 FAIL（公式缺陷，honest）。

| 参数 | 2-D 基准（已注册 case id=80） | 3-D 扩展（m19601 新增，未注册） |
|---|---|---|
| 格子 | D2Q9 BGK | D3Q19 BGK |
| 参考解 | 闭式 Taylor-Green（cell-centred X=x+1/2, rho=rho0+3P） | 单模 TGV Stokes，衰减率 nu·6(1-cos k) |
| nu / tau | 1/6 / 1.0 | 0.05 / 0.65 |
| u_max / Ma | 0.02 / 0.0346 | 0.02 / 0.0346 |
| 边界 / dtype | periodic / float64 | periodic / float64 |
| 网格梯 | n=32/48/64，steps 120/270/480（∝n²） | n=16/24/32，steps 80/180/320 |
| 门限 | owner 15% gate / 3% self-target | 同左 |

## ② 怎么做的（审计方法 / 流程 / 工具链）

1. **DB 取证**：tensor_dev_missions(id=19601) goal/result；tensor_benchmark_cases(anchor_slug) case id=80
   （status=pending, passed_at=NULL）；tensor_reports(mission_id=19601) **count=0**；tensor_maturity_verdicts 无既有 verdict。
2. **git 取证**：origin/main `git ls-tree` 对 fused_push_pull3d 与 3-D 基准目录名计数 = **0**；
   `git log -S "def step_stream_collide"` 证实 df50a1bce 删除、6ffe3fd56（2026-12-02 治理合并 PR #3128）恢复——
   回归修复进入 main 的路径是治理合并，**不是 m19601 的提交**（m19601 head_commit=null, branch=null, git_status 全为未提交 M/??）。
3. **工件取证**：m19601 工作树已删；唯一幸存副本 = 集群作业 **cj2251**（n330, 2026-11-14 00:29, rc=0）
   的 stage 工件，fetch 至 /root/tp-agent/cluster/fetch/cj2251_n330.tar.gz（197840 KB），解包于 artifacts/cj2251/。
4. **独立复算**（本审计执行，非引用自述）：
   - origin/main 上 `verify.py`（2-D 裁判） → **exit 0，18/18 PASS**；
   - 工件检出上 `pytest test_fused_push_pull_integration.py test_fused_push_pull_xval.py` → **24 passed**；
   - 工件检出上 `pytest test_fused_push_pull3d.py` → **9 passed / 1 failed**（唯一红 = 已知红，见⑥）；
   - 工件检出上 3-D `verify.py`（工件内 3-D 基准目录）→ REFEREE FAIL（rate_excess/dispersion_c 两公式门），与 m19601 自述一致。

## ③ 计算结果（数字表，全部程序化注入自 result.json）

**2-D（origin/main result.json，与 m19601 集群复跑逐位一致）**：

| 量（n=64 最细） | ab | fused_push_pull | 门限 | 判定 |
|---|---|---|---|---|
| u_x/u_y rel.L2 | 1.121228e-03 | 1.121228e-03 | <3% / <15% | PASS |
| mass drift rel | 2.653e-14 | 2.653e-14 | <1e-12 | PASS |
| 等价态 max\|f_fused−collide(f_ab)\| | 3.331e-16 | — | <1e-12 | PASS |
| 跨臂速度 rel.L2 | 3.066e-14 | — | <1e-10 | PASS |
| 收敛阶（32→48→64） | 2.063 / 2.182 | 2.063 / 2.182 | ≥1.0 | PASS |
| 负控 nu+25% | 0.3239 | — | ≥15%（门要咬人） | PASS |
| 负控 mirror-IC | 1.9365 | — | ≥15% | PASS |

**3-D（工件 cj2251 result.json）**：

| 网格 n | ab u rel.L2 | fused u rel.L2 | 15% gate | 3% target | 等价 fused−pull_collide | mass drift |
|---|---|---|---|---|---|---|
| 16 | 0.12184 | 0.12184 | PASS | FAIL | 0.0 | 7.11e-15 |
| 24 | 0.05990 | 0.05990 | PASS | FAIL | 0.0 | 1.54e-14 |
| 32 | 0.04417 | 0.04417 | PASS | FAIL | 0.0 | 2.75e-14 |

3-D 负控（n=32）：tau+25% = 0.8700，mirror_x = 1.9649（均 >15% gate，门咬人）。
3-D 分辨率阶（fused）：1.751 / 1.059。

## ④ 结果图

- 图1：2-D 误差梯（main result.json）——两核重合至舍入，最细 0.112% 远低于 3% 目标线。
- 图2：3-D 误差梯（工件 cj2251）——最细 4.42%，过 15% gate、未达 3% self-target（honest）。
- 图3：审计复核 measured vs gate 汇总（对数轴；等价态/质量漂移以 ×1e-12 计）。

（本单为交差审计而非新算例：图=裁判输出对比曲线（误差梯/门限对照），无新场量云图——场量数据在 2-D 基准目录 figures/ 内，属 m17839/m17902 已验证工件，审计不重算场。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **持久化缺口（本审计核心发现）**：m19601 全部独有交付物（3-D 核 fused_push_pull3d.py、3-D 基准目录、test_fused_push_pull3d.py、报告脚本 m19601_report.py）**从未 commit/push/merge**，
   工作树已删，tensor_reports 无 m19601 报告行，R2 文档（XVAL_M19601_FUSED_PUSH_PULL_AA_PATTERN_R2.md）连集群工件里都没有。唯一幸存副本是集群工件 cj2251 的 tar 包——
   若该工件被清理，m19601 的 3-D 工作将彻底消失。mission 被 auto-approve 时 server_quality_audit 已标 gate_valid=false。
2. **回归修复归属**：`step_stream_collide`/`STEP_KERNELS` 在 main 中确实存在（solver.py:633 起），但恢复提交是治理合并 6ffe3fd56（PR #3128, 2026-12-02），
   不是 m19601 的提交；m19601 的"发现"属实（df50a1bce 删除动作经 git show 证实），"修复"进入 main 的路径与 m19601 无关。
3. **2-D 基准归属**：已注册 case id=80（2-D）及其通过证据源自 m17839/m17902（PR #2106/#2132 线，11-13 合并）；
   m19601 只是复跑（数字逐位一致）。2-D 的 L4 功劳不属于 m19601。
4. **3-D 公式缺陷**：rate_excess（最细 0.4556>0.03）与 dispersion_c（6.943/10.229/11.818 非常数）两门 FAIL，
   m19601 已如实自报；3-D case 未注册进 tensor_benchmark_cases，3-D 无注册基准裁判。
5. 测试计数差异：mission 自述 3-D "8 passed/2 failed" 为中间态（conservation 例其后修好），本审计复跑为 9 passed/1 failed，
   唯一红 = 已知红（见⑥），非虚报。

## ⑥ 误差判定（逐项 vs 基准，显式回答 <3%？）

| 关键量 | 基准 | got | 误差 | <3%？ |
|---|---|---|---|---|
| 2-D u_x/u_y rel.L2（n=64, ab & fused） | 闭式 TGV（Krueger 2016 ch.13） | 0.1121% | 同左 | **是**（0.112% < 3%） |
| 2-D 等价态 | 0 | 3.33e-16 | — | 是（<1e-12） |
| 2-D 质量漂移 | 0 | 2.65e-14 | — | 是（<1e-12） |
| 3-D u rel.L2（n=32 最细, ab & fused） | 单模 TGV Stokes 解析衰减 | 4.4174% | 同左 | **否**（4.42% > 3%，但 < 15% owner gate） |
| 3-D 等价 fused−pull_collide | 0 | 0.0 | — | 是（精确 0） |
| 3-D rate_excess（最细） | <0.03 | 0.4556 | 超 | **否**（公式缺陷，honest FAIL） |

**honest-FAIL 声明**：3-D 未达 3% self-target（最细 4.42%），且 rate_excess/dispersion_c 两门 FAIL——m19601 自述与复算一致，无粉饰。
**判级结论**：L2。3-D 核+基准+测试为真实功能实现（输入→计算→输出，独立复跑验证），但未接入主求解器（非 L3）、
3-D 基准无法从仓库复现（3-D 裁判脚本不在 origin/main，repro_cmd 不可执行，非 L4）；2-D 仓库内可复现基准属 m17839/m17902。
**处置建议**：m19601 的 3-D 工件应从 cj2251 tar 包恢复入库（fused_push_pull3d.py、3-D 基准目录 run.py/verify.py/result.json、test_fused_push_pull3d.py），
补发论文级报告，并注册 3-D 基准 case；在此之前锚点维持 open，2-D 部分维持已验证状态。


---

*报告已发布: tensor_reports id=26554 (mission_id=29198)；verdict: tensor_maturity_verdicts id=998 (board-audit, L2)。图: artifacts/audit_figs/fig1_2d_ladder.png, fig2_3d_ladder.png, fig3_gate_vs_measured.png（随报告 base64 内嵌发布）。3-D 工件源: 集群 cj2251 tar 包（/root/tp-agent/cluster/fetch/cj2251_n330.tar.gz），解包副本 artifacts/cj2251/。*
