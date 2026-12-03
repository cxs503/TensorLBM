# 交差审计 m18945：XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE 判 L0（零交付 honest-FAIL 被自动批准为 succeeded）

审计单 m29396（board-audit，owner 2026-11-11 任务榜令：结榜要回来交差）。对象 m18945（TensorLBM，task_key=xval-lbm-anti-bounce-back-inamuro-wetnode-r2，第 2 轮·调研结合）。**结论：判级 L0（量表下限），验收三件套 0/3，基准裁判行 0 行，报告 0 篇；verdict id=1051 已落表（gate_state=pending 待 maturity_gate 裁定）。**

## ① 案例介绍（物理背景 / 对象 / 参数表）

锚点 XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE 对应 LBM 曲壁面 Inamuro 反弹回（anti-bounce-back）湿节点边界条件（feature_ledger #308，status=open）。该锚点 2026-11-13 一天内先后跑了 5 单：

| 单号 | 状态 | 创建(UTC) | 审计结果 |
|---|---|---|---|
| m17450 | succeeded | 2026-11-13 05:51:45.863312 | 审计 m17492 判 L1（交付核非 ABB、OSS 锚误引） |
| m17603 | succeeded | 2026-11-13 07:00:04.337006 | 审计 m17664 判 L2（12000 步 rel L2 ~3e-11 对重编 OSS 参考） |
| m17769 | succeeded | 2026-11-13 08:52:20.492221 | Inamuro ABB BC 实现+解析验证（report id=16785） |
| m18876 | failed | 2026-11-13 17:45:17.374273 | honest-FAIL（negative_knowledge_ledger #824） |
| **m18945** | **succeeded** | **2026-11-13 18:23:29.527538** | **本审计 → L0（verdict id=1051）** |

被审计单 m18945 参数：runner=native，model=Qwen3.8-27B，墙钟 2026-11-13 18:23:29.527538 → 2026-11-13 18:32:03.912039（约 9 分钟），tool_calls=31，status=succeeded，accepted=true（decision_note=[auto-approve] TP_AUTO_APPROVE_DEV_ACCEPTANCE）。

## ② 怎么做的（方法 / 流程 / 工具链）

纯取证审计，不重做任务。取证链（全部 DB 查询 + git 取证，零手抄）：
1. `tensor_dev_missions` id=18945：goal（验收三件套+报告六段+<15% 判据）与 result 原文；
2. `tensor_reports` mission_id=18945 → **0 行**（无报告）；
3. `tensor_benchmark_cases` anchor_slug=锚点 → **0 行**（无裁判行，无容差可核）；
4. `oss_solutions` feature_slug=锚点 → **0 行**（goal 第③项选型沉淀缺失）；
5. `feature_ledger` #308 status=open（锚点仍 open，与零交付一致）；
6. git 取证：本地 ref agent/m18945 = a9274fbdc（2026-11-14 02:17:35 +0800，早于建单 6 分钟，= 旧 main 顶 'Merge #2242 (m17994)'），分支相对基点 **0 个独有提交**；`git ls-remote origin` 无 refs/heads/agent/m18945（从未推送）；
7. 工作树 /root/tp-agent/work/m18945 已 prune（result.git_status 中 5 个 _scratch/*.py 均为 untracked，从未入库，不可恢复亦无需恢复）。

## ③ 计算结果（数字表，程序化注入）

| 验收项 | 期望 | 实测 | 判定 |
|---|---|---|---|
| run_artifacts 文件 | runs//artifacts/ 存在且入库 | 0 个（仅 5 个 untracked _scratch 脚本，已随 prune 消失） | ✗ |
| benchmark ref vs got | 裁判行存在且 got 在容差内 | 裁判行 0 行；未跑任何基准（result.checks 原文：未跑任何基准/测试） | ✗ |
| repro_cmd 可执行 | 存在且可复现 | result/报告/分支中均无 repro_cmd | ✗ |
| 报告六段 | 六段齐全 | 报告 0 篇（mission.report_owed=false 但无报告） | ✗ |
| 交付提交 | head_commit 非空 | head_commit=null，branch=null，分支 0 独有提交，远端无分支 | ✗ |
| 选型沉淀 oss_solutions | ≥1 行 | 0 行 | ✗ |

m18945 自述（result.headline 原文）：「honest-FAIL（fail_stage=调研·选型；failure_reason=预算/时间耗尽，仅完成开工调研的前半段，未进入实现与验收）」，fail_stage=no_progress+forced_finish。自述与全部外部证据一致——**自述诚实，但诚实不改变功能实质为零**。

## ④ 结果图

图 1：锚点单日 5 单时间线（数据全部取自 tensor_dev_missions/tensor_maturity_verdicts）。无场量云图：本单为纯审计/后端取证任务，未运行任何模拟，无场量可画（理由在此明示）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 工作树已 prune：5 个 untracked _scratch 脚本不可恢复；但它们从未 commit，对判级无影响。
- 本仓历史曾被重写（旧 main 线 a9274fbdc 不可达于新 main），git 取证依赖本地 ref + ls-remote 交叉验证，结论不受影响。
- **流程缺口（上报）**：honest-FAIL 且零交付的单被 TP_AUTO_APPROVE_DEV_ACCEPTANCE 自动批准为 status=succeeded/accepted=true；且 report_owed=false 但实际无报告。建议 gate 对 honest-FAIL 结果不自动放行。
- 该锚点裁判行缺失（0 行）与 m17888 审计发现的同形问题一致（交付时缺行，审计补登）；本审计只判 m18945，不代补裁判行（补行需真实 got 数值，本单不存在）。
- 同锚点 m17769 已有真实实现（report id=16785），锚点后续推进应接 m17769 线，而非 m18945。

## ⑥ 误差判定

- 模拟误差：N/A——m18945 未运行任何计算，不存在 ref vs got 数值，无误差可评（非「<3%」亦非「>15%」，是零数值）。
- 验收三件套齐备率：0/3 = 0%（显式回答「是否<3%」：不适用，三件套全部缺失）。
- 基准裁判：tensor_benchmark_cases 该锚点 0 行，无容差可核。
- 本审计自身数字：全部 SQL 溯源（零手抄），verdict evidence JSON 见 docs/m29396/verdict_m18945.json。
