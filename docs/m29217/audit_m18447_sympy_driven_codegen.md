# 交差审计 m18447：XVAL-LBM-SYMPY-DRIVEN-CODEGEN（pylbm sympy-driven-codegen 对标）

- 审计单：m29217（board-audit，verdict_by=board-audit）
- 被审计单：m18447（TensorLBM，task_key=anchor-xval-lbm-sympy-driven-codegen，status=succeeded，finished 2026-11-13 14:30 UTC）
- 锚点：XVAL-LBM-SYMPY-DRIVEN-CODEGEN（feature_ledger id=463，status=open，mission_id=NULL，done_at=NULL）
- 裁定：**L0**（tensor_maturity_verdicts id=1001，gate_state=pending 待 maturity_gate 自动裁定）

## ① 案例介绍（物理背景/对象/参数）

m18447 是 owner 2026-11-12 主线锚长设供给令（FEAT-ANCHOR-FEEDER）派发的开源对标（XVAL）单：
对标对象为 pylbm/pylbm 的 sympy-driven-codegen 做法（OSS 已 inventoried），要求在本仓
（TensorLBM 的模板驱动 D2Q9 内核生成面 src/tensorlbm/codegen/）与 OSS 实现之间做交叉对标，
判据 <15%（owner 精度标准），交付物须含报告六段（问题+ref 出处 / 方法与实现 / 参数表 /
对照表 ref vs got / 收敛性 / 失败模式与工件）与本仓 vs OSS 差异清单。

本单（m29217）是任务榜结榜交差核验单——非重做：只核验验收三件套（run_artifacts 文件、
benchmark ref vs got 数值、repro_cmd 可执行性）是否真实存在，以 tensor_benchmark_cases
为唯一裁判，判级 L0-L5 并落 tensor_maturity_verdicts。

## ② 怎么做的（方法/流程/工具链）

取证路径（全部机器可复核，零手抄）：

1. `tensor_dev_missions` id=18447：读 status/result jsonb（headline、checks、fail_stage、
   pr_gate、server_quality_audit、decision_note）。
2. `tensor_reports` WHERE mission_id=18447：0 行（report_id=NULL，report_owed=false）。
3. `tensor_benchmark_cases` WHERE anchor_slug='XVAL-LBM-SYMPY-DRIVEN-CODEGEN'：0 行
   （该锚点从未登记任何基准算例）。
4. `feature_ledger` slug='XVAL-LBM-SYMPY-DRIVEN-CODEGEN'：id=463，status=open，
   mission_id=NULL，done_at=NULL（锚点从未消账）。
5. git 取证（TensorLBM 仓）：PR#2313 合并提交 e56f75878 的 diffstat = 仅
   `.m18447/probe.py`（37 行新增）；该文件在后续合并 #2759（820128f5b）中从 main 删除；
   全仓 `find -iname '*sympy*'` 为空，无 xval/XVAL-LBM-SYMPY-DRIVEN-CODEGEN 目录，
   无 docs/m18447。
6. 工作树 /root/tp-agent/work/m18447：已回收（不存在），无法补取工件。
7. 前次审计 m18559（audit2）：failed，worker 崩溃（磁盘满，No space left on device），
   未落任何 verdict——本单为该锚点第三次审计尝试。

## ③ 计算结果（数字表）

验收三件套逐项核验：

| 核验项 | 判据 | 实测 | 结论 |
|---|---|---|---|
| run_artifacts 文件 | 存在仿真/计算工件 | 无（mission result checks 自述「未跑任何仿真，无数字产出」） | 缺失 |
| benchmark ref vs got | tensor_benchmark_cases 有登记且 got 在容差内 | 0 行（锚点从未登记） | 缺失 |
| repro_cmd 可执行 | 有可复现命令 | 无（从未执行任何计算） | 缺失 |
| 报告六段 | tensor_reports 有报告且六段齐全 | 0 行（mission_id=18447） | 缺失 |
| 合并产物 | PR 含对标实现 | PR#2313 仅 .m18447/probe.py（37 行 API 侦察探针：登录+7 条知识库查询），后已从 main 删除 | 非对标实现 |
| 锚点状态 | feature_ledger 消账 | status=open，mission_id=NULL | 未消账 |

mission 自身 result 关键字段：

| 字段 | 值 |
|---|---|
| headline | honest-FAIL（fail_stage=xval_run，failure_reason=预算/时间耗尽于侦察阶段，计算未执行） |
| fail_stage | no_progress+forced_finish |
| checks | git status clean（除 .m18447/probe.py 探针脚本）；pylbm 0.12.0 已确认在 /root/oss-cache/pylbm；未跑任何仿真，无数字产出 |
| pr_gate | PR#2313 state=merged（sha=null） |
| decision_note | [auto-approve] TP_AUTO_APPROVE_DEV_ACCEPTANCE（decided_by=eco_admin） |
| server_quality_audit | gate_valid=false，key_present=false，gate_missing_warning=true |
| tool_calls | 18（全部耗于侦察） |

## ④ 结果图

无图。理由：本单为纯审计/数据库取证任务，未执行任何仿真，无场量、无曲线可绘；
全部结论由 SQL 查询与 git diffstat 直接支撑（见 ③ 表），图不增加信息量。

## ⑤ 注意点（坑/局限/适用范围）

1. **auto-approve 与 honest-FAIL 并存**：m18447 在 result.headline 明确 honest-FAIL 的
   情况下被 TP_AUTO_APPROVE_DEV_ACCEPTANCE 自动批准为 succeeded，且 server_quality_audit
   标记 gate_valid=false。这是流程缺陷（自动验收门未拦截 honest-FAIL），建议平台侧复核
   auto-approve 策略对 fail_stage 的处置。
2. **工作树已回收**：/root/tp-agent/work/m18447 不存在，工件层面无法二次取证；本审计
   完全依赖 DB 记录与 git 历史（两者均为一手证据，交叉一致）。
3. **前次审计失败**：m18559 因磁盘满崩溃，未落 verdict；本单结论不受其影响。
4. **探针脚本已删除**：.m18447/probe.py 在合并 #2759 后不在 main，evidence 指针指向
   合并提交 e56f75878 中的版本（git 历史可查）。
5. 判级仅针对 m18447 的交付实质；锚点本身（XVAL 对标 pylbm sympy codegen）仍 open，
   需后续单重做（本单非重做，不越界）。

## ⑥ 误差判定

本单无「got 数值」可对标——m18447 未产生任何计算数字，tensor_benchmark_cases 对该锚点
0 行，故不存在「误差是否 <3%」的逐项判定对象；唯一可判的「声明 vs 事实」矛盾是：
mission status=succeeded（auto-approve）vs result.headline=honest-FAIL（计算未执行）。
按「基准判据是唯一裁判，报告好看不算数」原则，验收三件套全缺 → 判 **L0**（文档/侦察
记录级：37 行探针脚本 + result jsonb 中的侦察结论），与 mission 自述 honest-FAIL 一致，
无虚标。verdict 已落 tensor_maturity_verdicts id=1001（level=0，verdict_by=board-audit），
待 maturity_gate 自动裁定（confirmed=消账 / reopened=返修）。
