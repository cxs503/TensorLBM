# X346 任务登记

## 具体任务
X346 独立审计 X52 基准工件 AFF-8 参考值污染：零共享独立核查 4 个 solver_runs JSON 的 ct_reference 值与 solver_run.py 代码路径，确认缺陷状态与修复进度。

## 为什么值得做
X52 (2026-12-29) 发现 4/4 当前 LBM-SUBOFF-BENCH bare-hull 原始工件的 `result.ct_reference=0.003667`（AFF-8 附体构型值），而 case 选择的是 `BARE_HULL`（AFF-1 裸艇）。这是一个阻塞性缺陷（X52-F1），因为 ct_reference 用于误差计算，错误参考值会导致所有误差指标系统性偏移。X52 标记为"independent review pending"，需要独立复核。

## 去重检查
- CLAIMS.jsonl 最近 80 条：无 X346 登记
- HYPOTHESES.jsonl：无 X346 预注册
- 仓内近 30 条提交：无 X346 相关
- 未合并 PR：无 X346 相关
- X52 已有 findings 但无审计车道

## 验收
- 零共享独立复算 4 个 solver_runs JSON 的 ct_reference 值
- 与 solver_run.py 代码路径交叉验证
- 确认 X52-F1 缺陷是否仍存在或已修复
- site_gate 全 []
- 0 求解步、0 远端作业

## 预算
容器内静态审计，0 求解步，0 远端作业，≤30 min 墙钟。

## scenario / serves
- scenario: suboff
- serves: pending-card — SUBOFF 主锚 C_T 相对实验偏差：消除 X52 基准工件 ct_reference 口径污染（AFF-8 默认值 0.003667 混入 BARE_HULL 工件），使基准工件具备参考资格
