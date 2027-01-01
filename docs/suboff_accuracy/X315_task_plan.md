# X315 — 执行 X297 边界条件变体敏感度审计

## 任务登记行
```json
{"task_key": "theme-suboff-1231-1827-75", "theme": "SUBOFF", "topic": "X315 (execute unexecuted X297 BC sensitivity audit)", "title": "X315 执行 X297 边界条件变体敏感度审计：4 臂单变体对照（equilibrium inlet / convective outlet / free-slip walls vs zouhe baseline），L=40, Re=1000, D3Q19 BGK，容器微算例，尾窗时均 fx 相对差", "accept": "4 臂尾窗时均 fx 相对差全部算出并逐条对照 X297 证伪条件；基线臂 fx 史与生产 CLI 逐点最大相对差 ≤1e-6；结果落 docs/suboff_accuracy/X315_bc_variant_sensitivity.md|json", "repo": "TensorLBM", "mission": "m37585", "scenario": "suboff", "serves": "pending-card — SUBOFF 主锚 C_T 相对实验偏差：H4 边界条件分量是 SP1 误差预算的阻塞项，X297 裁决决定边界条件变体是否需计入误差预算", "ts": "2026-12-31T21:30:00Z"}
```

## 为什么值得做
X297 是 SUBOFF 专项中 H4（计域/边界条件）车道的预注册审计，已登记但从未执行。边界条件变体对 C_T 的影响是 SP1 误差预算的关键分量——如果边界条件敏感，则当前 zouhe inlet + zouhe outlet + bounce-back walls 的配置可能引入不可忽略的系统误差。

## 去重检查
- 查了 `/root/tp-agent/themes/CLAIMS.jsonl` 最近 60 条：无 X315 或 X297 执行记录
- 查了 `/root/tp-agent/blackboard/suboff_acc/HYPOTHESES.jsonl`：X297 已预注册（2026-12-31T13:43:00Z），X315 审计已登记（2026-12-31T20:41:00Z + 21:10:09Z）
- 查了仓内近 30 条提交：无 X315 相关文件
- 查了未合并 PR：无 X315 相关 PR

## 验收
- 4 臂尾窗时均 fx 相对差全部算出
- 逐条对照 X297 证伪条件（|dA|≥5% 或后半窗斜率×窗长>1%）
- 基线臂 fx 史与生产 CLI 逐点最大相对差 ≤1e-6
- 结果落 `docs/suboff_accuracy/X315_bc_variant_sensitivity.md|json`

## 预算
- 容器内运行，4 臂 × L=40 × 200 步 ≈ 4 × 200 × 6×40×2.1×40 ≈ 4 × 200 × 127680 ≈ 1e8 次浮点运算
- 预计墙钟 < 60 秒
- 0 远端作业
