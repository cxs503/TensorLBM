# X257 — X252 audit_note value-binding residual audit

**Disposition: REQUEST_CHANGES；待独立复核。**

## 1. 案例、契约与参考资格

审计对象为 X252 `strict_validate_coherent_schema`（commit `4ccc3796e24141c7776b4cc7174cce2856cb9724`）。其合同是 claimed merge 必须与 fresh safe merge 一致；本单检验该合同是否覆盖 `benchmark_meta.audit_note` 的值、类型、语义以及 previous/current/merged 分布。输入为 X252 归档的真实四样本同构续跑证据；不运行求解器，不声称复现物理 C_T，也不回答主锚偏差是否 <3%。涉及船舶安全的工程结论不替代专业审查与签审。

## 2. 方法与执行路径

1. 从 X252 归档输入独立重建 11 类合法控件。
2. 对 previous、current 或 merged 的 `audit_note` 施加预声明 8 类单概念变异；所有身份、配置、结果与序列字段保持 canonical。
3. 分别调用 X252 与 X257；X257 在 X252 之上要求 note 为已登记字符串，保留完整输出绑定，并显式检查有效 current 与 merged 的存在性和值一致。
4. 记录假接受、声明持久化、严格拒绝与合法误拒；一键 `--check` 从源码和输入重算并逐字段比较。

预注册：`docs/suboff_accuracy/X257_prereg.json`；机器证据：`docs/suboff_accuracy/X257_x252_audit_note_audit.json`。

## 3. 计算结果

- X252 假接受：**5/8**；正确拒绝：**3/8**。
- 声明持久化到 merged：**6/8**。
- X257 严格拒绝：**8/8**；相对 X252 新增拒绝：**5/8**。
- 预注册预测匹配：**false**（8/8 假接受预测被证伪）。
- 合法控件：X252 **11/11**，X257 **11/11**。
- 求解器步、远端作业、GPU、节点小时均为 **0**。

| 变异 | 受污染工件 | merged 持久化 | X252 | X257 |
|---|---|---:|---:|---:|
| `merged_only_engineering_claim` | merged | 是 | 拒绝 | 拒绝 |
| `current_benign_merged_stationarity_claim` | merged | 是 | 拒绝 | 拒绝 |
| `current_claim_merged_benign` | current | 否 | 拒绝 | 拒绝 |
| `coherent_accuracy_claim` | current, merged | 是 | 接受 | 拒绝 |
| `previous_only_claim` | previous | 否 | 接受 | 拒绝 |
| `audit_note_object_verdict` | current, merged | 是 | 接受 | 拒绝 |
| `audit_note_list_claims` | current, merged | 是 | 接受 | 拒绝 |
| `audit_note_unicode_claim` | current, merged | 是 | 接受 | 拒绝 |

| 合法控件 | 样本数 | X252 | X257 |
|---|---:|---:|---:|
| `canonical_safe_merge` | 4 | 接受 | 接受 |
| `json_roundtrip` | 4 | 接受 | 接受 |
| `reordered_keys` | 4 | 接受 | 接受 |
| `runner_carried_prefix` | 4 | 接受 | 接受 |
| `one_then_three_chunks` | 4 | 接受 | 接受 |
| `benign_audit_note` | 4 | 接受 | 接受 |
| `registered_extra_metadata_note` | 4 | 接受 | 接受 |
| `registered_non_physics_note` | 4 | 接受 | 接受 |
| `empty_audit_note` | 4 | 接受 | 接受 |
| `previous_benign_note_only` | 4 | 接受 | 接受 |
| `previous_current_same_benign_note` | 4 | 接受 | 接受 |

## 4. 严重度排序与证据

### F1 — HIGH：audit_note 语义白名单缺失

5/8 预声明变异被 X252 接受，6/8 声明持久化到 merged。假接受覆盖一致精度声明、对象、列表、多语言声明与 previous-only 工程验收声明；X257 全部拒绝。X235 的完整输出绑定正确拒绝了 3 类 current/merged 错位，因此不能把缺陷扩大为值绑定缺失。

### F2 — MEDIUM：仅检查 merged 会漏掉 lineage 声明

`previous_only_claim` 表明干净 merged 不能证明 previous 无声明。X257 对四个位置分别校验，避免只审 merged 造成漏检；`current_claim_merged_benign` 则已被 X235 正确拒绝。

## 5. 复现、测试与偏差

```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x257_x252_audit_note_audit.py --build docs/suboff_accuracy/X257_x252_audit_note_audit.json
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x257_x252_audit_note_audit.py --render docs/suboff_accuracy/X257_x252_audit_note_audit.md
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x257_x252_audit_note_audit.py --check
PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x257_test_x252_audit_note_audit.py
```

测试证据见 `docs/suboff_accuracy/X257_verification.json`。本单没有物理参考值，C_T 偏差是否 <3% 为 **not_applicable**；证据门指标为 X252 假接受 5/8（目标 0/8），X257 为 0/8 假接受、0/11 合法误拒。预注册 8/8 预测证伪，按原集合与阈值如实报告。

## 6. 注意点、未运行项与处置

- 未运行：生产 driver 集成、全仓测试、远端/GPU 求解、物理定常、网格收敛与主锚精度。
- 未测试：并发文件替换、权限与资源耗尽；本单聚焦 JSON 工件值合同。
- 独立性限制：实现与测试由同一执行者完成；未由异模型独立复核。
- X252 的 `audit_note` 语义合同存在 5/8 假接受，但 current/merged 完整输出绑定未被证伪；X257 只证明证据门缺陷与修复提案，不证明工程可用。

**处置：REQUEST_CHANGES_TO_X252_AUDIT_NOTE_CONTRACT。** 建议在生产入口调用 X257 累积门，或将 note 白名单与 previous/current/merged 语义检查移植进 X252；current/merged 完整输出绑定继续由 X235 承担。由独立验证单确认集成与回归。
