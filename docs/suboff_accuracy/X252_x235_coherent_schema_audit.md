# X252 — X235 coherent current/merged schema-injection audit

**Disposition: REQUEST_CHANGES；待独立复核。**

## 1. 案例、契约与参考资格

审计对象为 X235 `strict_validate_merged_artifact`。其合同是 claimed merge 必须与 fresh safe merge 一致；X252 检验该精确绑定在 current 与 merged 被协同修改时是否仍能执行 canonical schema。输入为 X235 归档的真实 4 样本同构续跑证据；本单不运行求解器，不声称复现物理 C_T，也不回答主锚偏差是否 <3%。涉及船舶安全的工程结论不替代专业审查与签审。

## 2. 方法与执行路径

1. 从 X235 归档输入独立重建 6 类合法控件。
2. 对 current 施加预声明 8 类单概念 schema 注入，并由真实 X231 merge 生成协同 merged。
3. 分别调用 X235 与 X252；X252 在 X235 之上强制 previous/current/merged 的顶层、result、configuration 与 chunk canonical 键集。
4. 记录假接受、拒绝与持久化；一键 `--check` 从源码和输入重算并逐字段比较。

预注册：`docs/suboff_accuracy/X252_prereg.json`；机器证据：`docs/suboff_accuracy/X252_x235_coherent_schema_audit.json`。

## 3. 计算结果

- X235 协同变异假接受：**8/8**。
- X235 持久化变异：**8/8**。
- X252 拒绝：**8/8**。
- 合法控件：X235 **6/6**，X252 **6/6**。
- 求解器步、远端作业、GPU、节点小时均为 **0**。

| 协同变异 | 注入路径 | X235 | X252 | 持久化 |
|---|---|---:|---:|---:|
| `coherent_top_level_approval` | `engineering_acceptance` | 接受 | 拒绝 | 是 |
| `coherent_top_level_verdict` | `independent_verdict` | 接受 | 拒绝 | 是 |
| `coherent_result_approval` | `result.engineering_approved` | 接受 | 拒绝 | 是 |
| `coherent_result_stationarity_claim` | `result.stationarity_status` | 接受 | 拒绝 | 是 |
| `coherent_result_reference_qualification` | `result.reference_qualification` | 接受 | 拒绝 | 是 |
| `coherent_config_verification` | `configuration.wall_model_verified` | 接受 | 拒绝 | 是 |
| `coherent_chunk_approval` | `benchmark_meta.chunks.0.engineering_acceptance` | 接受 | 拒绝 | 是 |
| `coherent_chunk_verdict` | `benchmark_meta.chunks.0.independent_verdict` | 接受 | 拒绝 | 是 |

| 合法控件 | 样本数 | X235 | X252 |
|---|---:|---:|---:|
| `canonical_safe_merge` | 4 | 接受 | 接受 |
| `json_roundtrip` | 4 | 接受 | 接受 |
| `reordered_keys` | 4 | 接受 | 接受 |
| `runner_carried_prefix` | 4 | 接受 | 接受 |
| `one_then_three_chunks` | 4 | 接受 | 接受 |
| `benign_audit_note` | 4 | 接受 | 接受 |

## 4. 严重度排序与证据

### F1 — HIGH：current 与 merged 协同注入可绕过完整输出绑定

X235 的 expected 值由同一 current 生成，因此 current 中的额外键会进入 expected 与 merged；精确比较不能替代 canonical schema。8/8 预声明协同变异被 X235 接受并持久化，覆盖顶层审批、独立裁决、result 定常/参考资格、configuration 验证与 chunk 审批/裁决。

### F2 — HIGH：未绑定声明可污染 SUBOFF 证据链

这些字段不在求解器事实合同中，却可随续跑工件进入归档。若下游仅检查 X235 返回空错误，`PASS`、`stationary` 或 `engineering-grade` 会被误读为独立验证或参考资格。X252 以固定键集拒绝 8/8，同时保留 X235 的 benign `audit_note` 合法控件。

## 5. 复现、测试与偏差

```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x252_x235_coherent_schema_audit.py --build docs/suboff_accuracy/X252_x235_coherent_schema_audit.json
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x252_x235_coherent_schema_audit.py --check
PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x252_test_x235_coherent_schema_audit.py
```

测试证据见 `docs/suboff_accuracy/X252_verification.json`。本单没有物理参考值，C_T 偏差是否 <3% 为 **not_applicable**；证据门指标为 X235 假接受 8/8（目标 0/8），X252 为 0/8 假接受、0/6 合法误拒。

## 6. 注意点、未运行项与处置

- 未运行：生产 driver 集成、全仓测试、远端/GPU 求解、物理定常、网格收敛与主锚精度。
- 未测试：并发文件替换、权限与资源耗尽；本单聚焦 JSON 工件 schema。
- 独立性限制：实现与测试由同一执行者完成；未由异模型独立复核。
- X235 的“完整输出绑定”在协同 current/merged 注入范围内被证伪；X252 只证明证据门缺陷与修复提案，不证明工程可用。

**处置：REQUEST_CHANGES_TO_X235_CANONICAL_SCHEMA。** 建议在生产入口调用 X252 累积门，或将 canonical 键集检查移植进 X235；由独立验证单确认集成与回归。
