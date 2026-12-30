# X234 — X216 归档身份与哈希绑定残余审计

**Disposition: REQUEST_CHANGES；待异模型独立复核。**

## 1. 案例、契约与参考资格

审计对象是 X216（提交 `08d9f8e0ecbb56e9b49fb50751166324e7cf98bd`）的 `strict_validate_archive`。X216 将自身定位为 X208 归档定常严格门的累积修复；本单检验其直接归档验证入口是否把输入绑定到四份冻结力史。

冻结参考仍为仓内四份 SUBOFF 裸艇归档及其 SHA-256；本单不重新计算物理阻力，因此不能回答主锚 C_T 偏差是否 <3%。涉及船舶安全的工程结论不替代专业审查与签审。

## 2. 方法与执行路径

1. 绑定 X216 源码、JSON、Markdown、测试及其 X208 依赖的 SHA-256。
2. 从 canonical `S0-A1-G0` 构造 12 个单概念变异，覆盖身份、步数、热身、网格、速度、力史、额外元数据、派生结果和辅助历史。
3. 先证明每个变异都能通过 X208 `_load_archive` 的语义合同，再调用 X216 `strict_validate_archive`。
4. X234 先计算归档字节 SHA-256，并要求其属于四份冻结归档；随后执行严格 JSON 解析、X208 语义检查和 run_id 身份检查。

复现命令：

```bash
PYTHONPATH=$PWD:$PWD/src python3 tools/suboff_accuracy/x234_x216_archive_binding_audit.py --check
PYTHONPATH=$PWD:$PWD/src pytest -q tools/suboff_accuracy/x234_test_x216_archive_binding_audit.py
```

## 3. 计算结果

| 指标 | 结果 |
|---|---:|
| X216 假接受 | 12/12 |
| X208 语义加载器接受 | 12/12 |
| X234 严格门拒绝 | 12/12 |
| canonical 归档接受 | 4/4 |
| 求解器步数 | 0 |
| 远端作业数 | 0 |

| 变异 | 类别 | X216 | X234 |
|---|---|---|---|
| `run_id_alias` | identity | false_accept | rejected |
| `total_steps_decrement` | run_metadata | false_accept | rejected |
| `warmup_window_alias` | run_metadata | false_accept | rejected |
| `grid_shape_alias` | physics_metadata | false_accept | rejected |
| `lattice_speed_alias` | physics_metadata | false_accept | rejected |
| `ct_sample_alias` | force_history | false_accept | rejected |
| `extra_benchmark_meta_key` | unbound_metadata | false_accept | rejected |
| `extra_configuration_key` | unbound_metadata | false_accept | rejected |
| `extra_history_row_key` | unbound_metadata | false_accept | rejected |
| `result_ct_alias` | derived_result | false_accept | rejected |
| `schema_alias` | document_identity | false_accept | rejected |
| `y_plus_history_alias` | auxiliary_history | false_accept | rejected |

## 4. 严重度排序的发现

### X234-F1 — HIGH：X216 strict archive validation is not bound to frozen archive identity

证据：`{"affected_scope": "any semantically valid JSON archive passed to strict_validate_archive", "false_accepts": 12, "mutations": ["run_id_alias", "total_steps_decrement", "warmup_window_alias", "grid_shape_alias", "lattice_speed_alias", "ct_sample_alias", "extra_benchmark_meta_key", "extra_configuration_key", "extra_history_row_key", "result_ct_alias", "schema_alias", "y_plus_history_alias"]}`

### X234-F2 — HIGH：Run identity, physics metadata, force samples, and derived results can all change without rejection

证据：`{"canonical_archives": 4, "categories": ["auxiliary_history", "derived_result", "document_identity", "force_history", "identity", "physics_metadata", "run_metadata", "unbound_metadata"]}`

### X234-F3 — MEDIUM：X216 canonical bundle checks do not protect direct strict_validate_archive callers

证据：`{"direct_call_false_accepts": 12, "note": "the public archive validator checks syntax and semantics but not membership in the frozen set"}`

## 5. 测试证据与未执行项

- `--check` 同时比对机器证据与由报告程序化渲染的 Markdown，避免数字手抄。
- 测试覆盖 12/12 变异、4/4 canonical、语义加载器接受、身份/哈希绑定、重复键与文档篡改拒绝。
- 未运行求解器，未生成本地或远端物理力史；未预测延长后的未来漂移、趋势或 CI95；未做实验 C_T 对比、网格收敛或工程验收。
- 本单与 X216 由同一执行者完成，异模型独立复核尚未进行；不得把本审计视为工程验收。

## 6. 过度声明与处置

X216 对 X208 的既有类型、序列化和 Markdown 绑定修复没有被本单证伪；被证伪的是其直接归档验证入口对“合法但非冻结归档”的拒绝保证。据此对 X216 作出 **REQUEST_CHANGES**。

建议修复：在 `strict_validate_archive` 入口先要求归档 SHA-256 属于四份冻结源，再执行严格解析和语义检查；不得只依赖调用方后续传入 canonical bundle。

## 7. 证据与图件说明

机器证据：`docs/suboff_accuracy/X234_x216_archive_binding_audit.json`；盲预测：`docs/suboff_accuracy/X234_prereg.json`。本单只有静态证据门分析，没有速度/压力场，因此仓内不附场量云图；API 进展报告另附变异结果比较图。
