# X216 — X208 归档定常严格门的残余对抗审计

**Disposition: REQUEST_CHANGES；待异模型独立复核。**

## 1. 案例、契约与参考资格

审计对象是 X208 归档定常严格证据门（目标提交 `e13fa3070726a1bd835941b30fd9fe7bb1dc1a36`）。X208 的职责是把四份 SUBOFF 裸艇力史归档的定常性、结构延长下限和来源哈希封装成可复核证据；其内部 `_validate_evidence` 与 `--check` 是进入 SP1 误差预算前的最后一道静态门。

本单不重新计算物理阻力，只挑战证据门本身。冻结参考仍为仓内 `benchmarks/LBM-SUBOFF-BENCH/case.json` 与 `examples/suboff_experimental_resistance.py` 已转录的 AFF-1 主锚；本单没有新的求解器 C_T，因此**不能回答物理偏差是否 <3%**。涉及船舶安全的工程结论不替代专业审查与签审。

## 2. 方法与执行路径

1. 绑定 X208 源码、JSON、Markdown、测试及四份源归档的 SHA-256。
2. 在 canonical bundle 上施加 8 类布尔/整数/浮点类型混淆、2 类不可哈希身份变异。
3. 对 X208 `--check` 施加重复键、隐藏非有限常量、Markdown 篡改三类文件变异。
4. 对 X208 `_load_archive` 的无哈希调用路径施加重复 `ct_cv` 键变异。
5. X216 使用严格 JSON 解析（拒绝重复键、NaN、Infinity 和溢出浮点）、递归类型敏感比较、身份类型预校验及 Markdown SHA-256 绑定重放同一组变异。
6. 以 4 个仅改变 `runs`/`sources` 顺序的合法控件检查过度拒绝。

复现命令：

```bash
PYTHONPATH=$PWD:$PWD/src python3 tools/suboff_accuracy/x216_x208_residual_audit.py --check
PYTHONPATH=$PWD:$PWD/src pytest -q tools/suboff_accuracy/x216_test_x208_residual_audit.py
```

## 3. 计算结果

| 指标 | 结果 |
|---|---:|
| X208 类型混淆假接受 | 8/8 |
| X208 不可哈希身份崩溃 | 2/2 |
| X208 文件/文档变异假接受 | 4/4 |
| X216 严格门拒绝 | 14/14 |
| canonical 接受 | 是 |
| 合法排序控件接受 | 4/4 |
| 求解器步数 | 0 |
| 远端作业数 | 0 |

| 变异 | 类别 | X208 结果 | X216 结果 |
|---|---|---|---|
| `n_blocks_false` | type_confusion | false_accept | rejected |
| `stationary_zero` | type_confusion | false_accept | rejected |
| `can_save_zero` | type_confusion | false_accept | rejected |
| `statistical_guarantee_zero` | type_confusion | false_accept | rejected |
| `total_steps_float` | type_confusion | false_accept | rejected |
| `warmup_steps_float` | type_confusion | false_accept | rejected |
| `target_warmup_float` | type_confusion | false_accept | rejected |
| `min_additional_float` | type_confusion | false_accept | rejected |
| `run_id_list` | identity_type | crash | rejected |
| `source_path_list` | identity_type | crash | rejected |
| `duplicate_key_check` | serialization_or_document_binding | false_accept | rejected |
| `hidden_nonfinite_check` | serialization_or_document_binding | false_accept | rejected |
| `markdown_tamper_check` | serialization_or_document_binding | false_accept | rejected |
| `archive_duplicate_ct_key` | serialization_or_document_binding | false_accept | rejected |

## 4. 严重度排序的发现

### X216-F1 — HIGH：Python 相等语义导致 8/8 类型混淆假接受

`False == 0`、`1200 == 1200.0` 使 X208 把布尔值当作整数、把浮点数当作整数步数。受影响字段包括 `n_complete_ftt_blocks`、`stationary`、`can_save`、`statistical_success_guaranteed`、`total_steps`、`warmup_steps`、`target_warmup_steps`、`min_additional_steps`。X216 要求 JSON 类型逐层完全一致，8/8 拒绝。

### X216-F2 — HIGH：2/2 不可哈希身份使验证器崩溃

`run_id=[]` 或 `source.path=[]` 在 X208 进入集合成员判断前触发 `TypeError: unhashable type: 'list'`，而不是返回证据违规。X216 先验证身份必须是字符串，2/2 返回违规且不崩溃。

### X216-F3 — HIGH：`--check` 接受重复键与隐藏非有限常量

X208 使用默认 `json.loads`。重复 `schema` 键且最后一个值为 canonical 时，或首个重复值为 `NaN`、最后一个值为 canonical 时，`--check` 均返回 0。X216 严格加载器分别拒绝重复键和非有限常量，2/2 拒绝。

### X216-F4 — MEDIUM：Markdown 报告未绑定

X208 `--check` 不读取 Markdown；在 JSON 不变时任意篡改结论，检查仍返回 0。X216 将 Markdown 的 SHA-256 纳入文件门，1/1 拒绝。

### X216-F5 — MEDIUM：无哈希归档路径接受重复 `ct_cv` 键

在首个 `ct_cv` 重复值为 `NaN`、最后一个值为 canonical 时，X208 `_load_archive` 接受该归档并返回 1200 个样本。X216 在语义检查前执行严格 JSON 解析，1/1 拒绝。该控件是序列化反例，不是物理运行。

## 5. 测试证据与未执行项

- `python3 -m py_compile tools/suboff_accuracy/x216_x208_residual_audit.py`：退出码 0。
- `python3 tools/suboff_accuracy/x216_x208_residual_audit.py --check`：退出码 0；输出 `strict_reject=14/14, legal_accept=4/4`。
- `pytest -q tools/suboff_accuracy/x216_test_x208_residual_audit.py`：**73 passed, 0 failed, 0 skipped**；1 个第三方弃用警告。
- 未运行求解器，未生成本地或远端物理力史；未预测延长后的未来漂移、趋势或 CI95；未做实验 C_T 对比、网格收敛或工程验收。
- 本单与 X208 由同一执行者完成，异模型独立复核尚未进行；不得把本审计视为工程验收。

## 6. 过度声明与处置

X208 对 X200 的既有分类和结构延长下限没有被本单证伪；被证伪的是 X208 严格门对自身证据的完整性保证。X208 当前不能证明类型、身份、序列化和 Markdown 未被歧义或篡改。据此对 X208 作出 **REQUEST_CHANGES**。

建议修复：

1. 用递归类型敏感比较替换裸 `!=`，禁止 bool/int/float 互认。
2. 在集合成员判断前验证 `run_id` 与 `source.path` 为字符串。
3. `--check` 使用拒绝重复键、非有限常量和溢出浮点的严格 JSON 加载器。
4. 将 Markdown 纳入 SHA-256 绑定，或明确声明其不在证据门范围内。
5. 归档加载器在语义检查前拒绝重复键，即使调用方未提供预期哈希。

## 7. 证据与图件说明

机器证据：`docs/suboff_accuracy/X216_x208_residual_audit.json`；盲预测：`docs/suboff_accuracy/X216_prereg.json`。X216 自身 JSON 同时绑定本 Markdown 与 prereg 的 SHA-256，且其 `--check` 使用类型敏感比较。本单只有静态证据门分析，没有速度/压力场，因此仓内不附场量云图；API 进展报告另附变异结果比较图。
