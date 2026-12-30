# X259 — X253 delegate-result key contract audit

**Disposition: REQUEST_CHANGES；待独立复核。**

## 1. Case, contract, and reference qualification

X253 的严格结果合同要求精确三键对象，但其额外键诊断直接对原始键集合调用 `sorted`。当额外键含混合 Python 类型时，比较操作抛出 `TypeError`；`strict_validate` 又只捕获 delegate 调用异常，不捕获合同校验异常。本单只审计结果对象键集鲁棒性，不涉及物理 C_T 基准，因此物理误差 `<3%` 为 **not_applicable**。

## 2. Method and execution path

1. 绑定 X253 源码、测试与归档证据的 SHA-256。
2. 在 canonical 结果上只改变 object-key 集合，执行 8 个预声明单概念变异。
3. 分别调用 X253 `strict_result_errors` 与 `strict_validate`，记录结构化拒绝、假接受或崩溃。
4. X259 先要求精确 `dict` 与字符串键，再仅对类型名/字符串显示值排序，从而避免原始键比较。
5. 检查 6 个合法控件并提供一键证据复跑。

## 3. Results

- X253 contract crashes: **8/8**.
- X253 validate crashes: **8/8**.
- X253 any-path crashes: **8/8**; false accepts: **0/8**.
- X259 structured rejections: **8/8**; crashes: **0/8**.
- Legal controls: X253 accepted **6/6**, X259 accepted **6/6**.
- Solver steps, remote jobs, GPU jobs, and node hours are all **0**.

| mutation | X253 contract | X253 validate | X259 |
|---|---|---|---|
| `extra_str_int` | crash:TypeError | crash:TypeError | reject |
| `extra_int_none` | crash:TypeError | crash:TypeError | reject |
| `extra_str_none` | crash:TypeError | crash:TypeError | reject |
| `extra_bytes_str` | crash:TypeError | crash:TypeError | reject |
| `extra_tuple_str` | crash:TypeError | crash:TypeError | reject |
| `missing_plus_str_int` | crash:TypeError | crash:TypeError | reject |
| `extra_bool_str` | crash:TypeError | crash:TypeError | reject |
| `extra_float_str` | crash:TypeError | crash:TypeError | reject |

| legal control | X253 accepted | X259 accepted |
|---|---:|---:|
| `canonical_accept` | True | True |
| `canonical_reject` | True | True |
| `unicode_reject` | True | True |
| `zero_checks_reject` | True | True |
| `reordered_keys` | True | True |
| `json_roundtrip` | True | True |

## 4. Severity-ranked findings

### F1 — MEDIUM: mixed-type extra keys crash both X253 entry points

X253 在 `strict_result_errors` 中对 `set(result) - RESULT_KEYS` 直接调用 `sorted`。字符串与整数/None/bytes/tuple/布尔/浮点键混合时，Python 抛出 `TypeError`。`strict_validate` 的 `try` 仅包围 delegate 调用，因此同一异常从合同校验阶段逃逸。预声明 8 例全部复现；这是合同鲁棒性与流水线可用性缺陷，不是物理阻力误差。

### F2 — LOW: error text depends on orderable raw keys

即使额外键全部同属可排序类型，X253 的诊断也暴露原始键表示；混合类型下则无法生成诊断。X259 将非字符串额外键聚合为类型名与计数，不比较原始对象，保证确定性结构化拒绝。

## 5. Error criterion and verification

预声明接受标准为 X253 ≥4/8 崩溃且 0/8 假接受，X259 8/8 结构化拒绝且 0 崩溃，6/6 合法控件接受。实测值见表；没有实验 C_T 参考，物理误差 `<3%` 不适用。证据门指标是崩溃数与结构化拒绝数，不以测试通过替代工程验收。

```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x259_x253_key_contract_audit.py --build docs/suboff_accuracy/X259_x253_key_contract_audit.json
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x259_x253_key_contract_audit.py --check
PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x259_test_x253_key_contract_audit.py
```

## 6. Limitations, checks not run, and disposition

- Not run: production driver integration, full repository suite, solver steps, remote/GPU work, physical C_T, stationarity, grid convergence, and independent model review.
- The injected delegate isolates the key contract; it does not claim that production X154 currently emits non-string keys.
- Filesystem races, permissions, and resource exhaustion are outside this result-key audit.
- Remediation: port X259's exact-dict/string-key checks and safe extra-key formatting into X253, or route callers through the X259 strict proxy. Integration remains pending independent verification.

**处置：REQUEST_CHANGES_TO_X253_KEY_CONTRACT.**
