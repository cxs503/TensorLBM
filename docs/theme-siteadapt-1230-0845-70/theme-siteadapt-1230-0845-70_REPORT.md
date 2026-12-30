# theme-siteadapt-1230-0845-70 · 线程预算启动前门独立对抗审计

审计对象：已合并的 SUBOFF fast-CPU 线程预算启动前门
（`src/tensorlbm/suboff_fast_cpu.py` 的 `_resolve_thread_budget`；
`tools/theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py` 的 `check_audit`；
`docs/theme-siteadapt-1230-0727-15_suboff_thread_budget/` 的 post_fix / pre_fix 证据）。

服务场景：`infra-for:suboff`（缩短 SUBOFF 生产算例墙钟时间并保护其精度预算：
防止 `ranks x threads > affinity` 的超订阅记录被证据门假接受）。

## 1 独立复跑（探针重放，2-CPU affinity，独立驱动脚本）

已归档 post_fix 摘要（被审对象）：`invalid_total=8, invalid_accepted=0, invalid_rejected_value_error=8, invalid_oversubscribed=0, valid_total=4, valid_accepted=4, valid_finite=4, valid_max_fx_rel_delta=0.0`。

本单独立重放摘要（`theme-siteadapt-1230-0845-70_replay.json`）：
`invalid_total=8, invalid_accepted=0, invalid_rejected_value_error=8, invalid_oversubscribed=0, valid_total=4, valid_accepted=4, valid_finite=4, valid_max_fx_rel_delta=0.0`；
`source_commit=e44a23dfef19e102d57de4bae9eca8c701dd7549`，`affinity_cpu_ids=[0, 1]`。

8 个越界配置（全部 fail-closed，ValueError，未进入 worker/shared memory）：

| id | P | threads | pin | rc | error_type |
|---|---|---|---|---|---|
| `p1_none_t3` | 1 | 3 | none | 2 | ValueError |
| `p1_numa_t3` | 1 | 3 | numa | 2 | ValueError |
| `p2_none_t2` | 2 | 2 | none | 2 | ValueError |
| `p2_numa_t2` | 2 | 2 | numa | 2 | ValueError |
| `p3_none_t1` | 3 | 1 | none | 2 | ValueError |
| `p3_numa_t1` | 3 | 1 | numa | 2 | ValueError |
| `p1_none_t4` | 1 | 4 | none | 2 | ValueError |
| `p2_none_t3` | 2 | 3 | none | 2 | ValueError |

4 个合法配置（全部 finite，fx 与归档值逐位一致）：

| id | P | threads | effective | placement | baseline f_x | f_x rel delta |
|---|---|---|---|---|---|---|
| `p1_none_t1` | 1 | 1 | 1 | affinity | 1.423e+00 | 0.000e+00 |
| `p1_none_t2` | 1 | 2 | 2 | affinity | 1.423e+00 | 0.000e+00 |
| `p2_none_t1` | 2 | 1 | 1 | affinity | 1.423e+00 | 0.000e+00 |
| `p2_none_auto` | 2 | 0 | 1 | affinity | 1.423e+00 | 0.000e+00 |

## 2 证据门变异矩阵（18 类预声明变异）

结果（`theme-siteadapt-1230-0845-70_mutations.json`）：
- 已合并 `check_audit`：假接受 **18/18**，崩溃 0；
- 新严格门：拒绝 **18/18**；
- 真证据：旧门 accepted，新门 accepted；
- pre_fix 证据：旧门 rejected，新门 rejected（`invalid_accepted=6`，`source_commit=478447d477351ae389a1429b1bfe5a2dcb4f31bc`）；
- 合法控件：['accepted', 'accepted', 'accepted']（genuine / reversed_results / source_commit_head）。

| 变异 | 旧门 | 严格门 | 严格门首条错误 |
|---|---|---|---|
| `bool_invalid_accepted` | accepted | rejected | `summary.invalid_accepted must be integer 0, got False` |
| `float_invalid_rejected` | accepted | rejected | `summary.invalid_rejected_value_error must be integer 8, got 8.0` |
| `nan_summary_delta` | accepted | rejected | `evidence JSON rejected: non-finite JSON constant: NaN` |
| `string_accepted_valid` | accepted | rejected | `p1_none_t2: accepted must be a JSON boolean` |
| `string_rejected_invalid` | accepted | rejected | `p1_none_t3: rejected_value_error must be a JSON boolean` |
| `forged_summary_drift` | accepted | rejected | `p1_none_t2: fx_rel_delta is not the recomputed relative drift` |
| `nan_result_delta` | accepted | rejected | `evidence JSON rejected: non-finite JSON constant: NaN` |
| `missing_invalid_result` | accepted | rejected | `result id p2_none_t2 must appear exactly once (got 0)` |
| `duplicate_valid_result` | accepted | rejected | `result id p1_none_t2 must appear exactly once (got 2)` |
| `unknown_result_id` | accepted | rejected | `results[12]: unknown or non-string id 'p9_none_t1'` |
| `budget_allowed_inflated` | accepted | rejected | `p1_none_t2: thread_budget.allowed_per_rank must be 2, got 99` |
| `budget_affinity_inflated` | accepted | rejected | `p1_none_t2: thread_budget.affinity_cpus must be 2, got 8` |
| `budget_placement_mismatch` | accepted | rejected | `p1_none_t2: thread_budget.placement must be 'affinity', got 'num` |
| `budget_requested_unbound` | accepted | rejected | `p1_none_t2: thread_budget.requested must be 2, got 7` |
| `budget_effective_float` | accepted | rejected | `p1_none_t2: thread_budget.effective must be an integer` |
| `contract_drifted` | accepted | rejected | `case_contract.steps must be integer 1` |
| `source_commit_foreign` | accepted | rejected | `source_commit is not a commit in this repository` |
| `duplicate_json_key` | accepted | rejected | `evidence JSON rejected: duplicate JSON key: 'valid_max_fx_rel_de` |

## 3 严格门相对旧门新增的约束

1. 重复 JSON 键、非有限常量（NaN/Infinity）在解析阶段即拒绝；
2. 摘要全部字段由逐条记录重算（计数 + `valid_max_fx_rel_delta`），拒绝 `False`/`8.0` 冒充整数计数；
3. 布尔/字符串/整数严格类型：`accepted`、`rejected_value_error`、`oversubscribed` 必须是 JSON 布尔；
4. 结果 id 集合必须与声明契约的 12 个 id 一一对应（缺项、重复、额外 id 均拒绝）；
5. `fx_rel_delta` 由 `current_fx_last`/`baseline_fx_last`/`record.fx_last` 重算，逐条与 1e-12 容差比较；
6. `thread_budget` 字段与 case 契约重算绑定（`allowed_per_rank = affinity // P`、`effective = requested or max(1, allowed)`、`placement` 与 `pin` 一致、`ranks x effective <= affinity`）；
7. `case_contract` 必须等于声明契约；
8. `source_commit` 必须是本仓 commit 且该 commit 上求解器源与旧审计工具的 Git blob 与工作树一致
   （真证据 `632c9eb…` 绑定 `src/tensorlbm/suboff_fast_cpu.py` blob `667d27df…` 与旧工具 blob `8759f13e…`；
   pre_fix 自称的 `478447d…` 上求解器 blob 为 `3708c667…` 且无旧工具，故未绑定）；
9. 非法结果必须有非零返回码、`worker.ok=false`、`error_type=ValueError` 与说明 CPU 预算原因的错误文本，且不得携带力漂移字段。

## 4 复现命令

```
PYTHONPATH=$PWD/src:$PWD python3 tools/theme-siteadapt-1230-0845-70_thread_budget_gate_audit.py \
  --compare-to docs/theme-siteadapt-1230-0727-15_suboff_thread_budget/theme-siteadapt-1230-0727-15_post_fix.json \
  --output-replay /tmp/replay.json
PYTHONPATH=$PWD/src:$PWD python3 tools/theme-siteadapt-1230-0845-70_thread_budget_gate_audit.py \
  --evidence docs/theme-siteadapt-1230-0727-15_suboff_thread_budget/theme-siteadapt-1230-0727-15_post_fix.json \
  --output-mutations /tmp/mutations.json
PYTHONPATH=$PWD/src:$PWD python3 tools/theme-siteadapt-1230-0845-70_thread_budget_gate_audit.py \
  --check docs/theme-siteadapt-1230-0727-15_suboff_thread_budget/theme-siteadapt-1230-0727-15_post_fix.json
PYTHONPATH=$PWD/src:$PWD python3 -m pytest -q tests/test_theme-siteadapt-1230-0845-70_thread_budget_gate_audit.py
```

测试证据：`theme-siteadapt-1230-0845-70_pytest.txt`（61 passed, 1 warning in 5.08s）。

## 5 局限与未完成项

- 探针为容器内 2-CPU affinity、L=4、1 步的微型运行；只覆盖 `placement=affinity` 分支，
  `pin=numa` 的有效案（`automatic = max(1, allowed - 2)`）没有归档有效证据，本单未新增该分支实测；
- 未修改已合并的旧门与求解器（只新增审计工具、测试与证据）；旧门是否加固由独立开发单决定；
- 本单是开发侧审计，工程可用性判定留给异模型验证单；
- 不涉及安全领域的专业审查与签审；本证据不替代任何签审结论。
