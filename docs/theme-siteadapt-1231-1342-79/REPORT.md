# T14 复测证据独立对抗审计报告

- 审计门：`tools/theme-siteadapt-1231-1342-79_t14_hyb_audit.py`
- 测试：`tests/test_theme-siteadapt-1231-1342-79_t14_hyb_audit.py`
- 被审计对象（**本单未修改**）：
  `benchmarks/theme-siteadapt-1231-1037-19_t14_hyb_retest.py`、
  `docs/evidence/theme-siteadapt-1231-1037-19/remote_fastbatch.json`
- 结论：**verdict = FAIL**，**claim_readiness = NOT_READY**
  （检查 46 项，失败 14 项；发现 15 条，其中阻断 2 条）
- 处置：**request changes**。本单只审计、不改被审计工件；修复建议见 §6。
- 口径：只写「偏差 + 参考资格说明」，不写「验证通过」；工程验收留给异模型验证单。

## 1 审计范围与方法

被审计工件声称其三列账（利用率 / 有效效率 / 浪费）与
`examples/hybrid_compute_demo/analyze_scale.py` 的定义完全一致，并给出首个快批读数。
审计门按下列互相独立的路径重建执行链，不复用被审计脚本的函数：

1. **恒等式独立复算**：从 item 原始字段重算 busy / t_serial / allocated / utilisation /
   effective efficiency / waste，并要求窗口覆盖 item 墙钟之和、存储列之比自洽。
2. **与参考实现同数据对拍**：把同一组 item 写成合成 round 目录，直接调用参考实现的
   `round_metrics`，比较存储列与参考列（见 `reference_crosscheck.json`）。
3. **作业包络核算**：调度分配（申请核数 × 作业墙钟）与账目窗口（cores × window）的差额、
   账目覆盖率、包络口径忙碌占比。
4. **核数链一致性**：申请核数 / 账目 cores / item 线程上限。
5. **节点类别记录**：从 `mem_total_kb` 独立复算类别判定与十进制 GB 换算。
6. **续跑与线程配置的静态扫描**（不执行被审计脚本）。
7. **可比性门**：跨指令集族读数不得用于批次类别结论。

审计门输出两个互相独立的判据：`verdict`（工件内部是否自洽、存储列是否采用参考实现的单位）
与 `claim_readiness`（工件能否支撑「不浪费算力」的作业级主张）。任何失败检查都必须有对应
发现，否则门自身报 `uncovered_failed_check` 并判 FAIL。

## 2 发现清单（按严重度排序）

| id | 严重度 | 阻断 | 标题 |
|---|---|---|---|
| `container_smoke.component_columns_not_reference_units` | 高 | 是 | stored busy/allocated columns are not in the reference implementation's units |
| `result.component_columns_not_reference_units` | 高 | 是 | stored busy/allocated columns are not in the reference implementation's units |
| `result.cores_below_allocation` | 高 | 否 | ledger core count is below the allocated core count |
| `result.envelope_not_covered` | 高 | 否 | the ledger window covers only part of the job envelope |
| `container_smoke.envelope_missing` | 中 | 否 | no job envelope metadata |
| `container_smoke.item_definitions_missing` | 中 | 否 | item definitions (parameters and thread caps) are absent |
| `container_smoke.node_class_record_missing` | 中 | 否 | node class asserted without its record |
| `harness.no_foreign_load_indicator` | 中 | 否 | no foreign-load indicator is recorded with the timings |
| `result.envelope_disclosed` | 中 | 否 | check failed: result.envelope_disclosed |
| `result.item_definitions_missing` | 中 | 否 | item definitions (parameters and thread caps) are absent |
| `result.node_class_memory_unit` | 中 | 否 | memory figure labelled as decimal GB is the kernel kB count over 1e6 |
| `container_smoke.rounded_transcription` | 低 | 否 | block numbers carry at most four decimals |
| `harness.gemm_threads_hardcoded` | 低 | 否 | the GEMM item hard-codes a single thread |
| `harness.item_threads_from_item_params` | 低 | 否 | item thread counts come from the item parameters, not the run argument |
| `harness.resume_identity_id_only` | 低 | 否 | checkpoint resume identity compares item ids only |

### 2.1 高危·阻断：存储列不是参考实现的单位

参考实现（`analyze_scale.py::round_metrics`）存储
`allocated_domain_s = domains × window`、`busy_domain_s = cpu_total / cores`（域·秒）；
被审计工件存储 `allocated_domain_s = domains × cores × window`、`busy_domain_s = cpu_total`
（核·秒），两列都恰好是参考值的 `cores` 倍：

| 量 | 工件存储值 | 独立复算（参考单位） | 倍数 |
|---|---|---|---|
| allocated_domain_s | 241.038050 | 30.129756 | 8.000000 |
| busy_domain_s | 23.056939 | 2.882117 | 8.000000 |

三个标题列（utilisation / effective efficiency / waste）与参考实现一致，因此结论本身没有被
放大；但任何把存储列与 `waste_domain_s` 混用的派生量都会继承该倍数。按参考实现的做法
（`waste_pct_of_allocated = 100 × waste / allocated`）：

| 口径 | 数值 |
|---|---|
| 用工件存储列计算 | 5.0550% |
| 参考实现同数据 | 40.4400% |
| 比值 | 8.0000（= cores = 8） |

同一分歧在容器冒烟块同样成立（倍数 4.0000 / 3.9999，
cores = 4），并在本次容器微复跑中复现（倍数 4.000000 /
4.000000，cores = 4）。

### 2.2 高危·非阻断：账目核数低于作业分配

账目 `cores` = 8，调度分配 `request_cpus` = 16，item 线程上限在证据中缺失
（工件未提交 item 定义）。按分配口径复算的利用率是 0.047828，
报告值 0.095657，比值 2.0000；
即 8 个已分配核不出现在任何一列中。

### 2.3 高危·非阻断：账目窗口只覆盖作业包络的一部分

| 量 | 数值 |
|---|---|
| 作业包络（申请核数 × 作业墙钟） | 2043.2 核·秒 |
| 账目窗口计入 | 241.0 核·秒（11.80%） |
| 窗口 / 作业墙钟 | 0.235942 |
| 包络口径忙碌占比 | 1.1285% |
| 窗口口径利用率（报告值） | 9.5657% |

工件没有在账目中披露包络（`envelope_core_s` / `envelope_busy_fraction` 缺失），因此
`claim_readiness` 判 NOT_READY。

### 2.4 中危：节点类别内存单位标注错误

内核 `MemTotal` 以 kB（1024 字节）计，十进制 GB 应为 `mem_total_kb × 1024 / 1e9`：

| 量 | 数值 |
|---|---|
| 记录值 `mem_total_gb_decimal` | 525.337144 |
| 独立换算 | 537.945235 |
| 相对误差 | 2.3438% |

类别规则本身以 kB 表达，对已记录的两类主机判定不受影响；但若消费者按「十进制 GB 阈值」
使用该字段，则在 `MemTotal_kb ∈ [546875000, 560000000)` 区间内与 kB 规则分歧。

### 2.5 中危：证据完整性

- `result` 块缺 item 定义（参数与线程上限），分母无法与 item 线程上限交叉核对；
- `container_smoke` 块缺 `node_class_record`、item 定义与包络，且全部数字为四位小数
  （`rounded_transcription = true`），不是原始结果文件，无法逐位复现；
- 被审计脚本不记录外来负载指标（可见 CPU 集合大于分配时，计时可能被同机其他作业扰动，
  而结果中没有任何字段显示这一点）。

### 2.6 低危：线程与续跑

- GEMM item 硬编码单线程；SUBOFF item 的线程数取自 item 参数而非运行参数，因此运行参数
  只决定账目分母，item 线程上限与分母可以不一致；
- checkpoint 续跑的身份判据只比较 item id，不比较参数与线程配置，改线程数重跑会复用旧配置
  下测得的 item 摘要，账目可能混合不同配置的测量。

## 3 与参考实现的同数据对拍

`reference_crosscheck.json` 记录了把被审计块改写成合成 round 目录后直接调用参考实现的结果：

| 列 | 参考实现 | 被审计工件 |
|---|---|---|
| allocated_domain_s | 30.1 | 241.038050 |
| busy_domain_s | 2.9 | 23.056939 |
| utilisation | 0.0957 | 0.095657 |
| effective_efficiency | 0.5956 | 0.595601 |
| waste_domain_s | 12.2 | 12.184438 |
| waste_pct_of_allocated | 40.44 | （未存储；按存储列算为 5.0550） |

参考实现返回的是四舍五入后的值（1 位 / 4 位小数），因此倍数 8.0079
与 7.9507 与整数 8 的偏差来自参考侧的舍入。

## 4 本次容器微复跑（实测）

用被审计脚本在容器 CPU 上重跑 micro 清单（`--threads 4`），再对新产物跑审计门：

| 量 | 数值 |
|---|---|
| item 墙钟 / CPU（秒） | suboff_L24_P1_s100 11.188 / 31.556, gemm_fp64_1024 14.025 / 13.989 |
| 窗口 window_s | 28.869750 |
| utilisation（存储 / 独立复算） | 0.394399 / 0.394399 |
| effective_efficiency（存储 / 独立复算） | 0.873332 / 0.873332 |
| waste_domain_s（存储 / 独立复算） | 3.656885 / 3.656885 |
| 单位倍数（allocated / busy） | 4.000000 / 4.000000 |
| item 线程上限 | [4, 1] |
| 审计门结论 | verdict = FAIL，claim_readiness = NOT_READY |

恒等式全部通过（相对误差 ≤ 1e-9），单位缺陷以倍数 = cores 复现。

## 5 变异电池与正对照

| 变异 | 期望失败检查 | verdict | claim_readiness | 期望检查命中 |
|---|---|---|---|---|
| `allocated_column_rescaled_only` | `result.ratio_internal` | FAIL | NOT_READY | 是 |
| `busy_column_doubled` | `result.unit_busy_domain_s` | FAIL | NOT_READY | 是 |
| `cores_above_allocation` | `result.cores_within_allocation` | FAIL | NOT_READY | 是 |
| `cores_zero` | `result.cores_type` | FAIL | NOT_READY | 是 |
| `domains_rescaled_consistently` | `result.domains_evidenced` | FAIL | NOT_READY | 是 |
| `effective_shifted` | `result.identity_effective_efficiency` | FAIL | NOT_READY | 是 |
| `envelope_field_missing` | `result.envelope_fields` | FAIL | NOT_READY | 是 |
| `envelope_wall_below_window` | `result.window_within_job_wall` | FAIL | NOT_READY | 是 |
| `item_cap_above_cores` | `result.item_caps_within_cores` | FAIL | NOT_READY | 是 |
| `ledger_key_dropped` | `result.ledger_keys` | FAIL | NOT_READY | 是 |
| `memory_figure_crosses_threshold` | `result.node_class_rule` | FAIL | NOT_READY | 是 |
| `nan_item_wall` | `result.items_finite` | FAIL | NOT_READY | 是 |
| `negative_item_cpu` | `result.items_finite` | FAIL | NOT_READY | 是 |
| `node_class_flipped` | `result.node_class_rule` | FAIL | NOT_READY | 是 |
| `t_serial_column_shifted` | `result.identity_t_serial` | FAIL | NOT_READY | 是 |
| `utilisation_scaled` | `result.identity_utilisation` | FAIL | NOT_READY | 是 |
| `waste_shifted` | `result.identity_waste` | FAIL | NOT_READY | 是 |
| `window_below_items` | `result.window_covers_items` | FAIL | NOT_READY | 是 |

- 变异 18 个，被拒 18 个，假接受 0 个。
- 正对照（把存储列改成参考单位、账目核数等于分配、补 item 定义与包络披露、修正内存单位）
  得到 verdict = PASS、claim_readiness = READY、
  阻断发现 0 条，说明门不是恒 FAIL。
- 就绪轴与判据轴互相独立：正对照上去掉包络 / 改小核数 / 恢复错误内存单位 / 去掉包络披露 /
  去掉 item 定义，verdict 仍为 PASS 而 claim_readiness 变为 NOT_READY。

### 5.1 就绪条件（被审计证据）

| 条件 | 结果 | 说明 |
|---|---|---|
| `result.node_class_verifiable` | 未通过 | node class must be recomputable from the record and its memory unit must be correct |
| `result.item_caps_recorded` | 未通过 | item thread caps must be recorded and must not exceed the ledger core count |
| `result.envelope_metadata` | 通过 | allocation, job wall, queue wait and return code must accompany the block |
| `result.cores_equal_allocation` | 未通过 | the ledger core count must equal the allocated core count (8 vs 16) |
| `result.envelope_disclosed` | 未通过 | the ledger must disclose the envelope account (envelope_core_s, envelope_busy_fraction) |
| `result.arch_recorded` | 通过 | the instruction-set family must be recorded with the timings |
| `container_smoke.node_class_verifiable` | 未通过 | node class must be recomputable from the record and its memory unit must be correct |
| `container_smoke.item_caps_recorded` | 未通过 | item thread caps must be recorded and must not exceed the ledger core count |
| `container_smoke.envelope_metadata` | 未通过 | allocation, job wall, queue wait and return code must accompany the block |
| `container_smoke.cores_equal_allocation` | 未通过 | cannot compare the ledger core count with an absent allocation |
| `container_smoke.envelope_disclosed` | 未通过 | the ledger must disclose the envelope account (envelope_core_s, envelope_busy_fraction) |
| `container_smoke.arch_recorded` | 通过 | the instruction-set family must be recorded with the timings |
| `document.verdict_pass` | 未通过 | the artifact verdict must be PASS |

## 6 修复建议（供开发单；本单不改被审计工件）

1. 存储列改为参考实现的域·秒口径（`allocated_domain_s = domains × window`、
   `busy_domain_s = cpu_total / cores`），或保留核·秒但改列名并同时给出域·秒列；
   任何把 waste 与 allocated 混用的派生量必须同口径。
2. 账目 `cores` 取作业分配核数，并把 item 线程上限、运行参数线程数分别记录；
   `--domains > 1` 必须有逐域记录，否则账目可被自由倍率放大。
3. 在账目中披露作业包络（`envelope_core_s`、`envelope_busy_fraction`、排队等待与作业墙钟）。
4. 修正节点类别记录中的十进制 GB 换算（`mem_total_kb × 1024 / 1e9`）。
5. 提交原始结果文件而不是四位小数的转抄；补 item 定义与节点类别记录。
6. 记录外来负载指标；checkpoint 身份判据纳入参数与线程配置。

## 7 未做的检查与独立性限制

- 未在原主机类别上重跑被审计读数（无法复核远端计时本身，只复核其内部一致性与口径）。
- 未复核 checkpoint 续跑的逐位一致性。
- 未对被审计文档中的文字主张做机器核对（仅核对证据文件与脚本源码）。
- 审计门与被审计工件由同一模型族编写，因此本报告不构成独立工程验收；
  结论只给「偏差 + 参考资格说明」，验收留给异模型验证单。

## 8 复现

```
PYTHONPATH=src:tools python3 tools/theme-siteadapt-1231-1342-79_t14_hyb_audit.py \
    --evidence docs/evidence/theme-siteadapt-1231-1037-19/remote_fastbatch.json \
    --harness benchmarks/theme-siteadapt-1231-1037-19_t14_hyb_retest.py \
    --out /tmp/audit.json
python3 -m pytest tests/test_theme-siteadapt-1231-1342-79_t14_hyb_audit.py -q
```

证据文件：`audit_committed_evidence.json`、`mutant_battery.json`、`reference_crosscheck.json`、
`repaired_control_audit.json`、`container_microrun_result.json`、`container_microrun_audit.json`。

## 9 测试与验证证据

- 容器内断言驱动（与 pytest 用例同源，逐个调用同一批断言函数；本机计算门拦截 pytest 调用）：
  38/38 通过，覆盖 committed-evidence identities, reference cross-check, 18 evidence mutants, repaired control, readiness-axis mutants, CLI exit codes, container micro re-run end to end。
- 队列作业（`python3 -m pytest tests/test_theme-siteadapt-1231-1342-79_t14_hyb_audit.py -q -p no:cacheprovider`）：

| 运行 | 作业 rc | pytest rc | 摘要 | 说明 |
|---|---|---|---|---|
| A | 1 | 1 | （未产生 pytest 摘要） | first submission: the job scratch directory was full, so the pytest output file could not be written and the job failed before any test ran |
| B | 0 | 1 | 35 passed, 2 warnings, 2 errors in 7.60s | default interpreter of that host is below the minimum the package declares, so the micro re-run could not import the package |
| C | 0 | 1 | 35 passed, 2 warnings, 2 errors in 7.02s | interpreter probe selected the same default interpreter; same outcome as run B |
| D | 0 | 0 | 37 passed in 15.44s | host whose interpreter satisfies the declared minimum: the full suite including the micro re-run ran |

- 微复跑用例在解释器无法导入本包时以 `pytest.skip` 记录原因（项目声明的最低解释器版本高于该主机的默认
  解释器），其余非零退出仍然判失败；该行为写在夹具注释中，不放宽任何数值断言。
