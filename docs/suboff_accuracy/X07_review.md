# X07 对抗性复核

## 复核对象与独立性

- 复核提交：`3120872a9`（`Add pointer-bound SUBOFF throughput ledger and rounding audit`）。
- 复核产物：`tools/suboff_accuracy/x07_throughput_ledger.py`、`x07_test_throughput_ledger.py`、`docs/suboff_accuracy/X07_throughput_table.json`、`X07_throughput_table.md`、`X07_validation.txt`。
- 独立性限制：复核者与实现者共享同一工作树上下文，未由异模型或第二执行者复跑；因此本报告是自查式对抗复核，不冒充独立验证。

## 范围与已执行检查

- 重建执行路径：`SP0_analysis.json::compute_budget` → 9 条记录校验 → 18 条原始 JSON Pointer 核对 → 唯一缩放组复算 → JSON/Markdown 输出。
- `python3 -m py_compile`：退出码 0。
- `PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x07_test_throughput_ledger.py`：21 passed，1 warning，退出码 0。
- `python3 tools/suboff_accuracy/x07_throughput_ledger.py --check`：退出码 0，输出 `OK`。
- 5 个新增文件严格站点扫描：全部 `[]`。
- 反例覆盖：墙钟算术不一致、零步数、负/空/非有限步时、非整数进程数、缺字段、坏指针、缩放批次/硬件/分辨率不一致、输出篡改检测。

## 按严重度排序的发现

### 1. 中等：两条源墙钟记录存在舍入级不一致，阻断「全通过」表述

证据：

- `fast_path_l240_2nodes_slow_batch`：`wall_s=769.7`，而 `s_per_step×steps=769.658`，相对差 `5.4566714304313383e-05`。
- `fast_path_l240_1node_fast_batch`：SP0 派生 `wall_s=489.694`，原始 `/t2000_s=489.7`，相对差 `1.2252399428163786e-05`。

复现：运行 `python3 tools/suboff_accuracy/x07_throughput_ledger.py --check` 后，查看 JSON 中 `summary.n_arithmetic_failed=1`、`summary.n_raw_failed=1`。

影响：不改变缩放效率结论，但证伪了预注册的「9/9 精确算术、18/18 精确指针」假设。任何下游报告不得写成全通过。建议源记录未来保留完整精度；本单受只新增文件约束，未改既有 SP0 文件。

### 2. 低：`cells_total` 不完整，单元吞吐不能全覆盖

9 条源记录未统一携带 `cells_total`，因此输出明确置空，不补猜。工具支持该字段并在测试中验证 `cell_steps_per_s` 算术。

### 3. 低：单步分配冒烟与稳态吞吐并列，但已显式标注

`amr_l120_3devices_allocation_smoke` 的 `measurement_kind=smoke`，报告明确其不是稳态证据；未用于缩放或硬件排名。

## 未运行项

- 未运行任何新的求解器、远端性能实验或 GPU 作业。
- 未运行全仓测试套件。
- 未由第二执行者独立复算。
- 未评估 C_T 精度、网格收敛或定常性；这些均不适用本单。

## 过度声明检查

- 工具没有声称新的 C_T、定常性、硬件优劣或最优配置。
- 唯一合法缩放组只比较同批次、同代码、同 L 的慢批 L=240 1→2 节点；效率 `0.8162729420080087` 与源 `0.8163` 的差为 `2.705799199131942e-05`。
- 预注册全通过假设已被证伪，必须保留失败状态。

## 处置

**approve with notes**：工具与证据可用于吞吐账和舍入审计；任何「9/9、18/18 全通过」的下游结论应 request changes。状态：待独立复核。
