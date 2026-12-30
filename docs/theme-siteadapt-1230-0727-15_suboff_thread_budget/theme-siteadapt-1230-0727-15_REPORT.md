DONE — SUBOFF fast-CPU rejects 8/8 oversubscribed thread configs before allocation

## 1. 选定的具体任务（CLAIMS 登记行逐字复制）

```json
{"task_key":"theme-siteadapt-1230-0727-15","theme":"SITE_ADAPT","topic":"T12-supplement (production SUBOFF thread-budget fail-closed)","title":"修复 SUBOFF fast CPU 线程预算失控：在受限 affinity 下复现 threads>allowed 的假成功，改为 worker/共享内存启动前 fail-closed 并记录每秩线程预算","accept":"预注册 8/8 越界配置（affinity=2, P=1/2/3, threads=allowed+1）在修复前均进入 worker 并返回 threads>cpus；修复后 8/8 在共享内存和 worker 启动前抛 ValueError；合法 threads=1/2 与 auto P=2 的 fx 相对基线≤1e-12 且有限；SRES 新增 requested/allowed/effective 线程预算；pytest≥12 通过；一键证据 JSON 可 --check；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","mission":"m36591","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 生产算例墙上时间与有效效率账——阻止线程超订阅和静默 NUMA/affinity 回退造成节点机时浪费，使线程预算进入 SRES 证据","ts":"2026-12-30T07:30:22.669630+00:00"}
```

登记更正（保留原 8 个探针与全部数值判据）：

```json
{"task_key":"theme-siteadapt-1230-0727-15","theme":"SITE_ADAPT","topic":"T12-supplement (production SUBOFF thread-budget fail-closed) — registration correction","title":"登记更正：修复前 8 个越界探针实测为 6/8 进入 worker 并返回 SRES、2/8 在 10 s 墙钟门超时；其中 6/8 按 ranks×threads>affinity 均为总线程超订阅","accept":"保留原 8 个越界配置与全部数值判据；修复后 8/8 在共享内存和 worker 启动前抛 ValueError；合法 threads=1/2 与 auto P=2 的 fx 相对修复前基线≤1e-12 且有限；SRES 新增 requested/allowed/effective 线程预算；pytest≥12 通过；一键证据 JSON 可 --check；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","mission":"m36591","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 生产算例墙上时间与有效效率账——阻止线程超订阅和静默 NUMA/affinity 回退造成节点机时浪费，使线程预算进入 SRES 证据","ts":"2026-12-30T07:33:00.545864+00:00"}
```

## 2. 案例介绍与验收边界

本单是 `infra-for:suboff` 的线程预算基础设施修复，不直接计算 SUBOFF 阻力。微型复现使用 `L=4`，网格 `8×8×24`（1536 格），D3Q19、FP32、均匀初场、1 步、0 预热；父进程用通用 `taskset` 将每个求解器子进程限制到 2 个 CPU。8 个预声明越界配置覆盖 `P=1/2/3`、`pin=none/numa` 与显式线程数；4 个合法配置作为数值对照。工程指标是「生产算例墙上时间与有效效率账」：越界线程预算必须在共享内存和 worker 启动前失败，合法配置不得改变 fx。

## 3. 方法与流程

1. 修复前运行 12 个真实微型求解器探针，保存原始 SRES/超时记录。
2. 在 `run_suboff_fast` 中增加 `_resolve_thread_budget`：所有 rank 均有 NUMA 节点时取节点 CPU 数最小值；否则按当前 affinity 的 `affinity//P` 分配；显式线程数超过每秩预算或 `P>affinity` 时抛 `ValueError`。
3. 线程预算解析移到共享内存分配和 `multiprocessing.get_context("spawn")` 之前；合法 SRES 新增 `thread_budget`（requested/allowed/effective/affinity/ranks/placement/total）。
4. 修复后用同一探针复跑，并与修复前同配置 fx 比较；证据门复核 source commit、汇总计数、合法线程预算与 fx 漂移。

## 4. 计算结果

### 4.1 越界配置

| case | P | requested threads | pin | 修复前 | 修复后 |
|---|---:|---:|---|---|---|
| `p1_none_t3` | 1 | 3 | none | accepted; oversubscribed | ValueError before allocation |
| `p1_numa_t3` | 1 | 3 | numa | accepted; oversubscribed | ValueError before allocation |
| `p2_none_t2` | 2 | 2 | none | accepted; oversubscribed | ValueError before allocation |
| `p2_numa_t2` | 2 | 2 | numa | accepted; oversubscribed | ValueError before allocation |
| `p3_none_t1` | 3 | 1 | none | timeout (not a false success) | ValueError before allocation |
| `p3_numa_t1` | 3 | 1 | numa | timeout (not a false success) | ValueError before allocation |
| `p1_none_t4` | 1 | 4 | none | accepted; oversubscribed | ValueError before allocation |
| `p2_none_t3` | 2 | 3 | none | accepted; oversubscribed | ValueError before allocation |

修复前汇总：`6/8` 进入 worker 并返回 SRES，`6/8` 按 `P × threads > affinity` 为总线程超订阅，`2/8` 在 10 s 墙钟门超时（未计为假成功）。修复后：`8/8` 以 `ValueError` 拒绝，`0/8` 被接受。

### 4.2 合法数值对照

| case | P | requested | effective | allowed/rank | fx 相对修复前 | finite |
|---|---:|---:|---:|---:|---:|---|
| `p1_none_t1` | 1 | 1 | [1] | 2 | 0.0e+00 | True |
| `p1_none_t2` | 1 | 2 | [2] | 2 | 0.0e+00 | True |
| `p2_none_t1` | 2 | 1 | [1] | 1 | 0.0e+00 | True |
| `p2_none_auto` | 2 | 0 | [1] | 1 | 0.0e+00 | True |

合法配置 `4/4` 接受且有限，最大 fx 相对漂移 `0.0e+00`。这里没有物理解析解；对照是修复前同配置真实运行，不是自拟参考。

## 5. 测试证据与命令

| 命令 | 退出码 | 结果 |
|---|---:|---|
| `python3 tools/theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py --output ...pre_fix.json` | 0 | 修复前 12 探针原始证据 |
| `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_suboff_fast_cpu.py tests/test_theme-siteadapt-1230-0727-15_suboff_thread_budget.py` | 0 | `30 passed, 1 warning` |
| `python3 tools/theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py --compare-to ...pre_fix.json --output ...post_fix.json` | 0 | 修复后 12 探针 |
| `python3 tools/theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py --check ...post_fix.json` | 0 | `errors=[]` |
| 每个新增/修改文件执行 `site_gate.scan_strict` | 0 | 全部 `[]` |

pytest 覆盖 8 个越界预算、6 个合法预算策略、3 个「分配/worker 启动前拒绝」、真实证据门正反例与 5 类证据变异。完整输出见 `theme-siteadapt-1230-0727-15_pytest.txt`。

## 6. 结果图说明

本单是后端资源预算修复，没有 PDE 场量，因此不提供场量云图。API 进展报告另附一张通用柱状图，对比修复前后越界配置接受数与合法配置有限数；图不参与数值裁决，原始数字全部来自 `post_fix.json`。

## 7. 误差判定与限制

- 关键量 vs 基准：合法 fx 相对修复前同配置基线最大误差 `0.0e+00`，显式回答「是否 <3%」：**是**。
- 越界拒绝是二值合同：修复后 `8/8`，不涉及百分比物理误差。
- 本单不是 SUBOFF 工程精度验证：仅 `L=4`、1 步微型冒烟，不能推出生产 `C_T` 偏差、加速比或节点有效效率。
- 未修改 `suboff_fast_dist`；多节点、真实 NUMA 多节点拓扑、生产网格与性能回归均未运行。
- 线程记录 `threads` 是每秩线程数的去重集合；审计用保守的 `P × max(threads)` 估计总预算。
- 结论口径：偏差 + 参考资格说明；**待独立复核**，执行者不自批工程可用。

## 8. 去重说明

已读 `CLAIMS.jsonl` 最近 60 条、T12 相关登记与登记更正；现有 T12 工作覆盖微基准线程伸缩、墙钟截止、输入/证据合同，未覆盖生产 `suboff_fast_cpu` 的 affinity 线程预算。已查仓内最近 30 条提交、`tests/test_suboff_fast_cpu.py`、`tests/test_suboff_fast_dist.py`、`src/tensorlbm/suboff_fast_cpu.py` 与 `bench_pinning.py`。GitHub open PR 仅见一个 SUBOFF 证据治理 PR，与本单不重复。本单增量是生产路径的启动前 fail-closed 与 SRES 线程预算证据。

## 9. 资源消耗

- 墙钟约 8–10 分钟；工具调用约 45 次。
- 远端作业：无；核数/waited_s/wall_s/rc：不适用。
- GPU：无；仅容器内微型冒烟。
- 证据文件均 ≤5 MB，新增/修改文件已逐个通过严格站点信息扫描。

## 10. 未完成项

- 生产网格与多节点性能回归未做；本单不声明性能提升。
- 分布式 fast path 的同类线程预算治理未做。
- 工程验收留给异模型独立验证单。
