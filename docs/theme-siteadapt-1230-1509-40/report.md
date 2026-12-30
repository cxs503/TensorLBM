DONE — implementation complete, pending independent verification — T08 rejects 6/6 cached GEMM routes

# T08 GEMM 微基准输入状态见证修复

## ① 案例介绍

T08 CPU GEMM 微基准用于比较 FP64 与 BF16/FP32 累加路由。固定工作负载包含 3 个 FP64 形状 `(19,19,257)`、`(27,19,257)`、`(19,19,1024)` 和 3 个 BF16 形状 `(19,518,257)`、`(27,29,257)`、`(64,64,64)`，每个形状比较 3 个路由，共 18 行。

既有修复在每次 warmup/timed call 前把输出填为 NaN，能拒绝“返回成功但停止写输出”的路由，但不能拒绝“首次计算后缓存输出、后续调用忽略当前输入并复制缓存”的路由。后者会把真实 GEMM 工作变成内存复制，却仍被计为 GFLOP/s，污染 SUBOFF 生产快速路径选型。

本单服务 `infra-for:suboff` 的 pending-card 指标：SUBOFF 生产算例墙上时间与有效工程产出；移动“性能基准输入依赖性与输出新鲜度证据”指标。

## ② 方法

预注册决策、假设、阈值、控制变量、重复理由与停止规则见 `prereg.json`。故障注入覆盖 6 条路由：`torch_mm`、`small_k`、`sme_f64`、`torch_fp32_accum`、`torch_bf16`、`sme_bf16_fp32_accum`。缓存故障在首次可用性探测时计算并克隆输出，后续调用只复制缓存；合法控件每次重算当前输入。

修复为每次 warmup 和 timed call 预计算一个不同的输入状态及其参考输出：选择参考幅值最小的输出行和右操作数幅值最大的归约索引，将左操作数对应元素增加 `call_index + 1`；若相对分离度不足，则按预注册规则倍增扰动，直到相对分离度大于行容差的 10 倍。BF16 与 FP32 两种表示同步更新。参考计算全部发生在计时开始之前，输入激活与 NaN 输出填充均位于计时区间之外，并在所有退出路径恢复原输入。

## ③ 计算结果

| 指标 | 修复前 | 修复后 | 预注册门 |
|---|---:|---:|---:|
| 缓存输出故障注入 | 6 | 6 | 6 |
| 拒绝数 | 0 | 6 | 6 |
| 假接受数 | 6 | 0 | 0 |
| 合法控件接受数 | 6/6 | 6/6 | 6/6 |
| 合法控件每次调用不同输入数 | 1 | 5 | 5 |
| 缓存故障拒绝时不同输入数 | 1 | 2 | 2 |
| canonical 行数 | — | 18 | 18 |
| canonical 可用行 | — | 12 | — |
| canonical 数值门 | — | true | true |
| canonical 10 s 预算门 | — | true | true |

原始数据见 `before_final.json`、`after.json`、`canonical.json` 与程序生成的 `comparison.json`。canonical FP64 最大相对差为 `5.4486570600446575e-17`，BF16 最大相对差为 `0.002769489074125886`（0.276949%）。6 条不可用路由均显式记录原因，未伪装成可用性能数据。

测试证据：新增测试本地 `39 passed`，相关既有测试本地 `210 passed`；合并套件在远端作业 `cj17883`（8 核）上 `249 passed in 113.21s`，rc=0。原始输出见 `pytest.txt`，机读汇总见 `verdict.json`。

## ④ 结果图

本单不演化流场，因此没有场量云图或物理解曲线。进展报告使用由 `before_final.json` 与 `after.json` 生成的缓存故障前后计数图；仓内只保留可机读 JSON/TXT/MD 证据。

## ⑤ 注意点与局限

- 输入状态见证能拒绝简单的形状级缓存、首次结果回放和上一次结果回放；它不能证明路由对任意可能输入都执行了预期操作。
- 参考核在计时前预计算，避免参考核在 timed call 之间改变缓存状态；本单不把修复前后耗时差解释为性能变化。
- BF16 扰动会改变少量输入元素，但保持形状、线程、重复数和路由顺序不变；未做统计性能结论。
- 未运行全仓测试、原生 SME 硬件、真实无 LAPACK wheel 或异模型独立复核。
- 不可用路由的明确记录是当前容器能力事实，不代表对应内核失败。

## ⑥ 误差判定

与同环境 torch 参考相比，canonical FP64 最大相对差为 `5.4486570600446575e-17`，BF16 最大相对差为 `0.002769489074125886`。**是否 <3%：是**，但这只表示算子数值等价。没有 SUBOFF 实验或文献阻力参考，因此不对 `C_T` 或工程可用性作判定；工程 `C_T` 的 <3% 判定为**未判定（无合格参考）**。

## 对抗审计结论

- **高严重度、已确认**：旧运行器对 6/6 缓存输出故障注入假接受，证据为 `before_final.json`；每条合法控件在旧码中只观察到 1 个输入状态。
- **修复**：每次调用使用不同输入状态，参考预计算且在计时区外；修复后 6/6 缓存故障拒绝，6/6 合法控件接受且各观察到 5 个不同输入状态。
- **未运行检查**：全仓测试、原生 SME、真实无 LAPACK wheel、独立模型复核均标记为 not_run。
- **夸大声明**：未声称性能提升、物理精度提升或工程验收通过。
- **处置**：实现完成，待独立验证；工程验收留给异模型验证单。

## 复现

```bash
PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1509-40_t08_input_witness_probe.py --output docs/theme-siteadapt-1230-1509-40/after.json
PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1509-40_t08_input_witness_probe.py --check docs/theme-siteadapt-1230-1509-40/after.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py --out docs/theme-siteadapt-1230-1509-40/canonical.json --threads 1 --repeats 3 --warmup 1 --max-duration 30
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme-siteadapt-1230-1509-40_t08_input_witness.py
```
