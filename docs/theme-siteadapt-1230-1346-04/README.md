# T08 GEMM per-call write witness

**DONE — implementation complete, pending independent verification — T08 rejects 18/18 no-write GEMM routes**

## ① 案例介绍

T08 CPU GEMM 微基准用于比较 FP64 与 BF16/FP32 累加路由。固定工作负载包含 3 个 FP64 形状 `(19,19,257)`、`(27,19,257)`、`(19,19,1024)` 和 3 个 BF16 形状 `(19,518,257)`、`(27,29,257)`、`(64,64,64)`，每个形状比较 3 个路由，共 18 行。原实现只在 availability probe 后检查一次输出，后续 warmup/timed call 仅检查布尔返回值；返回 `True` 但停止写输出的路由会产生虚假 GFLOP/s。

本单服务 `infra-for:suboff` 的 pending-card 指标：SUBOFF 生产算例墙上时间与有效工程产出。目标是阻止 no-write 路由进入生产快速路径选型，不声称任何物理精度或性能提升。

## ② 方法

预注册决策、假设、阈值、控制变量、重复理由与停止规则见 `prereg.json`。故障注入覆盖 6 个路由族 × 3 个停止位置（warmup、第 1/2 个 timed call），共 18 例；另设 6 个持续正确写入的合法控件。探针只用于验证运行器契约，不是性能测量。

修复在每次 warmup/timed call 前将输出填为 NaN，调用后使用该行既有 FP64/BF16 容差与参考结果比较；NaN 哨兵和比较都在计时区间外。这样既拒绝 no-write，也不收紧原有数值容差。

## ③ 计算结果

| 指标 | 修复前 | 修复后 | 预注册门 |
|---|---:|---:|---:|
| no-write 故障注入 | 18 | 18 | 18 |
| 拒绝数 | 0 | 18 | 18 |
| 假接受数 | 18 | 0 | 0 |
| 合法控件接受数 | 6/6 | 6/6 | 6/6 |
| canonical 行数 | 18 | 18 | 18 |
| canonical 数值门 | True | True | true |
| 稳定数值字段差异 | — | 0 | 0 |

原始数据见 `before.json`、`after.json`、`canonical_before.json`、`canonical_after.json` 与 `comparison.json`。测试证据见 `pytest_summary.json`：245 passed，0 failed，0 skipped，退出码 0；远端 CPU 运行器的新增测试摘要见 `pytest_remote_summary.json`：32 passed，退出码 0。

## ④ 结果图

本单是运行器证据契约修复，不演化流场，因此没有场量云图或物理解曲线。进展报告使用由 JSON 生成的故障注入前后计数图；仓内只保留可机读 JSON/TXT/MD 证据。

## ⑤ 注意点与局限

- NaN 哨兵证明每次调用都重写输出；它不能证明路由没有返回预先缓存的正确结果。
- 哨兵填充位于计时区间外，但仍可能改变缓存状态，因此本单不把修复前后耗时差解释为性能变化。
- 故障注入中的 SME 路由使用确定性正确写入器，仅验证运行器行为，不代表原生 SME 内核可用或性能。
- 未运行全仓测试、原生 SME 硬件、真实无 LAPACK wheel 或异模型独立复核。
- 一次远端移植性试跑暴露了既有测试对路由可用数量的环境假设；最终本地相关套件通过。新测试已改为只断言容差与数值门，不绑定特定 BLAS 的末位误差。

## ⑥ 误差判定

与同环境 torch 参考相比，canonical FP64 最大相对差为 `5.4486570600446575e-17`，BF16 最大相对差为 `0.002769489074125886`（0.276949%）。**是否 <3%：是**，但这只表示算子数值等价；没有 SUBOFF 实验或文献阻力参考，因此不对 `C_T` 或工程可用性作判定。

## 对抗审计结论

- **高严重度、已确认**：旧运行器对 18/18 no-write 故障注入假接受，证据为 `before.json`；复现命令见 `commands.txt`。
- **修复**：每次调用前 NaN 哨兵 + 既有容差复核；修复后 18/18 拒绝，合法控件 6/6 接受。
- **未运行检查**：全仓测试、原生 SME、真实无 LAPACK wheel、独立模型复核均标记为 not_run。
- **夸大声明**：未声称性能提升、物理精度提升或工程验收通过。
- **处置**：实现完成，待独立验证；工程验收留给异模型验证单。

## 复现

```bash
PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1346-04_t08_write_witness_probe.py --output docs/theme-siteadapt-1230-1346-04/after.json
PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1346-04_t08_write_witness_probe.py --check docs/theme-siteadapt-1230-1346-04/after.json
PYTHONPATH=$PWD/src pytest -q tests/test_theme-siteadapt-1230-1346-04_t08_write_witness.py
```
