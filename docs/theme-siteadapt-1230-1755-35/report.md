DONE — implementation complete, pending independent verification — T12 rejects 12/12 timed-output faults

## 选定具体任务（CLAIMS 登记行原样）

```json
{"task_key":"theme-siteadapt-1230-1755-35","theme":"SITE_ADAPT","topic":"T12-residual-timed-output-witness","title":"修复 T12 线程缩放基准的停写/缓存假性能漏洞：预声明 GEMM 与 D3Q19 step 共 12 类故障，旧基准全假接受，新增逐调用输入/输出见证后全部拒绝并保留 4 个合法控件","accept":"预声明 2 个 GEMM 形状×3 类故障 + 2 个 step 网格×3 类故障共 12 例；旧基准 12/12 假接受，修复后 12/12 fail-closed 且 4/4 合法控件接受；pytest>=20 passed；一键 --audit rc=0；0 远端作业；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","mission":"m36925","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 生产快速路径墙钟与有效性能证据——阻止 no-op/缓存碰撞、流式或 GEMM 内核产生虚假线程推荐，移动“性能基准逐调用写见证与可复现性”指标","ts":"2026-12-30T18:05:46.821474+00:00"}
```

## 1. 案例介绍

T12 线程缩放基准用于为 D3Q19 BGK 碰撞与周期流式步骤选择线程数。基准覆盖两个 GEMM 形状 `19×19×4096`、`19×19×65536` 和两个网格 `8³`、`32³`。修复前，基准只累计 `torch.mm`、`collide_bgk3d`、`stream3d` 的耗时，不检查返回值；因此内核停写、返回零值或复用缓存时仍能生成结构合法报告，污染 SUBOFF 生产快速路径的线程推荐与墙钟证据。

本单是基准证据完整性缺陷修复，不声称新的物理精度或性能提升。场景映射为 `infra-for:suboff`，服务指标为“性能基准逐调用写见证与可复现性”。

## 2. 方法

预声明故障目录：2 个 GEMM 形状 × 3 类故障（无返回、零返回、缓存返回）加 2 个 step 网格 × 3 类故障（碰撞恒等、流式恒等、流式缓存），共 12 例；合法控件为 4 个未修改负载。

- 修复前证据绑定到不可变源码 `f84a02f01`，SHA-256 `cbd129834d039c7b28024a4502faaf35c3b7a7d9c37abbcb01815f0d376130f7`。
- 修复后 GEMM 见证使用解析点积期望；step 见证使用独立 BGK 公式与 `stream3d_roll` 参考路径。
- 每次 warmup/timed call 在计时区外激活不同输入状态，计时后检查标量输出见证；任何无返回、错值或缓存返回都不能贡献计时样本。
- 输入激活与见证检查均在计时区外；原始输入在成功或异常退出后均恢复。
- 探针同时绑定基准与探针源码哈希，`--check` 对证据做 fail-closed 复核。

## 3. 计算结果

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 预声明故障数 | 12 | 12 |
| 假接受数 | 12 | 0 |
| 见证拒绝数 | 0 | 12 |
| 崩溃数 | 0 | 0 |
| 合法控件接受数 | 4/4 | 4/4 |

相关回归测试：`219 passed, 0 failed, 0 errors, 0 skipped`，退出码 `0`，耗时 `69.855s`。新增专项测试：`26 passed`，退出码 `0`。

容器微型端到端冒烟：线程 `[1, 2]`，重复 `2`，预热 `1`，4 个负载均产生 3 次调用见证，基准总耗时 `11.577s`。

## 4. 结果图

本单为后端基准证据完整性任务，没有物理场量或解析解曲线；结果图不适用。主要结果以 `audit.json` 的逐故障记录、`smoke.json` 的真实基准报告和 `pytest_related.json` 的机器可读测试账为证据，未绘制装饰性图片。

## 5. 注意点

- 见证是定向标量检查，不替代完整数值验证；独立参考路径本身若存在未覆盖缺陷，仍需独立验证单审计。
- 本单没有远端作业，不产生或承诺吞吐提升结论。
- 历史 T12 证据仍由原源码哈希绑定；本次只加固当前基准。
- 性能检查位于计时区外，避免把见证成本混入内核耗时。
- 涉及船舶工程的计算证据不替代依法需要的专业审查与签审。

## 6. 误差判定与参考资格

物理基准偏差：不适用（本单无物理参考值）。参考资格为预声明故障目录与不可变修复前源码；关键完整性指标为假接受 `12/12 → 0/12`、拒绝 `12/12`、合法控件 `4/4`。是否 `<3%`：不适用；本单采用精确计数门，未放宽任何阈值。

## 实际命令与退出码

- `PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1755-35_t12_output_witness_probe.py --audit --output docs/theme-siteadapt-1230-1755-35/audit.json` → 0
- `PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1755-35_t12_output_witness_probe.py --check docs/theme-siteadapt-1230-1755-35/audit.json` → 0
- `PYTHONPATH=$PWD/src pytest -q tests/test_theme-siteadapt-1230-1755-35_t12_output_witness.py tests/test_theme_siteadapt_t12_thread_scale.py tests/test_theme_siteadapt_1230_0314_16_t12_contract.py tests/test_theme_siteadapt_1230_0217_94_t12_budget.py tests/test_theme-siteadapt-1229-2102-00_t12_thread_effect_audit.py tests/test_theme-siteadapt-1229-1933-33_t12_report_audit.py --junitxml=docs/theme-siteadapt-1230-1755-35/pytest_related.xml` → 0，219 passed
- `PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_t12_thread_scale.py --threads 1 2 --repeats 2 --warmup 1 --out /tmp/theme-siteadapt-1230-1755-35_smoke.json` → 0
- 每个新增/修改文件执行 `site_gate.scan_strict` → `[]`

## 去重说明

查阅 `themes/CLAIMS.jsonl`、`git log -30` 与开放 PR 列表。已有 T12 工作包括报告合同审计（m36185）、有效线程/CPU 配额审计（m36252）、线程预算门审计（m36648）和 BLAS 绑定补充（m36852）；本单增量是首次针对 T12 基准逐调用停写/错值/缓存返回的故障注入与独立见证修复。

## 资源消耗

- 墙钟：约 12.4 分钟（CLAIMS 登记至报告生成）。
- 工具调用数：未自动计量（not_measured）。
- 远端作业：0；核数、waited_s、wall_s、rc 均不适用。
- 容器测试：相关回归 69.9s，专项测试 13.5s。

## 未完成项与完成度

- 完成度：已实测（容器微型故障注入与相关回归）；待独立复核。
- 未完成：远端大规模线程缩放复测、异模型独立工程验收。本单不宣称工程可用。
