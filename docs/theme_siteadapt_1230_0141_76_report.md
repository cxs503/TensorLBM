DONE — Distributed fast-path failures return in 9.8s; dump parity 0.0, 30 tests pass

# Distributed SUBOFF fast-path failure propagation and dump roundtrip

## 0. 选定任务（CLAIMS 登记行原样）

```json
{"task_key":"theme-siteadapt-1230-0141-76","theme":"SITE_ADAPT","topic":"T04 / multi-node driver failure handling","title":"T04 多节点驱动失败处理：复现 worker 在首屏障前异常导致驱动无限等待，改为屏障 abort+错误回传，使无效 wfile 在 ≤20 s 内返回 rc=1 且 SRES 含 worker_errors","accept":"预注册 2 个失败探针（steps=1/0 无效 wfile）在 ≤20 s 内退出且 rc=1、SRES error/worker_errors 可定位 rank 与异常；1 个合法 L=4 单步对照 rc=0、finite=true 且数值与修复前逐位一致；新增 pytest≥8 通过；一键证据 JSON 记录修复前超时与修复后结果；全部新增/修改文件 site_gate=[]","scenario":"infra-for:suboff","serves":"pending-card: 多节点 SUBOFF 生产算例失败可观测性与墙上时间账；避免失败作业挂死并误记成功（不直接改变 C_T）","repo":"TensorLBM","mission":"m36444","ts":"2026-12-30T01:47:27.450424+00:00"}
```

## 1. 案例介绍

本单处理 `tensorlbm.suboff_fast_dist` 的节点驱动/worker 屏障协议。driver 与 worker 以四个屏障锁步；worker 在 setup 阶段失败时，原实现只把错误放入队列，driver 仍可能阻塞在首个屏障。与此同时，driver 模式接受 `--dump-final/--dump-w`，却没有创建对应共享内存，且 worker 使用 `torch.float32` 作为 NumPy dtype。

微算例参数如下；这是失败传播与数组落盘测试，不是 SUBOFF 阻力精度算例。

| 参数 | 值 |
|---|---:|
| L | 4 |
| shape | [8, 8, 24] |
| p_local | 1 |
| n_nodes | 1 |
| threads | 1 |
| steps（失败/正常对照） | 1 / 0 |
| init | uniform |

## 2. 方法

1. 修复前用不存在的 `wfile` 触发 worker setup 异常，并以 12 s 外部超时取证。
2. worker 异常时先把错误写入队列，再 abort 四个屏障；driver 捕获 `BrokenBarrierError`，回收 worker/共享内存/进程组，并返回带 `error` 与 `worker_errors` 的 SRES。
3. driver 创建 `ref`/`w` 共享内存，正常结束时参与最终发布屏障并把数组交给 CLI 保存。
4. 将 CPU 与分布式 worker 的 NumPy dtype 修正为 `np.float32`；零步运行的 `tmin` 记为 0，避免 SRES 出现非严格 JSON 的 `Infinity`。
5. 以 CPU 单进程快速路径为独立内部数值对照，比较末态场、几何权重和力史；所有探针由一键脚本复跑。

## 3. 计算结果

| 探针 | rc | 墙钟/s | 关键结果 |
|---|---:|---:|---|
| 修复前无效 wfile | -15 | 12.03 | timed_out=true，sres_present=false |
| 修复后无效 wfile，1 步 | 1 | 9.812 | `worker barrier aborted: FileNotFoundError: [Errno 2] No such file or directory: '<tmp><path>'` |
| 修复后无效 wfile，0 步 | 1 | 8.973 | `FileNotFoundError: [Errno 2] No such file or directory: '<tmp><path>'` |
| 合法 0 步，分布式 | 0 | 9.551 | finite=true，tmin=0.0 |
| 合法 1 步，分布式 dump | 0 | 9.935 | final=[19, 8, 8, 24]，w=[8, 8, 24] |
| 合法 1 步，CPU dump | 0 | 4.401 | 内部参考 |
| 合法 0 步，CPU dump | 0 | 4.540 | ms_min=0.0 |

数组与力史对照：

| 量 | 分布式 | CPU 参考 | 最大绝对差 | 相对误差 |
|---|---:|---:|---:|---:|
| final 数组 | sha256 `cb4d91f5d0d308f75609069ef8cc47efd17c6d03d39e7c0bf764dd42edc29722` | sha256 `cb4d91f5d0d308f75609069ef8cc47efd17c6d03d39e7c0bf764dd42edc29722` | 0.0e+00 | 0.0e+00 |
| w 数组 | sha256 `78a798dbc49228b04c5e166f02dafb47ab75c268958a49a45f1e1fe448c4f22a` | sha256 `78a798dbc49228b04c5e166f02dafb47ab75c268958a49a45f1e1fe448c4f22a` | 0.0e+00 | 0.0e+00 |
| fx_last | 1.4226028919219971 | 1.4226028919219971 | 0.0 | 0.0 |

> 注：数组 sha256 来自一键证据的 `checks.observed`；相对误差定义为 `maxabs(dist-cpu)/maxabs(cpu)`；本例差为 0，故相对误差为 0。
修复前合法对照 `fx_last=1.4226028919219971`，修复后 `fx_last=1.4226028919219971`，逐位相等=true。


## 4. 结果图说明

本单是后端失败传播/产物落盘修复，没有物理场云图或解析解曲线。结果采用上表与 `evidence.json` 中的原始探针记录呈现；未生成图片，避免把非物理量计时图误作场量证据。

## 5. 注意点与局限

- 修复前 12 s 超时是外部取证缰绳，不是性能基准；修复后墙钟包含 Python spawn 与 torch 导入，只用于证明“不再挂死”。
- 本次只实测 `n_nodes=1, p_local=1` 的 driver 模式；真实多节点 gloo 交换、fullnode 模式和 SIGKILL/节点失效不在本单验证范围。
- 零步 JSON 修复不改变正常步数路径；正常一步的力史与修复前逐位一致。
- 一次三文件合并 pytest 触发 120 s 命令上限（rc=-9，已出现 11 个通过点）；随后逐文件重跑，最终 30/30 通过。该 orchestration 超时不计作代码失败，也不隐瞒。
- 未做远端算力作业，未提出性能提升或 C_T 工程精度主张。

## 6. 误差判定与参考资格

- `final` 与 CPU 单进程快速路径：最大绝对差 0.0e+00，相对误差 0.0e+00，**是否 <3%：是**。
- `w` 与 CPU 单进程快速路径：最大绝对差 0.0e+00，相对误差 0.0e+00，**是否 <3%：是**。
- `fx_last` 与 CPU 单进程快速路径：绝对差 0.0，相对误差 0.0，**是否 <3%：是**。
- 参考资格：CPU 单进程快速路径是仓内内部数值参考，不是实验数据；以上“<3%”只说明本微算例的路径一致性，不代表 SUBOFF 工程 C_T 验收。工程验收留给独立复核。

## 7. 测试与命令

| 运行 | rc | pass | fail | skip | 时长/s |
|---|---:|---:|---:|---:|---:|
| `new_regression` | 0 | 10 | 0 | 0 | 46.60 |
| `existing_dist` | 0 | 6 | 0 | 0 | 84.75 |
| `existing_cpu` | 0 | 6 | 0 | 0 | 39.56 |
| `existing_dist_gemm` | 0 | 8 | 0 | 0 | 69.70 |
| **合计** | 0 | **30** | **0** | **0** | — |

一键证据命令：

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 tools/theme_siteadapt_1230_0141_76_dist_failure_evidence.py --check
```

退出码 0；evidence verdict=PASS，checks=18，passed=18。

## 8. 去重说明

- 已读 CLAIMS 最近 60 条、仓内近 30 条提交和未合并 PR；T04 既有工作覆盖作业申请形态、队列诊断、请求审计与两节点 smoke。
- `X111` 是调度诊断，`theme-siteadapt-1229-1651-07` 是请求/结果审计；本单增量是 worker setup 异常时的屏障中止、SRES 错误回传、dump 共享内存/保存链路及零步严格 JSON。
- 当前未合并 PR 列表仅 #4238（GEMM 计时合同），与本单无关。

## 9. 资源与自检

- 墙钟：约 1563 s（从 CLAIMS 登记到报告生成）。
- 工具调用数：平台未提供精确账，本席不虚构。
- 远端作业：0；核时：0。
- 修改/新增文件 `site_gate.scan_strict` 均为 `[]`。
- 完成度：容器微算例**已实测**；真实多节点**未做**；**待独立复核**。
