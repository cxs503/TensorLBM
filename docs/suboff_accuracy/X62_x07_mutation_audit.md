# X62 — X07 吞吐账语义突变与归档可移植性审计

## 1 案例与背景

审计对象是 X07 的 9 条 SUBOFF 吞吐记录、18 条原始指针检查与唯一慢批 L=240 缩放组。本单不运行求解器，不产生阻力、定常性或硬件优劣结论。

## 2 方法

在临时副本中对 SP0 输入施加 24 个预声明单点/组合语义突变；X07 的“静默接受”定义为构建成功且算术/原始指针失败签名与基线完全一致。X62 使用已提交 SHA-256 清单、RFC 6901 指针解析、SP0↔报告字段绑定、原始指针重算、汇总重算与缩放重算。另以无 `.git` 的源码归档分别运行 X07 与 X62。

## 3 结果

- X07 基线：8/9 算术通过，17/18 原始指针通过；已知失败保留。
- X07 静默接受：**18/24**；检出 6/24。
- X62 拒绝：**24/24**。
- 无 `.git` 归档：X07 `--check` rc=1；X62 `check` rc=0。
- 预声明门全部满足：**True**。

| 突变 | 类别 | X07 静默接受 | X62 拒绝 | X62 首个证据 |
|---|---|---:|---:|---|
| source_b1 | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_b0 | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_fast1 | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_ad | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_gpu120 | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_gpu90 | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_tournament | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| source_slow_both | source | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| basis_b1 | basis | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| basis_fast1 | basis | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| basis_gpu120 | basis | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| basis_gpu90 | basis | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| procs_b1 | procs | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| procs_b0 | procs | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| batch_b1 | batch | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| batch_b0 | batch | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| cells_b1 | cells_total | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| config_fast1 | configuration | True | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| steps_slow2 | steps | False | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| wall_b1 | wall_s | False | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| sps_b1 | s_per_step | False | True | input hash mismatch: docs/suboff_accuracy/SP0_analysis.json |
| procs_fast1 | procs | False | True | X07 build failed before X62 check |
| batch_fast1 | batch | False | True | X07 build failed before X62 check |
| L_gpu90 | L | False | True | X07 build failed before X62 check |

## 4 误差判定

本单没有 C_T 实验基准，因此“是否 <3%”不适用。审计判据为：X07 静默接受数 ≥12、X62 拒绝数 =24、归档中 X07 失败且 X62 通过；实测结果见上。

## 5 注意点与适用范围

- X07 的原始指针检查能发现数值字段变化，但 source、basis、procs、batch、cells_total 与部分 configuration 变化可不增加失败签名。
- X07 的 `source_commit` 依赖 Git 元数据；无 `.git` 归档中变为 null，导致 `--check` 非零。
- X62 的哈希清单是信任锚；若数据与清单被协同重写，必须由独立复核重新建立基线。
- 纯静态审计无场量云图；本报告不附图像，因为没有求解器场数据。

## 6 处置

X07 作为只读吞吐账可 approve with notes；若被下游当作 fail-closed 证据门，应 request changes。X62 门与证据待独立复核。
