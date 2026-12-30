DONE — implementation complete, pending independent verification — wall-pressure fallback 8/8, max rel 3.30e-16

## 选定任务（CLAIMS 登记行；仓内文件按脱敏规则省略 mission 字段）

```json
{"task_key":"theme-siteadapt-1230-1233-73","theme":"SITE_ADAPT","topic":"T06/T13-supplement (wall-pressure no-LAPACK runtime)","title":"修复壁面压力梯度诊断在无 LAPACK 轮子上直接依赖 eigvalsh/solve 的运行时缺陷：新增纯 torch 3×3 对称特征值与 SPD 求解回退，禁用 LAPACK 后 8/8 采样用例与参考最大相对差≤1e-10，pytest≥12","accept":"修复前禁用 torch.linalg.eigvalsh/solve 后 4/4 压力梯度采样用例抛 RuntimeError；修复后 8/8 用例有限且 valid 掩码与 LAPACK 参考一致，vector/magnitude 最大相对差≤1e-10；100 个固定种子 SPD 3×3 矩阵特征值与解最大相对差≤1e-12；4/4 秩亏邻域仍 fail-closed；新增 pytest≥12 通过；一键证据 JSON 可 --check；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 壁面模型压力梯度诊断与 C_T 证据链——消除无 LAPACK 轮子上 eigvalsh/solve 运行时失败，保证壁面压力梯度有效样本判定与切向梯度可复算，不把环境兼容性失败混入阻力误差归因","ts":"2026-12-30T12:36:37.555825+00:00"}
```

## ① 案例介绍

壁面压力梯度诊断在 SUBOFF 壁面模型证据链中用于量化和过滤壁面切向压力梯度。原实现直接调用 `torch.linalg.eigvalsh` 与 `torch.linalg.solve`；在缺少 LAPACK 的轮子上会在运行时失败。本单不改变物理模型，只修复该诊断路径的轮子兼容性，防止环境失败被误归因为网格、壁面模型或阻力误差。

| 项目 | 设置 |
|---|---|
| 采样算例 | 8 个合成壁面诊断算例，FP64 |
| 直接数值对照 | 100 个固定种子 SPD 3×3 矩阵与 100 个 RHS |
| 随机种子 | 20261230 |
| 原路径复现 | 4 个非空采样算例，禁用 LAPACK |
| 回退算法 | 3×3 对称矩阵循环 Jacobi；SPD 3×3 Cholesky |
| 采样误差门 | 最大相对差 ≤ 1e-10 |
| 矩阵误差门 | 最大相对差/绝对差 ≤ 1e-12 |

## ② 怎么做

1. 在禁用 `torch.linalg.eigvalsh` / `torch.linalg.solve` 的子进程中复现旧路径 4/4 运行时失败。
2. 为 3×3 对称矩阵增加仅使用基本张量运算的 Jacobi 特征值回退；为 SPD 3×3 系统增加纯 torch Cholesky 求解回退。
3. 保留原有分块策略：LAPACK 可用时走原路径，不可用时逐块回退。
4. 用 8 个采样算例对照有效样本掩码、切向向量与幅值；用 100 个 SPD 矩阵对照特征值、解、残差和分块路径。
5. 新增 22 项回归测试，并运行既有壁面压力梯度与壁面模型相关测试。

## ③ 计算结果

旧路径在禁用 LAPACK 后 **4/4** 个非空算例抛 `RuntimeError`。新回退路径 8/8 算例有限、有效掩码与 LAPACK 对照一致，采样最大相对差 **3.299e-16**。

| 算例 | 请求节点 | 参考有效 | 回退有效 | 掩码一致 | vector 最大相对差 | magnitude 最大相对差 |
|---|---:|---:|---:|---|---:|---:|
| linear_fluid_fit | 25 | 25 | 25 | True | 2.220e-16 | 3.299e-16 |
| periodic_thin_axis | 15 | 15 | 15 | True | 5.551e-17 | 0.000e+00 |
| rank_deficient_neighbourhood | 1 | 0 | 0 | True | 0.000e+00 | 0.000e+00 |
| empty_active_set | 0 | 0 | 0 | True | 0.000e+00 | 0.000e+00 |
| nonfinite_neighbour_fail_closed | 25 | 21 | 21 | True | 2.220e-16 | 3.299e-16 |
| zero_normal_fail_closed | 25 | 0 | 0 | True | 0.000e+00 | 0.000e+00 |
| two_wall_planes | 72 | 72 | 72 | True | 2.523e-16 | 2.521e-16 |
| polynomial_wall_fit | 42 | 42 | 42 | True | 2.028e-16 | 2.041e-16 |

| 直接矩阵指标 | 原样数值 |
|---|---:|
| 特征值最大绝对差 | 7.105e-15 |
| 特征值最大相对差 | 1.618e-14 |
| 解最大绝对差 | 9.237e-14 |
| 解最大相对差 | 4.282e-14 |
| 解残差最大绝对差 | 1.998e-14 |
| 分块特征值最大绝对差 | 7.105e-15 |
| 分块解最大绝对差 | 9.237e-14 |

机器可读原始证据：`docs/theme-siteadapt-1230-1233-73/evidence.json`。

## ④ 结果图

本单是后端数值兼容性修复，不产生物理场云图。平台报告嵌入一张误差对照图：8 个采样算例的 vector/magnitude 最大相对差与 100 个 SPD 矩阵的特征值/解最大相对差，阈值线按预注册误差门绘制。图由 `evidence.json` 程序化生成，不手抄数字。

## ⑤ 注意点

- 回退仅覆盖 3×3 对称特征值与 SPD 3×3 求解；其它形状仍由 LAPACK 路径负责。
- 未做性能主张，未申请远端作业；容器测试只覆盖数值合同与微型采样。
- 秩亏、空活跃集、非有限压力和零法向用例保持 fail-closed。
- 本单不评估 SUBOFF 主锚 `C_T`，也不替代船舶工程专业审查与签审。

## ⑥ 误差判定

参考资格：同宿主、同 dtype 的 `torch.linalg` 控制路径；它是数值控制而非实验参考。采样最大相对差 3.299e-16，矩阵特征值/解最大相对差分别为 1.618e-14 / 4.282e-14，均 **<3%**。该结论只说明回退路径与 LAPACK 控制路径的数值一致性，不说明工程场景已达标；工程验收留给独立验证单。

## 实际命令与退出码

- `PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1233_73_wall_pressure_no_lapack.py --output docs/theme-siteadapt-1230-1233-73/evidence.json` → 0
- `PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1233_73_wall_pressure_no_lapack.py --check docs/theme-siteadapt-1230-1233-73/evidence.json` → 0
- `PYTHONPATH=src pytest -q tests/test_theme_siteadapt_1230_1233_73_wall_pressure_no_lapack.py` → 0，22 passed
- `PYTHONPATH=src pytest -q tests/test_wall_pressure_gradient.py tests/test_wall_pressure_gradient_chunking.py` → 0，9 passed, 1 skipped
- `PYTHONPATH=src pytest -q tests/test_pressure_gradient_wall_model.py tests/test_wall_pressure_gradient_filter.py` → 0，14 passed
- `git diff --check` → 0
- 四个新增/修改文本文件 `site_gate.scan_strict` → 均为 `[]`

## 去重说明

查询了 `CLAIMS.jsonl` 中 SITE_ADAPT/T06/T13、wall pressure、eigvalsh、wall model 关键词；查询仓内近 30 条提交与目标文件历史；查询 GitHub 未合并 PR（仅 #4373、#4329，均无关）。最近既有工作覆盖无 LAPACK 的 MRT/矩矩阵逆、秩、Zou/He 投影器与 conservative GEMM，但没有覆盖壁面压力梯度的 `eigvalsh`/`solve` 运行时路径。本单增量是该诊断路径的纯 torch 回退与回归证据。

## 资源消耗与完成度

- 墙钟：约 5 分钟；工具调用：约 50 次。
- 远端作业：无；核时：0。
- 完成度：**已实测**（容器内数值回归与微型采样）；**待独立复核**。
- 未完成：远端轮子实机验证、独立异模型验收、SUBOFF 物理算例复跑；均不在本单容器预算内，也未据此宣称工程可用。
