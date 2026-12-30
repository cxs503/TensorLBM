# DONE — no-LAPACK Zou/He runtime failures drop from 12/12 to 0/12

## 选定任务（CLAIMS 登记行原文）

```json
{"task_key":"theme-siteadapt-1230-1126-41","theme":"SITE_ADAPT","topic":"T06-supplement (runtime no-LAPACK hole in Zou/He 3D boundary closure)","title":"修复 Zou/He 3D 边界面投影器运行时直调 NumPy LAPACK 的缺陷：D3Q19/D3Q27 东西面在禁用 LAPACK 后保持数值等价并补对抗回归","accept":"修复前 D3Q19/D3Q27 共 4 个唯一面规格在禁用 torch/numpy inv 与 det 时 4/4 抛 RuntimeError；修复后 4/4 有限输出且与 LAPACK 参考 max_abs<=1e-15，8/8 公共边界调用质量/动量残差<=1e-12；新增 pytest>=12 通过；一键 --check 可复跑；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","mission":"m36721","scenario":"infra-for:suboff","serves":"pending-card + 工程指标: SUBOFF 生产链无 LAPACK 轮子的边界运行时兼容性——消除 Zou/He 3D 面投影器的 LAPACK 运行时失败，保护 C_T 证据链并减少轮子适配返工","ts":"2026-12-30T11:34:20.489370+00:00"}
```

## ① 案例介绍

Zou/He 3D 边界在首次构造 D3Q19/D3Q27 东西面规格时，需要计算最小范数切向动量投影器 `B = A^T (A A^T)^-1`。原实现直接调用 `numpy.linalg.det` 与 `numpy.linalg.inv`：无 LAPACK 的轮子可以导入模块，但真实边界运行会失败。本单修复这一运行时兼容性缺口；不改变边界格式、物理模型或既有测试断言。

几何与参数：D3Q19/D3Q27，`float64`，确定性非平衡正群体场 `(Q,2,5,7)`；入口/出口各有速度与压力驱动，共 8 个公共调用。

## ② 方法

1. 用正常 LAPACK 路径生成 4 个唯一面规格和 8 个公共调用的参考输出。
2. 在隔离上下文内将 `torch.linalg.inv`、`numpy.linalg.inv`、`numpy.linalg.det` 替换为抛 `RuntimeError` 的探针，清空面规格缓存后执行同一路径。
3. 修复将投影器求逆改为 `tensorlbm.linalg_safe.inverse_f64`：先尝试可用后端，再用纯 Torch 消元回退，并以双侧均衡残差验证；奇异闭包仍 fail-closed。
4. 比较投影器、完整群体输出和质量/动量矩；证据 JSON 绑定源码 SHA-256，`--check` 复核阈值与摘要。

## ③ 计算结果

| 指标 | 修复前 | 修复后 | 验收门 |
|---|---:|---:|---:|
| 唯一面规格运行时失败 | 4/4 | 0/4 | 0/4 |
| 公共边界调用运行时失败 | 8/8 | 0/8 | 0/8 |
| 投影器最大绝对差 | — | 0.0e+00 | ≤1e-15 |
| 群体输出最大绝对差 | — | 0.0e+00 | ≤1e-15 |
| 质量/动量矩最大绝对差 | — | 0.0e+00 | ≤1e-12 |

原始数值分别见 `before.json` 与 `after.json`；所有摘要均由脚本生成，无手抄。

## ④ 结果图

![before/after runtime failures and numerical differences](comparison.png)

本单是后端兼容性修复，不演化流场，因此没有场量云图；图中比较的是同一确定性边界算例在 LAPACK 可用/禁用两种路径下的失败数与数值差。

## ⑤ 注意点

- 探针模拟的是“LAPACK 入口不可用”，不等同于在真实无 LAPACK wheel 上验收；后者未运行。
- 原失败发生在首次惰性构建面规格时，模块导入 smoke 无法覆盖，说明运行时路径必须单独验证。
- `inverse_f64` 会尝试两个 LAPACK 入口后回退；探针记录每个面规格各调用一次 Torch/NumPy inv，且 `numpy_det` 调用为 0。
- 未修改既有测试断言；新增测试只约束新修复路径与证据门。

## ⑥ 误差判定与适用范围

与正常 LAPACK 参考相比，投影器、群体输出、质量/动量矩的最大绝对差均为 `0.0e+00` / `0.0e+00` / `0.0e+00`，相对偏差为 0%，**是否 <3%：是**。本单没有实验或文献阻力参考，因此不声称 SUBOFF `C_T` 物理精度或工程可用性；只证明该边界投影器在模拟无 LAPACK 环境下与参考路径数值等价。

## 实际命令与退出码

```text
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1230_1126_41_zou_he_no_lapack.py --phase before --output docs/theme_siteadapt_1230_1126_41/before.json   # rc=0（预期失败被复现）
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1230_1126_41_zou_he_no_lapack.py --phase after --output docs/theme_siteadapt_1230_1126_41/after.json     # rc=0
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1230_1126_41_zou_he_no_lapack.py --check docs/theme_siteadapt_1230_1126_41/after.json                       # rc=0
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1230_1126_41_zou_he_no_lapack.py                                                       # 17 passed, rc=0
PYTHONPATH=$PWD/src pytest -q tests/test_zou_he_3d_inlet_outlet.py                                                                               # 20 passed, rc=0
PYTHONPATH=$PWD/src pytest -q tests/test_boundaries3d_moving_lid.py tests/test_zou_he_channel3d_ladder_gate.py                                  # 10 passed, 2 skipped, rc=0
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py tests/test_theme_siteadapt_1230_1003_05_inverse_scale.py    # 30 passed, rc=0
```

## 去重说明

已读 CLAIMS 最近 60 条并检索 `Zou`/`LAPACK`/`boundary`；已查 TensorLBM 近 30 条提交、目标文件历史与 GitHub open PR 前 30。现有 T07 混合精度、T06 逆矩阵/秩/GEMM 缓存修复均不覆盖 Zou/He 面投影器。本单增量是运行时边界路径的 LAPACK 解耦与 12 臂回归证据。

## 资源消耗

墙钟约 10 分钟；工具调用约 40 次；远端作业 0；GPU 0。未使用重计算车道。

## 未完成项与独立性限制

未跑全仓测试、真实无 LAPACK wheel、远端 CPU 或 GPU；未做异模型独立复核。执行者不自批工程验收，结论为：**已实测，待独立复核**。
