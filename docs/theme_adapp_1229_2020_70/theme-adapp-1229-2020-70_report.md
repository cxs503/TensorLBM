# theme-adapp-1229-2020-70 — hard-mask fail-closed contract for the differentiable GEMM step

## 1. 案例介绍

本单研究 `tensorlbm.gemm_step.differentiable_step_gemm` 的硬固体掩码合同。该函数面向 D3Q19 可微 LBM 步，`mask` 在文档中定义为布尔硬固体几何；非法几何必须在进入碰撞、流场和软固体算子前失败闭合，而不能被解释成软权重或被静默忽略。

微型算例为 `4×4×4` 网格、19 个 population、FP64；实心块为 `[1:3, 1:3, 1:3]`，状态由平衡场加固定种子扰动构成。对照配置为 BGK split、BGK packed、MRT split、cumulant split。

## 2. 方法、流程与预声明判据

- 决策：是否接受当前“任意可转 dtype 的 mask”实现；备选方案为保持现状或增加只读元数据校验。选择后者，因为它不改变合法布尔掩码的数值路径。
- 假设：非法 `mask` 会在 `band_plan` 的 `s.detach() > 0` 判定中被误当作空几何，或通过广播/延迟设备错误改变求解语义。
- 基线/对照：同一脚本在修复前检出上运行得到 `baseline`，在修复后得到 `fixed`；合法路径以“布尔 mask”与“等价 fluid weight”作同代码路径对照。
- 指标：18 类非法 mask × 3 种碰撞算子；4 种合法配置 × 2 步位级一致性；tau 梯度与固定随机方向 weight 梯度的中心差分相对误差。
- 预声明阈值：非法 mask 必须全部以包含 `mask` 的 `ValueError` 拒绝；合法路径必须 `torch.equal`；AD/FD 相对误差 ≤ `1e-6`；中心差分步长 `1e-5`。
- 变量与混杂：固定状态、mask、探针、方向、种子、dtype 与设备；只改变 mask 合法性和碰撞配置。weight 方向使用固定归一化随机场，避免把标量 loss 差分误当成逐细胞梯度场。
- 重复与样本：每个非法组合执行一次；合法前向执行两步；梯度每个配置执行一次 AD 和一次中心差分。该规模用于合同回归，不用于统计性能结论。
- 环境：CPU、FP64；记录 Python 与 torch 版本到 JSON。未使用远端 CPU/GPU。
- 分析：JSON 汇总由原始行程序化重算；Markdown 表格从 JSON 注入；证据校验器不信任 `passed`/summary 字段。
- 安全与资源：仅微型冒烟；无下载、无远端作业、无生产服务访问。

实际命令：

```text
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2020_70_hard_mask_contract.py --mode baseline --output-dir docs/theme_adapp_1229_2020_70
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2020_70_hard_mask_contract.py --mode fixed --output-dir docs/theme_adapp_1229_2020_70
PYTHONPATH=$PWD/src pytest -q tests/test_theme_adapp_1229_2020_70_hard_mask_contract.py tests/test_gemm_step.py tests/test_differentiable_step_equivalence.py tests/test_theme_adapp_1229_1825_76_tau_validation.py tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py
```

## 3. 计算结果

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 非法 mask 组合 | 54 | 54 |
| 被拒绝 | 15 | 54 |
| 被静默接受 | 39 | 0 |
| 合同错误 | 0 | 54 |
| 合法 mask 位级对照通过 | 4/4 | 4/4 |
| 最大 AD/FD 相对误差 | 4.8634917266853894e-08 | 4.8634917266853894e-08 |

合法前向对照：

| Collision | Form | Steps | Bitwise equal | Max abs |
|---|---|---:|---:|---:|
| bgk | split | 2 | True | 0 |
| bgk | packed | 2 | True | 0 |
| mrt | split | 2 | True | 0 |
| cumulant | split | 2 | True | 0 |

梯度对照：

| Collision | Form | tau rel | weight directional rel |
|---|---|---:|---:|
| bgk | split | 4.8634917266853894e-08 | 1.4574897096049638e-09 |
| bgk | packed | 4.8632099362410375e-08 | 3.5990082794755937e-09 |
| mrt | split | 3.3239612783853796e-10 | 3.9976787831372629e-09 |
| cumulant | split | 9.573227665506832e-10 | 9.1180565569310845e-10 |

## 4. 结果图

本单是求解器输入合同与梯度正确性测试，不是物理场基准，因此不提交场量云图。API 进展报告嵌入一张程序化柱状图：左侧为修复前/后非法 mask 接受数，右侧为四种配置的最大 AD/FD 相对误差（对数轴），阈值线为 `1e-6`。图由同一 JSON 生成，不手抄数字。

## 5. 注意点、对抗审查与适用范围

- 高危：浮点 NaN mask 在修复前被接受，且输出与空几何周期路径位级一致；这会让非法几何静默消失。
- 中危：浮点 0/1、整数 0/1、复数和软权重都被当作硬 mask 接受，违反 API 类型合同。
- 中危：错误形状可通过广播进入算子，错误设备直到后期才抛出不稳定异常。
- 修复只读取 `mask` 的类型、形状和设备，不修改 `f` 或 `mask`，不引入新的 autograd 操作。
- 布尔 mask 本身不可微；需要几何梯度时应使用 `weight` 或 `SoftGeometry`。本单没有改变这一设计。
- 独立性限制：执行者同时完成实现与自测；没有第二执行者独立复跑。未运行全仓测试、GPU/其他设备、长时间 rollout 或真实 SUBOFF 大算例。
- 未过度主张：位级一致仅限本单四种配置与两步微型算例；不能外推为所有设备、所有碰撞率或所有边界的位级保证。

## 6. 误差判定与结论

- 梯度关键量：最大 AD/FD 相对误差 `4.8634917266853894e-08`，小于预声明 `1e-6`，也小于 3%；回答“是否 <3%”：**是**。
- 合法前向：4/4 配置位级一致，最大绝对差 0；回答“是否 <3%”：**是（更严格地达到位级一致）**。
- 非法输入：修复前 39/54 被接受；修复后 54/54 全部失败闭合。
- pytest：214 passed，退出码 0；新增单文件 73 passed。
- 处置：实现与自测完成，**待独立复核**；建议复核者重点检查 NaN/Inf 空几何复现、跨设备合同和合法 mask 的梯度路径。
