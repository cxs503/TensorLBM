DONE — Collision-rate guard rejects 12/12 invalid cases; 18/18 FP64 gradients match baseline

# theme-adapp-1229-2030-75 进展报告

## 1. 案例介绍

本单处理可微 D3Q19 GEMM 步的 MRT/cumulant 碰撞速率接口。松弛速率直接进入碰撞矩阵构造，是科研优化链中的可学习参数。当前合同缺口是：`collision_rates` 只检查有限性和形状，bool/复数张量以及区间外的松弛速率会进入求解器；其中 11/12 个预声明非法用例被静默接受，另 1 个在 cumulant 路径抛出底层 `RuntimeError`。

微型算例使用 19 个粒子群、3×3×3 空间格、FP64、`tau=0.8`。合法速率覆盖 MRT 的 `s_e/s_eps/s_q/s_pi` 与 cumulant 的 `omega_b/omega_even`，取值 0.2、1.0、1.8。`omega_odd` 在 D3Q19 cumulant 中已知惰性，因此不进入 AD/FD 活性梯度表，但其非法输入合同由参数化测试覆盖。

## 2. 方法流程

1. 预声明 12 个核心非法用例：MRT/cumulant 各 6 个，分别为 bool 张量、复数张量、0、负数、2、大于 2。
2. 在修复前运行真实求解器，记录接受/异常类型、有限性、输出 SHA-256；同时记录 18 个合法 FP64 用例的输出与梯度 SHA-256。
3. 局部修改 `_collision_rates`：拒绝 bool/复数、meta/非 dense 张量、非有限值及 `<=0` 或 `>=2` 的速率；Python 实数扩展到 `numbers.Real`，保持合法 NumPy 标量和整数张量兼容。
4. 修复后重放同一基线：要求 12/12 非法用例均抛 `ValueError`，18/18 合法用例前向和梯度哈希与修复前逐位一致。
5. 对每个合法活性速率计算 reverse-mode AD 与中心有限差分（`eps=1e-5`），预声明相对误差门限 `1e-6`。

## 3. 计算结果

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 核心非法用例 | 12 | 12 |
| 被接受 | 11 | 0 |
| 明确 `ValueError` 拒绝 | 0 | 12 |
| 合法 FP64 用例 | 18 | 18 |
| 前向哈希逐位匹配 | 基线 | 18 |
| 梯度哈希逐位匹配 | 基线 | 18 |
| AD/FD 通过 | 18 | 18 |
| 最大 AD/FD 相对误差 | 1.6162225197525639e-09 | 1.6162225197525639e-09 |

最大误差用例：`mrt_s_eps_1.8`；AD=0.028003623707954322，中心差分=0.028003623753214409，相对误差=1.6162225197525639e-09。

测试证据：新增合同测试 90 passed；相关 MRT/cumulant AD 与 tau 校验 100 passed；GEMM 步/等价性/混合 AD/流式回归 93 passed。合计 283 passed、0 failed、0 skipped。警告仅为既有 pytest 弃用提示。

## 4. 结果图说明

本单是后端输入合同与梯度正确性任务，不产生物理场云图；结果图不适用。定量证据采用机器可读 JSON、逐行 Markdown 表和原始 pytest 日志，避免用无物理意义的装饰图替代数值证据。

## 5. 注意点与适用范围

- 物理区间采用线性松弛因子的稳定性合同 `0 < rate < 2`；它保护接口，不替代具体算例的稳定性与物理精度验证。
- 只做了容器内 FP64 微型冒烟；未运行 GPU、分布式或生产尺度算例。
- 中心有限差分验证的是同一离散算子的一阶方向导数，不是连续方程误差。
- 修复只读取 `detach()` 值做校验，合法 `requires_grad` 张量保持图连接；输出与梯度哈希证明本次合法路径无数值变化。
- 执行者不得自批：本单状态为「已实测，待独立复核」。

## 6. 误差判定

- AD 对中心有限差分：最大相对误差 1.616e-09，**是否 <3%：是**。
- 合法前向/梯度对修复前基线：18/18 SHA-256 逐位一致，**是否 <3%：是（零差）**。
- 物理实验/文献基准：本单不声称物理精度，**不适用**；原因是任务对象为输入合同与离散 AD 正确性，而非流动性能验证。

## 7. 复现命令

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2030_75_collision_rate_contract.py verify \
  --baseline docs/theme_adapp_1229_2030_75/baseline.json \
  --output docs/theme_adapp_1229_2030_75/results.json \
  --markdown docs/theme_adapp_1229_2030_75/results.md
PYTHONPATH=$PWD/src:$PWD pytest -q tests/test_theme_adapp_1229_2030_75_collision_rate_contract.py
PYTHONPATH=$PWD/src:$PWD pytest -q tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py tests/test_theme_adapp_1229_1825_76_tau_validation.py
PYTHONPATH=$PWD/src:$PWD pytest -q tests/test_gemm_step.py tests/test_differentiable_step_equivalence.py tests/test_mixed_ad.py tests/test_stream_autograd.py
```

## 8. 任务标识

仓内材料仅保留主题任务键 `theme-adapp-1229-2030-75`；平台登记行由协调系统在仓外保存。

## 9. 资源与未完成项

- 墙钟约 7 分 23 秒（从登记到报告生成）；约 69 次工具调用。
- 远端作业：无；未申请 CPU/GPU 机时。
- 未完成项：无阻塞项；GPU/分布式/生产尺度验证不在本单范围内。
