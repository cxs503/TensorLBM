# Checkpointed SUBOFF soft-geometry second-order AD audit

## 1. 案例与判据

SUBOFF 裸艇软几何阻力目标支持基于一阶 AD 的形状优化，但生产配置默认对每个求解步做梯度 checkpoint。既有二阶 epsilon 探针显式关闭 checkpoint，因此不能证明默认内存路径下的 Hessian/HVP。本单只审计离散 AD 实现的一致性，不声称稳态阻力精度。

预声明主门：16 个交叉工况的 HVP 对独立损失函数 Richardson 二阶差分相对 L2 ≤ 1e-4；8 组 checkpoint 开/关对照的终态、探针、一阶梯度、HVP 必须逐位一致；每个参数 3 个 FD 步长均满足同一门限。

| 项 | 取值 |
|---|---|
| 几何 | SUBOFF 裸艇软权重，`L=4/8` |
| 求解器 | GEMM split / eager |
| 参数 | `epsilon=0.5`，`l_over_d_mult=1.0` |
| 精度/步数 | FP64，2 步 |
| checkpoint | False / True |
| FD 步长 | epsilon: 1e-3, 3e-4, 1e-4；形状: 3e-4, 2e-4, 1.5e-4 |

## 2. 方法

每个工况由 reverse-mode AD 计算标量损失的一阶梯度与 HVP。独立参考关闭 AD 与 checkpoint，仅用损失函数值做三点中心二阶差分，并以 `(4D(h)-D(2h))/3` 做 Richardson 外推。checkpoint 对照另比较 FP64 位模式 SHA-256、梯度与 HVP 的精确浮点值。证据生成后由严格 verifier 重算库存、FD 公式、连续性、摘要与探针哈希；任何不一致即拒绝。

## 3. 计算结果

主工况：16/16 满足 HVP/FD 门；checkpoint 对照：8/8 逐位一致。主参考最大相对误差 `1.533481648400e-05`，全部步长敏感性记录最大相对误差 `6.167781216350e-05`。

| L | solver | 参数 | loss | dJ/dp | HVP | 独立 FD | 相对误差 |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | gemm | epsilon | 102.408582184 | 425.83843504 | 1181.30342928 | 1181.30342938 | 8.476e-11 |
| 4 | gemm | l_over_d_mult | 102.408582184 | -49.1236740148 | -5207.17335787 | -5207.22850256 | 1.059e-05 |
| 4 | eager | epsilon | 102.408582184 | 425.83843504 | 1181.30342928 | 1181.3034294 | 9.780e-11 |
| 4 | eager | l_over_d_mult | 102.408582184 | -49.1236740148 | -5207.17335787 | -5207.22850224 | 1.059e-05 |
| 8 | gemm | epsilon | 47.1645666723 | 165.952613383 | 425.154506774 | 425.154415849 | 2.139e-07 |
| 8 | gemm | l_over_d_mult | 47.1645666723 | -24.0631966813 | 68.9142377925 | 68.9131810053 | 1.533e-05 |
| 8 | eager | epsilon | 47.1645666723 | 165.952613383 | 425.154506774 | 425.154415948 | 2.136e-07 |
| 8 | eager | l_over_d_mult | 47.1645666723 | -24.0631966813 | 68.9142377925 | 68.9131818014 | 1.532e-05 |

checkpoint 开/关的 loss、gradient、HVP 差异均为 0，终态与探针 SHA-256 全部相同。

## 4. 结果图

本单是标量 AD/checkpoint 一致性审计，不产生空间场量，也不做流场或实验对标；因此不附场量云图。上表给出与独立离散参考的逐工况比较曲线数据，完整机器可读记录见 `results.json`。

## 5. 注意点与适用范围

- 二阶差分在过小步长下会受 FP64 抵消影响；本单使用预声明步长集合并保留全部 48 条记录，没有删除离群点。
- 仅覆盖 2 步微型软几何 rollout；不能外推为长时程、网格收敛或稳态工程精度。
- 参考资格是同一离散目标的无 AD 二阶差分，只证明 AD 实现一致性，不是实验阻力基准。
- 工程可用性不得由执行者自批，留待异模型独立复核。

## 6. 误差判定与复跑

关键量相对独立参考的最大偏差为 `1.533481648400e-05`（主参考）与 `6.167781216350e-05`（含步长敏感性），均小于本单预声明 `1e-4` 内部判据。checkpoint 偏差为 0。由于没有实验/文献阻力基准，**无法回答是否 <3%**；本单不对工程阻力精度作结论。

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 tools/theme-adapp-1230-0523-63_checkpoint_hessian_probe.py --output docs/theme-adapp-1230-0523-63/results.json
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1230-0523-63_checkpoint_hessian_probe.py --check docs/theme-adapp-1230-0523-63/results.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme-adapp-1230-0523-63_checkpoint_hessian.py
```

测试记录：28 passed, 1 warning（第三方 pytest 弃用警告），退出码 0。待独立复核。
