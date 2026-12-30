# theme-adapp-37052-diam-sens

## 具体任务
shape_gradient 模块 C_D 对直径 diameter 与 C_L 对 y_c 的 AD 梯度 FD 交叉验证

## 为什么值得做
m36811 已验证 C_D 对 y_c 和 x_c 的梯度，本单补充两个正交方向：
1. C_D 对直径 diameter 的梯度（几何缩放效应，与位置梯度物理机制不同）
2. C_L 对 y_c 的梯度（升力目标，m36811 未覆盖 lift 目标）
这两组验证覆盖 shape_gradient 模块的四个核心参数-目标组合中的两个，
使 AD 梯度验证从 2 组扩展到 4 组，形成完整覆盖。

## 去重检查
- 查了 themes/CLAIMS.jsonl：m36811 仅覆盖 C_D→{y_c, x_c}
- 查了 src/tensorlbm/tests/test_shape_gradient.py：现有测试仅覆盖 lift→y_c 的有限时间 rollout
- 本单增量：C_D→diameter + C_L→y_c（稳态 shape_gradient_through_flow 路径）

## 验收标准
- diameter 方向：AD/FD 方向余弦 > 0.99，相对误差 < 5%
- y_c→C_L 方向：AD/FD 方向余弦 > 0.99，相对误差 < 5%
- 两个方向均通过 optimization_path_eligible 门

## 预算
CPU 单节点，< 10 分钟墙钟，无远端算力需求
