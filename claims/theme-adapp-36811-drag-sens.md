# 任务登记：theme-adapp-36811-drag-sens

## 具体任务
新增 `shape_gradient` 模块对阻力系数 $C_D$ 关于 $y_c$ 和 $x_c$ 的敏感度验证。

## 为什么值得做
现有的 `benchmarks/adjoint_verdict_diff_lbm.py` 仅验证了升力系数 $C_L$ 对 $y_c$ 和 $x_c$ 的梯度。阻力系数 $C_D$ 是船舶阻力计算的核心指标，其敏感度验证对于形状优化应用至关重要。

## 查了哪些来源确认不重复
- 查了 `CLAIMS.jsonl` 最近 40 条，无重复。
- 查了 `benchmarks/adjoint_verdict_diff_lbm.py`，仅包含 $C_L$ 梯度验证。
- 查了 `src/tensorlbm/shape_gradient.py`，实现了 `drag_from_probe` 但未在基准测试中验证其梯度。

## 验收
在 `Q_yc050` 配置下，$C_D$ 对 $y_c$ 和 $x_c$ 的 AD 梯度与 FD 梯度余弦相似度 > 0.99，且相对误差 < 5%。

## 预算
- 墙钟：≤ 1 h
- 远端机时：0
- GPU：0
