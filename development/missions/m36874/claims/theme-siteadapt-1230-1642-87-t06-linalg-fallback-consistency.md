# T06 linalg_safe 纯 torch 回退路径一致性测试

## 具体任务
对 `linalg_safe.py` 的纯 torch 回退路径（`_inverse_f64_pure_torch`、`_rank_f64_pure_torch`）编写一致性测试：禁用 LAPACK 后，纯 torch 回退的 inverse 相对 Frobenius 误差 ≤1e-12、rank 与 LAPACK 路径一致。

## 为什么值得做
`linalg_safe.py` 是 TensorLBM 在无 LAPACK 轮子下的核心回退路径。`solver3d.py` 的 19×19 MRT 矩阵求逆依赖此模块。但现有测试（`test_theme_siteadapt_1229_1902_10_rank_fallback.py`、`test_theme_siteadapt_1229_2009_64_inverse_residual.py`）只验证了回退路径的残差门限，**没有直接比较回退路径与 LAPACK 路径的数值一致性**。这导致无法保证在无 LAPACK 环境下求解器精度不降级。

## 去重检查
- CLAIMS.jsonl 最近 60 条：无 T06 相关登记
- 仓内近 30 条提交：`test_theme_siteadapt_1229_1902_10_rank_fallback.py` 测试 rank 回退但用不同容差、`test_theme_siteadapt_1229_2009_64_inverse_residual.py` 测试 inverse 残差但不做跨后端一致性比较
- 未合并 PR：无 T06 相关 PR

## 验收
- 200 个随机矩阵（含 19×19 MRT 矩阵）的纯 torch 回退 inverse 相对 Frobenius 误差 ≤1e-12
- 200 个随机矩阵的 rank 一致
- pytest ≥15 项通过
- 0 远端作业（容器内完成）

## 预算
- 容器内微型测试（200 个矩阵 × 19×19 最大）
- 墙钟 < 5 分钟
- 无远端作业
