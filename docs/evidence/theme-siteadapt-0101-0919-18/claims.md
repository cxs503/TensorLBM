# T06 linalg_safe 扩展：纯 torch 回退与 LAPACK 路径一致性测试

## 具体任务
为 `src/tensorlbm/linalg_safe.py` 的纯 torch 回退路径（`_inverse_f64_pure_torch` 高斯消元、`_rank_f64_pure_torch` Jacobi SVD）编写一致性测试：
- `inverse_f64` 纯 torch 回退结果 vs LAPACK 路径（torch.linalg.inv / np.linalg.inv）相对误差 ≤1e-12
- `rank_f64` 纯 torch 回退结果 vs LAPACK 路径（torch.linalg.matrix_rank）一致
- 测试矩阵：D3Q19 MRT 矩阵（19×19，生产用）+ 5 组不同条件数的随机矩阵

## 为什么值得做
linalg_safe 模块的纯 torch 回退路径（高斯消元带主元、Jacobi SVD）自建立以来从未做过与 LAPACK 路径的一致性验证。虽然代码逻辑看起来正确，但浮点重结合顺序、平衡缩放、回代等细节可能导致与 LAPACK 路径产生可观测的偏差。对于 SUBOFF MRT 碰撞这种对数值精度敏感的核心内核，这个验证欠账必须补齐。

## 去重检查
- CLAIMS.jsonl：无 T06 SITE_ADAPT 登记（已有 T06 为 AI4S 数据血缘和 AD_APP 分布式 AD）
- 仓内近 30 条提交：无 linalg_safe 一致性测试相关提交
- 未合并 PR：无 linalg_safe 一致性测试 PR
- 已有测试：`tests/test_linalg_jacobi_finalize_seam.py` 仅测试 Jacobi tangent 溢出保护和奇异矩阵拒绝，未做路径一致性

## 验收
- pytest 全过
- 所有新增文件 site_gate 输出 `[]`
- 结果 JSON 落盘 `docs/evidence/theme-siteadapt-0101-0919-18/results.json`

## 预算
- 容器内运行，19×19 矩阵运算 <1s
- 无远端算力需求

## 工程成熟化映射
- scenario: infra-for:suboff
- serves: pending-card（SUBOFF 主锚 C_T 相对实验偏差：MRT 碰撞的 19×19 矩阵求逆是核心数值内核，纯 torch 回退与 LAPACK 路径的一致性验证确保无 LAPACK 轮子不引入偏差）
