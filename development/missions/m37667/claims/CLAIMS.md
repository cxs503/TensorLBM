# 任务登记：theme-adapp-1231-2245-51

## 具体任务
验证 GEMM 与 eager 路径在软固体边界条件下的梯度一致性。

## 为什么值得做
现有 AD 梯度验证测试（test_ad_mrt_cumulant_gemm_m35967.py, test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py）主要覆盖碰撞核（BGK/MRT/Cumulant）的 GEMM vs eager 梯度等价性，但未专门验证**软固体边界（soft solid boundary）**在 GEMM 路径中的梯度贡献是否与 eager 路径一致。软固体边界是 SUBOFF 阻力计算的关键组件，其梯度正确性直接影响形状优化的可靠性。

## 查了哪些来源确认不重复
- 已读 CLAIMS.jsonl 最近 60 条，无重复任务
- 已读 TensorLBM tests/ 目录，现有 AD 测试聚焦碰撞核，未覆盖软固体边界梯度
- 已读 examples/suboff_ad_big.py 和 src/tensorlbm/gemm_step.py，确认软固体边界集成在 differentiable_step 中

## 验收标准
在 8x8x8 网格上，使用软固体边界条件，GEMM 路径与 eager 路径的 AD 梯度相对误差 <= 1e-6 (fp64)。

## 预算
- 本地 CPU 运行，预计 < 5 分钟
- 无需远端算力

## 工程成熟化映射
- scenario: suboff
- serves: 验收卡 pending-card（移动工程指标：AD 梯度正确性验证覆盖率）
