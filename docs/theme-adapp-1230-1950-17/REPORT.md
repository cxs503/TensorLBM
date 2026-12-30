# Cumulant SGS coefficients in the differentiable GEMM step

## 1. 案例介绍

本单处理 D3Q19 cumulant 可微 GEMM 步的湍流闭包接口。物理对象为 `[3, 3, 4]` 的周期格点场，分子松弛时间 `tau=0.8`；三个预注册闭包为 Smagorinsky (`C_s=0.1`)、WALE (`C_w=0.5`) 与 Vreman (`C_v=0.025`)。目标是让 SUBOFF 高 Re 几何/壁面参数优化能在可微快速路径中开启已有 SGS 闭包，而不是静默使用无 SGS cumulant。

## 2. 方法

- 在 `differentiable_step_gemm` 增加仅限 cumulant 的 `C_s`、`C_w`、`C_v` 关键字；正 0-dim tensor 保持 autograd 连接。
- 碰撞前校验实标量、有限、非负、至多一个闭包激活；稀疏/meta/复数/向量/可学习零系数均 fail-closed。
- 修复 `_tau_eff_max` / `_clamp_tau_eff` 对 tensor `tau` 的 WALE/Vreman 路径，使梯度不再泄漏 `TypeError`。
- 前向对照为 `stream_(collide_cumulant_d3q19(...))`；梯度对照为独立五点中心有限差分，步长 `3e-05`。
- 证据脚本：`tools/theme-adapp-1230-1950-17_cumulant_sgs_gemm_probe.py`。

## 3. 计算结果

| 闭包 | tau 相对误差 | 系数相对误差 | f 方向导数相对误差 |
|---|---:|---:|---:|
| C_s | 4.965e-08 | 2.250e-07 | 1.714e-09 |
| C_w | 1.756e-08 | 1.287e-08 | 1.096e-08 |
| C_v | 3.196e-08 | 3.932e-08 | 5.275e-10 |

- 前向逐位等价：3/3。
- 非法输入拒绝：16/16。
- 最大 AD/FD 相对误差：`2.250e-07`。
- 证据汇总检查：4/4。

## 4. 结果图

本单是后端/AD 合同任务，没有物理场云图或实验阻力曲线；API 进展报告内嵌 AD/FD 相对误差柱状图作为比较图。仓内只保留脱敏 JSON/MD 证据，不提交 PNG。

## 5. 注意点

- `omega_odd` 在 D3Q19 cumulant 中仍为惰性参数；文档已删除“会收到梯度”的过度声明。
- 可学习零系数会被拒绝，避免优化器把禁用参数误认为活跃梯度。
- 本单没有运行完整 SUBOFF 高 Re 算例，因此不声称 `C_T` 工程精度或湍流模型最优性。
- WALE/Vreman 只验证了一阶梯度；二阶 HVP、GPU 与分布式路径未做。

## 6. 误差判定

- 梯度基准：最大相对误差 `2.250e-07`，小于预注册 `1e-6`，也小于 3%。
- 前向基准：3/3 逐位等价，偏差为 0。
- 非法输入：16/16 拒绝。
- 物理实验基准：无，故“是否 <3%”不适用于 `C_T`；本单只对 AD/FD 合同作判定。

## 7. 测试与资源

- 快速相关套件：181 passed, 0 xfailed，退出码 0。
- GEMM/AD 回归：52 passed, 0 xfailed，退出码 0。
- 湍流/流变回归：104 passed, 2 xfailed，退出码 0。
- SGS 下游消费者回归：64 passed, 0 xfailed，退出码 0。
- 远端作业：0；本地墙钟以各 pytest 输出为准。

## 8. 去重与未完成项

已查 `CLAIMS.jsonl`、仓内近 30 提交与开放 PR #4448/#4443/#4400/#4329；现有工作覆盖直接 cumulant Smagorinsky 平衡态 NaN、MRT/cumulant 一阶/二阶证据门，但未覆盖可微 GEMM 步暴露 SGS 系数。未完成：完整 SUBOFF 高 Re 确认算、WALE/Vreman HVP、GPU/分布式验证。完成度：已实测；待独立复核。
