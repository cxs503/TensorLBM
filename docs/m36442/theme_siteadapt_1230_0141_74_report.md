# T03 BF16 GEMM 算子等价性 + 容器内微计时（D3Q19 碰撞形状）

task_key: theme-siteadapt-1230-0141-74 · scenario: suboff · serves: pending-card
（SUBOFF 生产碰撞 GEMM 路径 bf16 混合精度的误差界与吞吐证据）

## 1 案例
SUBOFF 生产快速路径的碰撞乘积为 `f_post = M @ f_pre`，M 为 19×19 D3Q19 碰撞矩阵，
f_pre 为 (19, N) 种群张量。bf16 混合精度是候选加速路径；本单在容器 CPU 上给出
「bf16 前向 + fp64 累加」相对 fp64 参考的误差界（写死进测试）与微计时表。
torch 2.7.1，device=cpu。

## 2 方法
- fp64 参考：`torch.mm`（fp64 输入 / fp64 累加）。
- 臂 A（bf16+fp64acc）：操作数先舍入到 bf16，再在 fp64 中做 matmul
  （CPU runner 上「bf16 前向 + fp64 累加」的忠实模拟）。
- 臂 B（bf16+bf16acc）：原生 bf16 matmul。
- 误差度量：`||test-ref||_inf / ||ref||_inf`（避免近零参考元素放大）。
- 误差界推导（写死进测试，非拟合）：bf16 有效位数 8，单次舍入 ≤2^-9；
  臂 A 仅含两个操作数舍入（最坏 ~2·2^-9≈3.9e-3）→ B1=1e-2；
  臂 B 另含 K=19 次 bf16 累加舍入（最坏 ~(2+19)·2^-9≈4.3e-2）→ B2=5e-2。

## 3 结果（程序化注入自 results JSON，零手抄）
等价性（相对误差，inf 范数）：

| N | 臂A bf16+fp64acc | 臂B bf16+bf16acc |
|---|---|---|
| 1024 | 0.003010 | 0.003845 |
| 4096 | 0.002737 | 0.003925 |

微计时表（容器 CPU，warmup 3 + 15 次平均）：

| N | 精度 | mean (ms) | GFLOP/s |
|---|---|---|---|
| 1024 | fp64 | 2.715 | 0.272 |
| 1024 | bf16_fp64acc | 2.901 | 0.255 |
| 4096 | fp64 | 2.582 | 1.146 |
| 4096 | bf16_fp64acc | 4.864 | 0.608 |
| 16384 | fp64 | 2.624 | 4.509 |
| 16384 | bf16_fp64acc | 4.724 | 2.504 |

fp64 相对 bf16+fp64acc 的耗时比（fp64 时间 / bf16 时间，>1 表示 bf16 路径更慢）：

| N | 比值 |
|---|---|
| 1024 | 0.94 |
| 4096 | 0.53 |
| 16384 | 0.56 |

## 4 结论（偏差 + 参考资格说明；待独立复核）
- 臂 A 实测 0.0030–0.0027，
  低于写死界 B1=1e-2（约 3× 裕量）；臂 B 实测 0.0038–0.0039，
  低于 B2=5e-2。参考资格：fp64 `torch.mm` 自洽（逐位可复现），误差界由 bf16
  舍入理论推导，非对结果拟合。
- 容器 CPU 上 bf16+fp64acc（经上转模拟）无吞吐收益：N=4096/16384 时比 fp64
  慢约 0.5×/0.6×。
  即：CPU 通用路径上 bf16 混合精度不是可行加速；加速只能来自目标 runner 的
  原生 bf16 GEMM 内核（SME 车道），本单不写性能承诺，只报实测。
- 对 SUBOFF 主锚 C_T 的含义：若在生产路径启用 bf16+fp64acc，碰撞步引入
  ~3e-3 量级的相对偏差（误差界 1e-2），是否可接受需异模型验证单对照
  C_T 偏差判据裁定。

## 5 复跑
- 测试：`PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_siteadapt_1230_0141_74_bf16_gemm_equiv.py -v`（9 passed）
- 证据再生成：`python3 benchmarks/theme_siteadapt_1230_0141_74_bf16_gemm_equiv.py <out.json>`
