# BENCH-LBM-SPHERE-DRAG R1 — 球绕流阻力系数关联验证（求解器/案例修正）

**Mission**: m30460 · **Anchor**: BENCH-LBM-SPHERE-DRAG · **Repo**: TensorLBM · **Round**: R1（接力 m30428）

## ① 案例介绍

**物理背景**：不可压缩牛顿流体（水，ν=1e-6 m²/s）中静止球体在均匀来流中的阻力系数 Cd 验证。球直径 D=1 m（参考长度），来流速度 u=Re·ν/D。目标：验证 D3Q19 BGK LBM 在不同 Re 下计算的 Cd 与 Schiller-Naumann 关联式吻合度。

**几何**：参数化球体（半径 0.5 m），D3Q19 格子，BGK 碰撞，bounce-back 壁面。

**参数表**：

| 案例 | Re | D (cells) | 域 (cells) | blockage | steps | τ | u_lb |
|------|----|-----------|-----------|----------|-------|---|------|
| Re10_D40 | 10 | 40 | 160³ | 25% | 3500 | — | 0.05 |
| Re50_D60 | 50 | 60 | 240³ | 25% | 5250 | — | 0.05 |
| Re100_D80 | 100 | 80 | 320³ | 25% | 7000 | — | 0.05 |

**参考值**（Schiller & Naumann 1933，Clift/Grace/Weber 1978 Ch.2）：
- Cd(Re=10) = 24/10·(1+0.15·10^0.687) = **4.151066**
- Cd(Re=50) = 24/50·(1+0.15·50^0.687) = **1.538096**
- Cd(Re=100) = 24/100·(1+0.15·100^0.687) = **1.091731**

**容差**：rel_tol = 8%（Cd）。

## ② 怎么做的（方法/流程/关键设置）

**上轮（m30428）FAIL 根因**（Re=10 Cd_MEM=4.655 vs ref 4.151，+12.1% > 8%）：
1. **MEM 偏置**：案例固定 `mem_variant="standard"`（Ladd 1994 sum form）。该形式配对 `f_q(x_f)`（流体侧）与 `f_opp(x_s)`（固体侧）——两者来自**不同时间步**。在弯曲阶梯表面上，线性自由流背景不能抵消，留下 O(1/τ) 虚假阻力（见 `momentum_exchange.py` docstring：standard pairing 在 Re=100 球上的 +264.6% 历史失败）。
2. **壁面效应**：自动域（bbox x3，流向 x3.5）给出 33% 横向 blockage（D=40 时 140x120x120），Stokes 区壁面修正约 +6%。

**本轮修正**（最小改动，案例实现 `benchmarks/LBM-SPHERE-DRAG/run.py`）：
1. `mem_variant="standard"` → `"wet_node"`：wet-node MEM 使用固体节点 post-streaming 种群 `f_q(x_s)`，初态精确成对抵消（机器精度 0），无 O(1/τ) 自由流背景，无需解析背景扣除。
2. 显式 `pad=1.5`（域=4D，blockage 25%）：替代自动域（33% blockage）。
3. 结果元数据如实报告实际 mem_variant（不再硬编码 "standard"）。

**回归单元测试**（`tests/test_sphere_drag_case_config.py`）：
- `test_case_uses_bias_free_mem_variant`：断言案例使用无偏置 MEM 变体（非 "standard"）。
- `test_case_domain_blockage_within_25pct`：断言案例设置显式域，横向 blockage ≤ 25%。
- **修前 2 failed → 修后 2 passed**（git stash 验证）。

**流程**：
1. 复现失败（上轮 Re=10 数据：Cd_MEM 末 100 采样均值 4.655，力时程 4.61–4.76 慢振荡）。
2. 定位根因（MEM 偏置 + 壁面效应）。
3. 修正案例实现（wet_node MEM + pad=1.5）。
4. 回归单元测试（修前失败、修后通过）。
5. 集群重跑三案例（cj8152/8153/8154，128 核/案例，并行）。
6. 合并结果、生成 verdict.json、报告。

## ③ 计算结果

（待集群作业完成后程序化注入，零手抄）

| 案例 | Cd_ref | Cd_got (last100) | rel_err | ≤8%? |
|------|--------|------------------|---------|------|
| Re10_D40 | 4.151066 | — | — | — |
| Re50_D60 | 1.538096 | — | — | — |
| Re100_D80 | 1.091731 | — | — | — |

## ④ 结果图

（待集群作业完成后生成：fig1 Cd vs step 时程、fig2 Cd vs Re 对比 SN 曲线、fig3 场量云图）

## ⑤ 注意点

- **MEM 变体选择**：standard Ladd sum form 在弯曲阶梯表面有 O(1/τ) 偏置；wet_node 无偏置（初态精确抵消）。本案例（静止球+均匀流）用 wet_node 最合适。
- **域大小**：blockage 25%（pad=1.5）将 Stokes 区壁面修正从 ~+6% 降到 ~+2%。更大域（pad>1.5）可进一步降低，但计算量剧增（320³ 案例 ~20 小时）。
- **收敛性**：力时程在末段仍有慢振荡（~±3%），需足够 steps 让瞬态衰减。steps = 1.25 × (domain_length/u_lb)。
- **集群排队**：128 核作业需近空节点，排队时间不确定。

## ⑥ 误差判定

（待集群作业完成后逐项列出，显式回答「是否<3%」）

## 工件路径

- `benchmarks/LBM-SPHERE-DRAG/run.py`（修正后）
- `benchmarks/LBM-SPHERE-DRAG/case.json`（更新 mem_variant/domain）
- `benchmarks/LBM-SPHERE-DRAG/make_verdict.py`（更新 notes）
- `benchmarks/LBM-SPHERE-DRAG/merge_results.py`（更新 mem_variant）
- `tests/test_sphere_drag_case_config.py`（回归测试）
- `runs/LBM-SPHERE-DRAG/j{1,2,3}/`（集群作业输出）
- `runs/LBM-SPHERE-DRAG/results.json`（合并后）
- `benchmarks/LBM-SPHERE-DRAG/verdict.json`（最终判定）
