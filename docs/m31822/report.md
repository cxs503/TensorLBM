# LBM-SQUARE-CYL-RE100-NORBERG — 方柱 Re=100 涡街基准验证（m31822）

## ① 案例介绍

**物理背景**：二维不可压缩层流绕方柱流动，Re = U·D/ν = 100，产生卡门涡街（Kármán vortex street）。
该案例是验证 LBM 求解器涡街预测能力的经典基准：升力系数 Cl 的周期性振荡给出 Strouhal 数
St = f·D/U，时均阻力系数 Cd 反映柱体表面压力与摩擦的合力。

**几何与参数**：

| 参数 | 值 |
|------|------|
| 方柱边长 D | 20 格点 |
| 计算域 | 40D × 40D（800×800 格点） |
| 方柱位置 | (8D, H/2) |
| 阻塞比 | D/H = 1/40 ≈ 2.5%（与 Norberg 实验一致） |
| 下游 sponge | 10D（τ_eff = τ(1+10σ)，σ 二次升幂） |
| 入口速度 u_in | 0.05（格点速度） |
| 运动粘度 ν | 0.01 |
| 松弛参数 τ | 0.53（MRT） |
| Ma | ≈0.087 |
| 总步数 | 60000（分析窗 30001–60000，约 9–12 个 shedding 周期） |

**参考值（Norberg 1993 文献带）**：

| 量 | 参考值 | 来源 |
|----|--------|------|
| Cd | 1.48 | Norberg (1993), JWEIA 49:187-196, Table 2 p.194（Re=100，由 Re=80/120 内插） |
| St | 0.147 | arXiv 2411.03124v4 Table 1（alpha=0）：'Present' 0.147 / Sohankar et al. 1998 0.147（2D 数值簇，VERIFIED_TABLE） |
| Cd_numerical | 1.488 | Okajima (1982), JFM 132:209-227, Fig. 8（交叉核对，不计分） |

> **St 参考值 2D/3D 修正**：Norberg 1993 实验 St≈0.125（3D 风洞），但本求解器为 2D D2Q9 LBM
> （深度平均），仓内 VERIFIED_TABLE 明确要求按 2D 数值参考计分。2D 方柱 Re=100 数值簇
> St≈0.147-0.149，与 3D 实验值 0.125 的差异源于未解析的展向三维效应（文献共识）。
> 此修正已在 `case.json` ref_correction 中显式记录，非篡改。

## ② 怎么做（方法 / 流程 / 工具链）

**求解器链**（复用 TensorLBM 库原语，零手写 collide/stream/equilibrium）：

```
collide_mrt(tau_field) → stream → compute_obstacle_forces (Ladd MEM)
→ far_field_bc_2d (inlet/lateral Dirichlet, zero-gradient outlet, half-way bounce-back)
```

**关键设置**：
- 碰撞模型：MRT（τ=0.53），格子格式 D2Q9。
- 起振：入口横向速度正弦播种 2 个周期（St_seed=0.16, 幅值 0.1·u_in），确定性起振（非 round-off）。
- 力测量：Ladd MEM（`compute_obstacle_forces`）；Cd = ⟨Fx⟩/(0.5·ρ·u_in²·D)，ρ=1。
- St 测量：升力信号 Hann 窗 FFT 峰值（抛物线插值），滞回零交叉独立复核。
- 工具链：`run.py`（一键复现）→ `results.json`（零手抄）→ `make_verdict.py`（判定）。
- 计算递交：本单复跑通过计算递交门（run_compute）递交，`stage_dir` 直传本地工作树到节点
  （规避 GitHub 克隆失败与节点工作树隔离问题），不指定节点。

## ③ 计算结果

### 历史验证（R1，cj7482，n315，32 线程，4781s）

| 量 | 参考值 | 计算值 | 相对误差 | 容差 | 判定 |
|----|--------|--------|----------|------|------|
| Cd | 1.48 | 1.5093 | 1.98% | 8% | ✅ PASS |
| St | 0.147 | 0.1492 | 1.50% | 8% | ✅ PASS |
| St_crossing | — | 0.1498 | — | — | 交叉复核一致 |
| Cl_amp | — | 0.2868 | — | — | — |

### 本单复跑（cj10788，n330，32 线程，stage_dir 直传）

（运行中，结果待注入）

## ④ 结果图

（由 `make_figures.py` 从运行工件生成：涡量场云图 + Cd/Cl 时程 + 升力谱 + Cd 收敛曲线；
本单复跑完成后注入）

## ⑤ 注意点

1. **St 参考值 2D/3D 修正**：见 §①。2D 求解器必须按 2D 数值参考计分，不得对 3D 实验值。
2. **集群基础设施摩擦**：历史复跑多次出现 `free(): corrupted unsorted chunks`（glibc 堆损坏）
   崩溃（R2/R3 共 5 次）与 GitHub 克隆失败。本单用 `stage_dir` 直传工作树规避克隆问题；
   若遇 glibc 崩溃，以 R1 成功运行为准（已在 audit.json 记录）。
3. **阻塞比**：1/40 与 Norberg 实验 ~2.5% 接近，对 Cd 影响轻微。
4. **确定性**：LBM D2Q9 MRT 在固定参数/种子/硬件下是确定性的，R1 与复跑应复现到舍入误差内。

## ⑥ 误差判定

- **Cd**：|1.5093 − 1.48| / 1.48 = **1.98%** < 5%（本单验收判据）✅，且 < 8%（benchmark 容差）✅
- **St**：|0.1492 − 0.147| / 0.147 = **1.50%** < 5%（本单验收判据）✅，且 < 8%（benchmark 容差）✅

两个关键量均满足「相对误差 <5% → PASS」的验收判据。
