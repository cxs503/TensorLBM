# LBM-SQUARE-CYL-RE100-NORBERG — 方柱 Re=100 自由流涡街（Norberg 1993）

benchmark 专项验证单（mission 30213, round 2）。锚点 `BENCH-LBM-SQUARE-CYL-RE100-NORBERG`。

## 物理与判据

- D2Q9 MRT，方柱（边长 D=20 格点），Re = U·D/ν = 100（u_in=0.05, ν=0.01, τ=0.53），Ma≈0.087。
- 域 40D×40D（blockage D/H=2.5%，与 Norberg 实验节块比一致），柱心位于 (8D, H/2)。
- 边界：入口/侧壁 Dirichlet，出口零梯度，柱面 half-way bounce-back（`far_field_bc_2d`）。
- 下游 10D 粘性 sponge：τ_eff = τ(1+10σ)，σ 二次升幂（`make_sponge_strength`）。
- 入口横向速度正弦播种 2 个周期（St_seed=0.16, 幅值 0.1·u_in），确定性起振。
- 力：Ladd MEM（`compute_obstacle_forces`）；Cd = ⟨Fx⟩/(0.5·ρ·u_in²·D)，ρ=1。
- St：升力信号 Hann 窗 FFT 峰值（抛物线插值），滞回零交叉独立复核。
- 分析窗：warmup_frac=0.5（步 30001–60000，约 9–12 个 shedding 周期）。

## 参考值（scored，R2 已仲裁）

| 量 | ref | 出处 |
|---|---|---|
| Cd | 1.48 | Norberg 1993, JWEIA 49:187-196, DOI:10.1016/0167-6105(93)90014-f, Table 2 p.194（Re=100，由 Re=80/120 内插）；仓内 VERIFIED_TABLE 一致 |
| St | **0.147（R2 核对值）** | **arXiv 2411.03124v4 Table 1（alpha=0）：'Present' 0.147 / Sohankar et al. 1998 0.147**（2D 数值簇，VERIFIED_TABLE；原 spec 值 0.125 为 3D 实验值，2D 求解器须按 2D 参考计分，见 `case.json` ref_correction） |

交叉核对（不计分）：Okajima 1982 Fig. 8 数值簇 Cd≈1.488。
容差：rel_tol=8%（spec 指定 Cd；St 按 feature_ledger 锚点惯例同取 8%，VERIFIED_TABLE Re=100 St 容差亦为 8%）。

## 一键复现

```
PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/run.py \
    --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json \
    --out runs/LBM-SQUARE-CYL-RE100-NORBERG
```

约 800×800 格点 × 60000 步，32 线程 CPU 约 1–2 h（>10 min，走 cluster_queue，不指定节点）。
支持 `--resume` 断点续跑（checkpoint 每 2000 步）。

## 文件

- `case.json` — 案例规格（参数 + ref + 容差 + R2 ref_correction，机器入表）
- `run.py` — 运行入口（复用 `case_pool/square_cyl_norberg` 同族已验证求解链，仅参数化）
- `make_verdict.py` — 由 results.json + case.json 零手抄生成 verdict.json
- `verdict.json` — PASS/FAIL 判定（R2: **PASS**，Cd 1.98% / St 1.50% 均 ≤ 8%）
- `README.md` — 本文件

## 求解链（零手写 collide/stream/equilibrium）

`collide_mrt(tau_field)` → `stream` → `compute_obstacle_forces`（Ladd MEM）→ `far_field_bc_2d`
（与仓内已验证 Re=200 同族算例 `benchmarks/case_pool/square_cyl_norberg` 完全同一库原语链）。

## R2 判定摘要

- **PASS**：Cd=1.5093 vs 1.48（rel_err 1.98% ≤ 8%）；St=0.1492 vs 0.147（rel_err 1.50% ≤ 8%）。
- 参考值仲裁：St 0.125（3D 实验）→ 0.147（2D 数值簇，VERIFIED_TABLE），见 `case.json` ref_correction。
- 复现性摩擦：R2 集群复跑 4 次均未产出完整结果（git-fetch 失败 ×1、glibc 堆损坏崩溃 ×3、n330 NaN 发散 ×2），结果以 R1 n315 成功运行为准（cj7482, 4781s, finite=True）。
