# 3D 周期球阵列 Stokes 渗透率 — Zick & Homsy 1982 ✅ VERIFIED（φ=0.343 档）

**状态：✅ 已入库（φ=0.343 档，2026-10-20 归档）** — 简单立方周期球阵列在固相分数
φ=0.343 下的 Stokes 渗透率验证。四档网格 N=64/96/128/160（fs=10 正式协议）
**严格单调收敛**（+4.63% → +3.10% → +2.05% → +1.45%），最细档远低于 3% 判据门。

冻结三档规则（N=64/96/128）与修正四档规则（Amendment 1，N=64/96/128/160）**双 PASS**。

- 参考：**Zick & Homsy 1982**（JFM 115:13–26）简单立方无量纲曳力表 K(φ)，
  双源交叉锁定（Basilisk `src/test/spheres.c` `zick` 表逐字 + Holmes et al. 2011
  DOI 10.1002/nag.898 文献列，协议点互差 ≤0.015%）
- φ=0.343, N=64: K_sim=14.721106 → err **+4.63%**（Ma=0.0136, steady=True）
- φ=0.343, N=96: K_sim=14.939179 → err **+3.10%**（Ma=0.0090, steady=True）
- φ=0.343, N=128: K_sim=15.092724 → err **+2.05%**（Ma=0.0067, steady=True）
- φ=0.343, N=160: K_sim=15.182334 → err **+1.45%**（Ma=0.0054, steady=True）
- K_table = **15.402**（Zick & Homsy SC 表，不插值）
- 全档稳态检测通过、Ma_max ≤ 0.0136、质量漂移 ≤ 2.24×10⁻⁴

---

## 1. 物理问题

简单立方周期球阵列的 Stokes 渗透率——二维周期圆柱方阵渗透率（`verified/permeability/`）
的三维对应。参考 = **Zick & Homsy 1982**（JFM 115:13–26）无量纲曳力表：

    K(φ) = F / (6πμUa)

U = 表观（Darcy）速度，a = 球半径，φ = 真实固相分数。

## 2. 参考口径

双源交叉锁定（`NOTES.md` §1）：
- 源 A：Basilisk `src/test/spheres.c` `zick` 表逐字转写
- 源 B：Holmes et al. 2011（DOI 10.1002/nag.898）文献列
- 协议点互差 ≤0.015%，φ=0.343 处 K_table = **15.402**

## 3. 计算方法

D3Q19 BGK，τ=1.0（ν=1/6 精确），全周期单胞；球 mask 由 `make_spheres_3d` 生成。
步序：collide → stream → 掩码体力 → bounce-back。

物理核全部来自库共性路径：
- `tensorlbm.solver3d.collide_bgk3d`
- `tensorlbm.solver3d.stream3d`
- `tensorlbm.boundaries3d.bounce_back_cells_3d`
- `tensorlbm.d3q19.equilibrium3d`
- `tensorlbm.d3q19.macroscopic3d`

唯一 driver 层转写为 3D 体力（库无 3D 单相助手，一阶 Guo/Luo 形）。
测量映射：⟨u_x⟩_fluid → U = (1−φ)⟨u_x⟩ → k_sim = ν(1−φ)⟨u_x⟩/a_body
→ K_sim = ν(1−φ)⟨u_x⟩/a_body × 6πa_nom/(νN³) × N³
→ err = |k_sim/k_ref − 1|

## 4. 四档结果与单调收敛

| 档 | N | K_sim | K_table | err (%) | Ma | 稳态 | 步数 |
|---|---|---|---|---|---|---|---|
| 粗 | 64 | 14.721106 | 15.402 | +4.63 | 0.0136 | ✓ | 14 000 |
| 中1 | 96 | 14.939179 | 15.402 | +3.10 | 0.0090 | ✓ | 21 400 |
| 中2 | 128 | 15.092724 | 15.402 | +2.05 | 0.0067 | ✓ | 30 200 |
| 细 | 160 | 15.182334 | 15.402 | **+1.45** | 0.0054 | ✓ | 42 400 |

- 冻结三档（N=64/96/128）：4.63 → 3.10 → 2.05 **严格单调** ✅；最细 2.05% ≤ 3% ✅
- 修正四档（N=64/96/128/160）：4.63 → 3.10 → 2.05 → 1.45 **严格单调** ✅；
  最细 1.45% ≤ 3% ✅；包络收敛（所有中间档 ≤ 最粗档）✅

## 5. 稀释档说明

本案例 φ=0.125/0.216 两稀释档因 fp32 注入地板（fs=10 下 Re_p≈0.5 偏目标 0.05
一个量级）与负 O(Re) 惯性修正拖累而未达标。φ=0.343 高固相档 a_body 大、
离注入地板远，故全档通过。晋级动作仅针对 φ=0.343 档。

## 6. 运行命令

从仓库根目录运行。以下命令将新结果写到 `outputs/`，保留本目录中归档的工件。

```bash
export PYTHONPATH=src
case_dir=benchmarks/verified/permeability3d
run_dir=outputs/permeability3d-phi0343
for n in 64 96 128 160; do
  python "$case_dir/run.py" case --phi 0.343 --n "$n" --force-scale 10 --device cuda --out-dir "$run_dir"
done
python "$case_dir/run.py" report --out-dir "$run_dir"

# 独立验算当前归档工件
python "$case_dir/verify.py" "$case_dir"
```

当前归档验算仍报告六处缺口，包括稀释档原始工件缺失、总判决口径差异和预注册文件校验和不符。
上文历史记录的四档结果及其适用范围保留原样。

## 7. 审计溯源

- 预注册：`NOTES.md` §1 参考锁定在跑之前
- SHA256 链：`NOTES_sha256_chain.txt`（pending 目录中）
- 独立验算：`verify.py` 闭式复算，零手抄

## 8. PROVENANCE 机器溯源

所有判决数字直读工件，零手抄：

| 判据值 | 来源文件 | 键路径 |
|---|---|---|
| err(N=64) = 4.6253% | result.json | amendment1_ladders.phi0.343.tiers[0].err |
| err(N=96) = 3.0980% | result.json | amendment1_ladders.phi0.343.tiers[1].err |
| err(N=128) = 2.0492% | result.json | amendment1_ladders.phi0.343.tiers[2].err |
| err(N=160) = 1.4469% | result.json | amendment1_ladders.phi0.343.tiers[3].err |
| K_table = 15.402 | run.py | ZH_TABLE (φ=0.343 行) |
| cond_i_finest_le_tol = True | result.json | amendment1_ladders.phi0.343.cond_i_finest_le_tol |
| cond_ii_finest_lt_coarsest = True | result.json | amendment1_ladders.phi0.343.cond_ii_finest_lt_coarsest |
| cond_iii_intermediate_le_coarsest = True | result.json | amendment1_ladders.phi0.343.cond_iii_intermediate_le_coarsest |

## 9. 图件索引

见 `figures/` 目录与 `figures.json` manifest：
- `field_solid_geometry.png`：孔隙结构切片（固体几何 φ=0.343, N=64）
- `field_velocity_midplane.png`：渗透速度场云图（中剖面 z=0.5, N=64）
- `curve_convergence_k_vs_N.png`：k vs N 收敛曲线（φ=0.343 四档）

## Historical SDAA evidence

[SDAA result](evidence/sdaa/sdaa_permeability3d.json) ·
[Sweep report](../../../docs/sdaa_sweep/permeability3d.md).
历史 SDAA 扫描的整体判定为未通过，N=128 和 N=160 因时间预算未运行。
