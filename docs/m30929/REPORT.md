# BENCH-LBM-SPHERE-DRAG-RE10 R1 — 球绕流 Re=10 阻力系数（求解器/案例修正）

**Mission**: m30929 · **Anchor**: BENCH-LBM-SPHERE-DRAG-RE10 · **Repo**: TensorLBM · **Round**: R1（接力 m30821）· **Verdict**: **PASS**

## ① 案例介绍（物理背景/几何/参数表）

**物理背景**：不可压缩牛顿流体（水，ν=1e-6 m²/s）中静止球体在均匀来流中的阻力系数 Cd 验证。Re=U·D/ν=10（低雷诺数、Stokes 邻接、稳态轴对称尾流）。目标：验证 D3Q19 BGK LBM 计算的 Cd 与 Schiller-Naumann 关联式吻合度。

**几何**：参数化球体（半径 0.5 m，直径 D=1 m=40 格），D3Q19 格子，BGK 碰撞，half-way bounce-back 壁面，显式 pad=1.5（域=4D，横向 blockage 25%）。

**参数表**：

| 参数 | 值 | 说明 |
|---|---|---|
| Re | 10 | U·D/ν |
| D | 40 格 | 球直径（=1 m 物理） |
| 域 | 160³ | 4D×4D×4D（pad=1.5） |
| 横向 blockage | 25% | D/域宽 = 40/160 |
| steps | 3500 | 1.25×70D（尾流填满 3.5D 域） |
| u_lb | 0.05 | 格子速度（Ma≈0.087） |
| nu_lb | 0.2 | 格子粘度（=u_lb·D/Re） |
| tau | 1.1 | 0.5+3·nu_lb |
| 碰撞 | BGK | spec 指定 |
| 壁面 | half-way bounce-back | spec 指定 |
| 力法 | Ladd(1994) standard MEM | spec 指定（mem_variant=standard） |

## ② 怎么做的（方法/流程/关键设置/工具链）

**方法**：仓库统一引擎 `tensorlbm.general_sim`（GeneralSimEngine）——D3Q19 + BGK + half-way bounce-back + far-field BC，力法 Ladd(1994) standard momentum exchange（`momentum_exchange_standard`），与 spec 的 `force_method=momentum_exchange` 完全一致。

**流程**：
1. **复现失败**：上轮（m30821）遗留 `run.py` 用 `tensorlbm.sphere_drag_bfl`（TRT 碰撞 + BFL 插值 bounce-back），与 spec 的 `collision=BGK` / `boundary=half-way bounce-back` 不符，且从未跑完。
2. **定位根因**：求解器链不符（TRT/BFL ≠ BGK/HWB）+ 案例未完成。
3. **修正案例实现**：改用 GeneralSimEngine（BGK + HWB + standard MEM），显式 pad=1.5（blockage 33%→25%）。
4. **回归单元测试**：`tests/test_sphere_drag_re10_case_config.py`（6 项：spec 碰撞/格子/壁面/力法/几何/步数）。
5. **集群重跑**：`PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-RE10/run.py --Re 10 --D 40 --method mem --out runs/LBM-SPHERE-DRAG-RE10`（cj9299，n315，32 核，67 min）。
6. **生成 verdict**：`make_verdict.py`（零手抄，从 results.json 程序化注入）。

**工具链**：PYTHONPATH=src python3 run.py → cluster_queue（HPC 递交）→ make_verdict.py / make_figures.py。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | 值 | 来源 |
|---|---|---|
| Cd_MEM_last100 | **4.152308** | `runs/LBM-SPHERE-DRAG-RE10/results.json`（末 100 采样均值，每 10 步一采样） |
| Cd_MEM_last30pct | 4.150581 | 同上（末 30% 采样均值） |
| Cl_last100 | -0.002681 | 同上（横向力≈0，轴对称验证） |
| n_samples | 350 | 同上（3500 步 / 10 步采样） |
| steps_done | 3500 | 同上（无发散） |
| run_s | 3922.3 s | 同上（~65 min） |
| ms_per_step | 1120.7 | 同上 |

## ④ 结果图

- **fig1_cd_vs_step.png**：Cd 力时程（末 100 采样均值标注，收敛到 4.1523）。
- **fig2_cd_vs_re.png**：Schiller-Naumann 曲线 + Re=10 数据点（+0.03% 偏差）。

## ⑤ 注意点（踩过的坑/局限/适用范围）

- **MEM 变体选择**：m30460 诊断证实——25% blockage 下 **standard MEM** 无偏（Cd=4.15231，+0.03% vs 4.151066）；wet_node/pair/galilean 偏置 +21%/+21%/+45%（Ladd 和式的 O(1/tau) 自由流背景），故本案例用 standard。
- **求解器链**：上轮 `sphere_drag_bfl`（TRT/BFL）与 spec 不符，本单改用 GeneralSimEngine（BGK/HWB）。
- **收敛性**：力时程末段慢振荡（~1% 幅度），取末 100 采样均值（每 10 步一采样）。
- **适用范围**：Re=10 低雷诺数、Stokes 邻接、稳态轴对称尾流；高 Re（>50）需更高分辨率/更长时间。

## ⑥ 误差判定（关键量 vs 基准）

| 量 | 基准（Schiller-Naumann） | LBM（standard MEM） | 相对误差 | 是否<3% |
|---|---|---|---|---|
| Cd (Re=10) | 4.151066 | **4.152308** | **+0.03%** | **✅ 是** |

> 参考值独立复算：24/10×(1+0.15×10^0.687)=4.151066（Clift, Grace & Weber 1978, Ch.2；m30788 独立复算一致）。spec 原值 41.52 为 10 倍小数点错位，已修正为 4.151066。
> 误差 = (4.152308-4.151066)/4.151066 = +0.0299%，远小于 8% 容差 → **PASS**。

## 工件

- `benchmarks/LBM-SPHERE-DRAG-RE10/case.json`（spec）
- `benchmarks/LBM-SPHERE-DRAG-RE10/run.py`（一键复现）
- `benchmarks/LBM-SPHERE-DRAG-RE10/make_verdict.py`（零手抄 verdict）
- `benchmarks/LBM-SPHERE-DRAG-RE10/make_figures.py`（报告图）
- `benchmarks/LBM-SPHERE-DRAG-RE10/verdict.json`（**PASS**）
- `benchmarks/LBM-SPHERE-DRAG-RE10/figures/`（fig1 + fig2）
- `tests/test_sphere_drag_re10_case_config.py`（回归测试）
- `runs/LBM-SPHERE-DRAG-RE10/results.json`（零手抄源）
- `runs/LBM-SPHERE-DRAG-RE10/re10_d40/forces.csv`（力时程）
