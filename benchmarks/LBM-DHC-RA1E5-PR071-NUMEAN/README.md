# LBM-DHC-RA1E5-PR071-NUMEAN — de Vahl Davis 1983 方腔自然对流基准（Ra=1e5, Pr=0.71）

**锚点**: BENCH-LBM-DHC-RA1E5-PR071-NUMEAN  
**Mission**: m29723  
**基准**: de Vahl Davis, G. (1983) *Int. J. Numer. Methods Fluids* 3(3):249-264, Table 1 p.257

## 物理问题

侧加热方腔自然对流（differentially heated square cavity）：`[0,1]²`，左壁等温
T_hot=1、右壁等温 T_cold=0、上下壁绝热、四壁 no-slip，工质空气 Pr=0.71，
Ra=1e5。主判据 = 热壁平均 Nusselt 数 Nu_mean；次判据 = 竖直/水平中线上
扩散尺度速度峰值 u_max / v_max。

## 参考值（预注册，≥2 独立来源交叉）

| 量 | 参考值 | 出处 |
|----|--------|------|
| **Nu_mean** | **4.519** | de Vahl Davis 1983 Table 1 p.257；仓内双表互证 `src/tensorlbm/conjugate_thermal/cases.py:41`（DE_VAHL_DAVIS）与 `src/tensorlbm/heat_convection_benchmarks.py:76` |
| **u_max**（u·H/α） | **34.72** | 同上（文献表值 34.73，差 0.03%，WITHHELD） |
| **v_max**（u·H/α） | **68.60** | 同上（文献表值 68.59，差 0.015%，WITHHELD） |

容差：Nu_mean 主判据 rel_tol=15%；u_max/v_max 次判据 8%。

## 方法与实现

- **求解器**: TensorLBM 热 LBM 模块（`tensorlbm.thermal`），复用已验证的
  `benchmarks/verified/thermal_cavity/driver.py`（纯胶水，物理全在库函数）。
- **格子**: D2Q9（速度，BGK + Guo 浮力）+ D2Q5（温度 advection-diffusion）。
- **参数**: τ=0.6（已验证值）、ν=(τ−1/2)/3=0.03333、α=ν/Pr=0.046948、
  τ_T=3α+1/2=0.640845、H=nx−1、gβ=Ra·ν·α/H³、ΔT=1、fp64。
- **边界**: 四壁 no-slip（pre-streaming 半程反弹）；左右等温（Dirichlet 冻结 +
  非平衡零和转移）；上下绝热（解缠反射，净通量逐位为 0）。
- **稳态判据**: Nu 漂移 <1e-4/1000 步（nu/nu_left/nu_right 三者 max）连续 3 窗，
  触发后验证段 max(10000, 10%·t_stop)。
- **correct_mass**: 每步均匀质量重标（设计规格；对速度场无影响，仅微调 ρ）。

## 设计参数勘误（verdict.notes 记录）

设计单声称 "tau_T=1.0 -> Pr=0.71 exact"，经核对**不成立**：
- τ=0.8 时 ν=(0.8−0.5)/3=0.1；τ_T=1.0 时 α=(1.0−0.5)/3=0.16667；
  Pr=ν/α=0.6 ≠ 0.71。
- Pr=0.71 且 τ=0.8 的正确 τ_T = 3·(0.1/0.71)+0.5 = 0.922535。
- 本单采用**已验证值** τ=0.6、τ_T=0.640845（与现有 thermal_cavity 基准、
  m15466 脚本一致），Pr=0.71 精确成立。

## 运行

```bash
# N=64（主判据）
PYTHONPATH=src python benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/run.py \
    --N 64 --steps 300000 --out runs/dhc_ra1e5_N64.json --threads 16
# N=128（收敛性检查）
PYTHONPATH=src python benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/run.py \
    --N 128 --steps 600000 --out runs/dhc_ra1e5_N128.json --threads 8
```

产物：`runs/dhc_ra1e5_N{64,128}.json`（结果+历史）+ `.npz`（终场 T/u/ρ）。

## 判定

见 `verdict.json`（PASS/FAIL 由逐量 rel_error 对照容差机器判定）。
