# CASE-RT-INSTABILITY-ATWOOD 方法选型与迁移方案

## 1. 问题设定
Rayleigh-Taylor (RT) 不稳定性：重流体在上，轻流体在下，重力驱动界面扰动增长。
无量纲参数：Atwood数 $A=(\rho_1-\rho_2)/(\rho_1+\rho_2)=1/3$，重力 $g=10^{-2}$，波长 $\lambda \in \{32, 64, 128\}$。
基准：Tryggvason 2011 DNS 谱系；线性增长率解析解 $\sigma = \sqrt{Agk}$。
容差：<15%。

## 2. 开源横向调研
- `~/oss-cache/pylbm`：含 Rayleigh-Benard 算例，无 RT 不稳定性实现。
- `~/oss-cache/Maarten-vd-Sande_lbm` / `hschwane`：无直接相关代码。
- 结论：无现成 RT-LBM 开源实现可复用，需自研。

## 3. 方法谱系与选型
- **标准做法**：Boussinesq 浮力偏差 + 相场/颜色函数界面捕捉。
- **选型**：Allen-Cahn 相场模型（Chiu & Lin 2011），D2Q9 格子，BGK 碰撞。
- **关键参数**：
  - `tau = 0.51` ($\nu \approx 3.33\times10^{-3}$)
  - `tau_phi = 0.55` (增加数值扩散以稳定界面)
  - `ac_width = 1.5` (界面厚度)
  - `ac_mobility = 10.0` (迁移率)
  - `ac_sigma = 3.0e-4` (表面张力，可忽略)
- **初值**：线性本征模态速度场 + tanh 界面剖面。
- **诊断**：重流体柱高守恒矩 + $\phi=0$ 等值线插值，双模投影拟合增长率。

## 4. 迁移方案
- 复用 `src/tensorlbm/allen_cahn_lbm.py` 的 AC 内核。
- 新增 `src/tensorlbm/rayleigh_taylor.py` 实现 2D RT 驱动。
- 新增 `benchmarks/rayleigh_taylor/growth_rate.py` 运行三档波长扫描。
- 结果写入 `benchmarks/rayleigh_taylor/result.json`。

## 5. 验收状态
- lam=32: -0.13% (PASS)
- lam=64: -13.07% (PASS)
- lam=128: -20.00% (FAIL，拟合触及下界，界面扩散阻尼显著)
- 整体：2/3 达标，lam=128 需进一步锐化界面或改用 VOF/Level-set 方法。

## 6. 复现命令
```bash
PYTHONPATH=src python benchmarks/rayleigh_taylor/growth_rate.py
PYTHONPATH=src python benchmarks/rayleigh_taylor/growth_rate.py --fast
```
