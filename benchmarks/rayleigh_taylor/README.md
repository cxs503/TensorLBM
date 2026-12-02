# Rayleigh–Taylor 线性增长率基准（重力驱动自由面解析锚）

## 1. 物理背景

重流体（$\rho_1$）位于轻流体（$\rho_2$）之上，重力 $g$ 向下。界面带单模扰动
$\lambda$、振幅 $\eta_0=\lambda/100$。无粘、不互溶、不可压两层流的线性增长率（Rayleigh 1883；
Taylor 1950）为

$$
\sigma_{\rm analytic}=\sqrt{A g k},\qquad
A=\frac{\rho_1-\rho_2}{\rho_1+\rho_2},\qquad k=\frac{2\pi}{\lambda}.
$$

计入等运动粘度 $\nu$ 的精确线性结果为
$\sigma_{\rm visc}=\sqrt{Agk+\nu^2k^4}-\nu k^2$（Chandrasekhar 1961, §92）。

本基准取 $\rho_1/\rho_2=2$ → $A=1/3$，$g=10^{-2}$（格子），$\tau=0.51$（$\nu=3.33\times10^{-3}$），
$\lambda\in\{32,64,128\}$。

## 2. 数值模型（`src/tensorlbm/rayleigh_taylor.py`）

* **流动**：D2Q9 + BGK，只施加**Boussinesq 浮力偏差** $F_y=-Ag\phi$（平均静水压部分扣除，
  参考密度恒为 1，故无 $\rho_0 g H$ 压缩伪影）；上下为半程反弹壁，$x$ 方向周期（一波长一盒）。
* **相场**：Allen-Cahn 相场模型（Chiu & Lin 2011），双势阱 + 梯度能，界面 $\phi=\tanh((y-y_{\rm int})/\delta)$，
  $\delta=1.5$。扩散率由 `tau_phi=0.55` 控制。
* **初值**：线性本征模态速度场 $u_y=\sigma\eta\cos kx\,e^{-k|y-y_{\rm int}|}$、
  $u_x=\pm\sigma\eta\sin kx\,e^{-k|y-y_{\rm int}|}$，使只激发增长模（无衰减模瞬态）。

## 3. 增长率测量协议

界面形状由 $\phi=0$ 等值线逐列线性插值得到 $\eta(x,t)$，取第一 Fourier 模 $a(t)$。
在窗口 $a/\lambda\in[\eta_0/\lambda,\,0.05]$ 内用**双模投影**
$a(t)=c_+e^{\sigma t}+c_-e^{-\sigma t}$ 拟合 $\sigma$（对 $\sigma$ 一维扫描，$c_\pm$ 线性最小二乘）。
双模基可吸收脉冲启动产生的衰减模，避免 $\ln a$–$t$ 直线拟合对 $\sigma$ 的系统低估。
另一独立估计量（重流体柱高守恒矩）用于交叉检查。

## 4. 结果（`result.json`，驱动 `growth_rate.py`）

| $\lambda$ | $\sigma_{\rm sim}$ | $\sqrt{Agk}$ | 比值 | 相对误差 | $R^2$ |
|---|---|---|---|---|---|
| 32 | 0.02555 | 0.02558 | 0.999 | −0.13 % | 0.997 |
| 64 | 0.01573 | 0.01809 | 0.869 | −13.07 % | 0.995 |
| 128 | 0.01023 | 0.01279 | 0.800 | −20.00 % | 0.995 |

**判定（honest）**：
- lam=32 与 lam=64 误差均在 15 % 门内（−0.13 % 与 −13.07 %），**通过**。
- lam=128 误差 −20.00 %，拟合触及搜索下界（$0.8\sigma_{\rm analytic}$），**未通过**。
  原因：界面厚度 $\delta=1.5$ 相对 $\lambda=128$ 仍偏厚，数值扩散阻尼显著；且 `tau_phi=0.55` 的扩散进一步抑制增长。
  改进方向：锐化界面至 $\delta\leq1.0$，或改用 VOF/Level-set 界面捕捉格式。

## 5. 复现

```bash
PYTHONPATH=src python benchmarks/rayleigh_taylor/growth_rate.py          # 全量三档
PYTHONPATH=src python benchmarks/rayleigh_taylor/growth_rate.py --fast   # 冒烟
PYTHONPATH=src python benchmarks/rayleigh_taylor/make_figures.py         # 出图
PYTHONPATH=src python -m pytest tests/test_rayleigh_taylor.py -q
```

产物：`result.json`（机读判据）、`runs/lam*/growth_history.csv`、`runs/lam*/case.json`、
`figures/rt_amplitude_growth.png`、`figures/rt_convergence.png`。
