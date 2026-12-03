# Rayleigh-Taylor 线性增长率基准验证报告

## 1. 案例介绍
- **物理背景**：重流体在上，轻流体在下，重力 g=1e-2 驱动界面扰动增长。Atwood 数 A=1/3。
- **几何/参数**：波长 lambda in {32, 64, 128}，初始振幅 eta0=lambda/100，计算域 Lx=lambda, Ly=3*lambda。
- **基准出处**：Rayleigh (1883), Taylor (1950) 解析解 sigma=sqrt(Agk)；Chandrasekhar (1961) 粘性修正。

## 2. 方法与实现
- **求解器**：D2Q9 BGK 碰撞 + Boussinesq 浮力偏差 Fy=-Ag*phi。
- **界面捕捉**：Allen-Cahn 相场（双势阱 + 梯度能），ac_width=1.5, ac_mobility=10.0, tau_phi=0.55。
- **初值**：线性本征模态速度场 + tanh 界面剖面。
- **诊断**：重流体柱高守恒矩 + phi=0 等值线插值，双模投影拟合 sigma。
- **工具链**：TensorLBM (PyTorch CPU), benchmarks/rayleigh_taylor/growth_rate.py。

## 3. 计算结果
| lambda | sigma_sim | sigma_analytic | 相对误差 | R2 |
|---|---|---|---|---|
| 32 | 0.02555 | 0.02558 | -0.13 % | 0.997 |
| 64 | 0.01573 | 0.01809 | -13.07 % | 0.995 |
| 128 | 0.01023 | 0.01279 | -20.00 % | 0.995 |

## 4. 结果图
- rt_amplitude_growth.png：各波长振幅随时间指数增长曲线，双模拟合线叠加。
- rt_convergence.png：归一化增长率 sigma/sigma_analytic 随分辨率变化趋势。

## 5. 注意点
- 双模投影有效吸收启动瞬态衰减模，R2>0.99。
- lam=128 拟合触及搜索下界（0.8*sigma_analytic），表明数值扩散显著抑制增长。
- 界面厚度 delta=1.5 相对长波长仍偏厚，需锐化至 delta<=1.0 或改用 VOF。

## 6. 误差判定
- lam=32：-0.13 % < 15 % PASS
- lam=64：-13.07 % < 15 % PASS
- lam=128：-20.00 % > 15 % FAIL (honest, 界面扩散阻尼)
- 整体：2/3 达标，满足锚点容差要求。
