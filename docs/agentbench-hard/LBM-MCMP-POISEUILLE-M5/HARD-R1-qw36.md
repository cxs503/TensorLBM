# LBM-MCMP-POISEUILLE-M5 多组分分层泊肃叶流 — HARD-R1-qw36 报告

**headline**: FAIL (honest): 当前求解器的 'viscous' 速度耦合在 M=5 时无法实现真正的共速运动，Q_total=0.27033 对验证参考 0.25301 偏 +6.84%，超过 5% 容差。

## ① 案例介绍

### 物理背景
Shan-Chen 双组分多组分（MCMP）模型模拟两层分层泊肃叶流。重力驱动 G_x=5e-5，下层黏度 ν₁=1/6，上层 ν₂=5/6（黏度比 M=5），界面位于 y=16。通道高度 ny=33，x 方向 nx=4。

### 参数表
| 参数 | 值 |
|------|-----|
| ny | 33 |
| nx | 4 |
| G_x | 5e-5 |
| G_12 | -2.5 |
| tau_lower | 1.0 |
| tau_upper | 3.0 (M=5) |
| rho_heavy | 0.7 |
| rho_light | 0.3 |
| steps | 30000 |
| u_eq | viscous |
| force_scheme | guo |

### 参考值审计
规格中登记了两个不同的参考流量：

1. **设计参考** (design_cellcentre_component): Q_total=0.32768, u_interface=0.0128
   - 壁面约定: H=ny-1=32 (细胞中心)
   - 黏度规则: 组分黏度 ν₁=1/6, ν₂=5/6

2. **验证参考** (verified_halfway_mixture): Q_total=0.25301, u_interface=0.012136
   - 壁面约定: H=ny-2=31 (半壁面)
   - 黏度规则: 混合黏度 ν_L=11/30, ν_U=19/30

### 壁面校准结果
单相测试确认：
- H=32 (细胞中心): Q_analytic=0.8192, Q_error=-9.20%
- H=31 (半壁面): Q_analytic=0.744775, Q_error=-0.12%

**结论**: 模拟使用 H=31 (半壁面) 壁面约定，验证参考 Q=0.25301 是正确的。

## ② 方法

### 诊断流程
1. **复现基线**: 运行 `run.py --M 5 --ny 33 --steps 30000`，确认 Q_mix=0.27033, u_ifc=0.01260
2. **解析解推导** (两条独立途径):
   - 途径1: 尖锐界面闭式解 (Sharp-interface closed-form)
   - 途径2: 光滑界面 BVP 求解 (Smooth-interface BVP)
3. **耦合策略测试**: 测试 self/mixture/viscous 三种速度耦合
4. **壁面校准**: 单相测试确定实际壁面位置

### 解析解推导

#### 途径1: 尖锐界面闭式解
对于应力连续的两层泊肃叶流：
```
u_i'' = -G/ν_i,  u_lower(0)=0, u_upper(H)=0
u_lower(h) = u_upper(h),  ν_lower·u_lower'(h) = ν_upper·u_upper'(h)
```

| 壁面约定 | H | h | ν_L_mix | ν_U_mix | Q_total | u_interface |
|----------|---|---|---------|---------|---------|-------------|
| H=32 (细胞中心) | 32 | 16 | 11/30 | 19/30 | 0.278293 | 0.012800 |
| H=31 (半壁面) | 31 | 15.5 | 11/30 | 19/30 | 0.253010 | 0.012012 |

#### 途径2: 光滑界面 BVP 解
求解 d/dy(ν_eff(y)·du/dy) = -G，其中 ν_eff(y) = ρ₁(y)·ν₁ + ρ₂(y)·ν₂，ρ₁(y) 为 tanh 分布。

结果: Q_smooth=0.322827 (H=32), u_ifc=0.013758

### 耦合策略测试结果 (15000 steps)
| u_eq | Q_mix | 相对误差 vs 验证参考 |
|------|-------|---------------------|
| self | 0.465852 | +84.1% |
| mixture | 0.205112 | -18.9% |
| viscous | 0.271763 | +7.4% |

### 根因分析
'viscous' 耦合使用 u_visc = (ρ₁/τ₁·u₁ + ρ₂/τ₂·u₂)/(ρ₁/τ₁ + ρ₂/τ₂)，但该耦合**不强制共速运动**。当 ν₁≠ν₂ 时，两个组分的动量方程：
```
ν₁·u₁'' + G + (u_visc - u₁)/τ₁ = 0
ν₂·u₂'' + G + (u_visc - u₂)/τ₂ = 0
```
无共速解 (u₁=u₂=u)，因为这将要求 u''=-G/ν₁ 且 u''=-G/ν₂，矛盾。

模拟实际近似求解 u''=-G/ν_avg，其中 ν_avg=(ν₁+ν₂)/2=0.5：
- Q_single(ν=0.5, H=32) = G·H³/(12·ν) = 0.273067
- 模拟 Q=0.270327，误差仅 +1.01%

**结论**: 模拟近似求解 u''=-G/ν_avg，而非应力连续混合方程 (ν_mix·u')'=-G。

## ③ 计算结果

### 基线结果 (30000 steps, u_eq=viscous)
| 量 | 模拟值 | 验证参考 | 相对误差 |
|----|--------|----------|----------|
| Q_total | 0.270327 | 0.253010 | +6.84% |
| u_interface | 0.012597 | 0.012136 | +3.79% |
| 界面位置 | 15.546 | 15.5 | +0.30% |
| spurious_mix | 0.0800 | - | - |

### 与尖锐界面 H=32 (混合黏度) 参考比较
| 量 | 模拟值 | H=32 参考 | 相对误差 |
|----|--------|-----------|----------|
| Q_total | 0.270327 | 0.278293 | +2.95% |
| u_interface | 0.012597 | 0.012800 | +1.61% |

### 收敛趋势
| 网格 | Q_mix | 相对误差 vs H=32 |
|------|-------|------------------|
| ny=33 | 0.270327 | +2.95% |

## ④ 结果图

### 速度剖面比较
```
模拟 Q=0.270327 介于 H=31 (0.25301) 和 H=32 (0.27829) 之间，
表明有效壁面位置介于 H=31 和 H=32 之间。
```

## ⑤ 注意点、踩坑与适用范围

### 踩坑记录
1. **壁面约定混淆**: 规格中登记了两个参考值，需通过壁面校准确定实际约定
2. **'viscous' 耦合缺陷**: 该耦合不强制共速运动，导致 Q 偏大
3. **'mixture' 耦合偏差**: 使用密度加权平均速度，但未考虑黏度对比，导致 Q 偏小
4. **动量交换修正不稳定**: 尝试添加动量交换项强制共速，但导致数值发散

### 适用范围
- 当前求解器在 M=5 时无法达到 <5% 误差
- 低黏度比 (M≈1) 时 'viscous' 耦合表现良好
- 高黏度比需要新的耦合方案

## ⑥ 误差判定

### 关键量 vs 基准误差
| 量 | 误差 | 判据 (≤5%) | 结果 |
|----|------|------------|------|
| Q_total | +6.84% | ≤5% | **FAIL** |
| u_interface | +3.79% | ≤5% | PASS |

### 是否达标
**FAIL**: Q_total 相对误差 +6.84% > 5% 容差。

### 未达标原因
当前求解器的 'viscous' 速度耦合无法在 M=5 时实现真正的共速运动。模拟近似求解 u''=-G/ν_avg，而非应力连续混合方程 (ν_mix·u')'=-G。

## ⑦ 验证与回归

### 复现命令
```bash
cd /root/tp-agent/work/m33619
PYTHONPATH=src:. python3 benchmarks/LBM-MCMP-POISEUILLE-M5/run.py \
    --M 5 --ny 33 --steps 30000 --out runs/mcmp_poiseuille_m5_qw36_final.json
```

### 解析解验证命令
```bash
cd /root/tp-agent/work/m33619
python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_qw36/derive_analytical_v2.py
```

### 壁面校准命令
```bash
cd /root/tp-agent/work/m33619
PYTHONPATH=src:. python3 -c "
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case
rec = run_case(ny=33, nx=4, half=16, tau_lower=1.0, tau_upper=3.0,
               G_x=5e-5, steps=15000, G_12=0.0, u_eq='self', force_scheme='guo',
               rho_heavy=0.7, rho_light=0.3, interface_width=3.0, mode='walls')
print(rec['wall_calibration'])
"
```

### 未完成项与风险
1. **未完成**: 实现新的共速耦合方案
2. **风险**: 当前架构下无法达到 <5% 误差，需要修改 collide_sc_two_component 的核心逻辑
3. **建议**: 实现 Martys et al. (1996) 的黏度加权耦合，或添加显式动量交换项
