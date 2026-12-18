# LBM-OSC-CYL-ADDED-MASS-CA1 — R2 独立复核（mission 31052）

锚点：KPI-BENCH-MORISON-CM · 分支 agent/m31052 · 基准 `benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1`

## 结论（一句话）
**FAIL（按预声明判据，对 C_M=2.0）**：实测 C_M(E2,D_halfway)=1.278/1.302/1.299（D=16/24/32），
相对理想流体 Morison 值 2.0 的误差 −36.1%/−34.9%/−35.0%，0/3 分辨率通过 15% 判据。
但**独立复核判定该 FAIL 的主因是参考值语义错配（H1），不是求解器缺陷（H2）**：
体力驱动双周期盒中 Froude–Krylov 项 ABSENT，该配置的约定不变量是附加质量系数
C_a≈1.0（无粘）或 C_I≈1.16（beta=100 的精确非定常 Stokes），而非 Morison C_M=1+C_a=2；
实测 1.28–1.30 相对精确 Stokes 值 1.1596 仅 +10.2%/+12.3%/+12.0%，落在 15% 容差带内。

## 四路独立复算参考值（先于求解器，零手抄）
| 路 | 方法 | 结果 | 出处/命令 |
|---|---|---|---|
| 1 | Morison/Sarpkaya 文献：C_M=1+C_a=2，C_a=1（m_a=ρπD²/4） | **C_M=2.0** | `predeclared.json::reference`；`python -c "1+pi*D**2/4/(pi*D**2/4)"` |
| 2 | 同掩模同域势流附加质量（Laplace 周期盒） | **C_a=1.02–1.08**（area 基 1.01–1.04，halfway 基 0.94–0.96） | `fsi_added_mass.potential_added_mass`（D=16/24/32, box=8D） |
| 3 | 精确非定常 Stokes（1851）圆柱振荡流 | **C_I=1.1596**（beta=100），C_Q=0.1659 | `stokes_cylinder_coefficients(100)` |
| 4 | Froude–Krylov 分解：C_M=1+C_a 需环境压力梯度 −ρa；体力驱动均匀流无压力梯度 | **FK 项 ABSENT → 不变量是 C_a** | 模块 docstring + 非定常 Bernoulli 推导 |

**四路一致结论**：C_M=2.0 是"压力梯度驱动振荡流"（波浪/水洞）中圆柱的标准 Morison 值；
但本基准用**体力（Guo 二阶源）驱动**，无环境压力梯度，Froude–Krykov 项被体力势 a·x 与
∂φ/∂t 的均匀项精确抵消（`p/ρ = −a·ψ − ½|∇φ|² + C`，ψ 为扰动势），故测得的同相系数是
**附加质量 C_a**（无粘 1.0 / 有粘 1.16），不是 C_M=2.0。参考值 2.0 对该配置是**错配**。

## 判别 H1（ref 语义）vs H2（实现偏差）——数字
- 实测 C_M(E2,D_halfway)=1.278/1.302/1.299；E1(Ladd)=1.280/1.303/1.300，E1/E2 差 <0.1%（两独立估计器一致）。
- 对**无粘**势流 C_a（halfway 基 0.937/0.957/0.959）：+36%/+36%/+35% —— 但此对比**混入**了
  预期中的粘性修正（Stokes +16%），不能直接判 H2。
- 对**有粘**精确 Stokes C_I=1.1596（同 beta=100）：+10.2%/+12.3%/+12.0% —— **落在 15% 容差内**。
- 判别：把粘性修正（物理上真实、非缺陷）从偏差中扣除后，剩余 +10–12% 属"未解析 Stokes 层
  （δ=1.35 格 @D=24）+ 阶梯几何（D_halfway 比 D_input 大 7.4%）+ Morison 拟合残差（KC=1 时
  残差 O(0.5) 信号）的**组合误差**，无证据指向单一实现缺陷。→ **主因 H1，H2 无独立证据**。

## 与上轮（m29809/m30965）的关系
- m29809 诊断（box=12D 时代）曾报 C_M≈1.51–1.52，并留 H1/H2 判别路线；本单（box=8D）实测
  1.28–1.30，与 m30965 verdict.json 位等价（D=16 独立重跑 E1=1.2804，与提交值一致）。
- 本单完成 m29809 建议的"判别实验 2"：同掩模势流 c_a 对照 + 精确 Stokes 对照，数字定 H1 主因。
- **未做**：改求解器/改参考值/放宽容差（纪律：ref 语义变更须 owner 裁定，不得静默替换）。

## 工件
- 本分析：`docs/m31052/analysis.md`
- 基准：`benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1/{case.json,run.py,verdict.json,gen_figs.py}`
- 运行：`runs/osc_cyl_added_mass_ca1_r2.json/{res16,res24,res32}/{result.json,cm.json,trace.npz}`
- 复现：`PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1/run.py --D 16,24,32 --box 8 --out runs/osc_cyl_added_mass_ca1_r2.json`
