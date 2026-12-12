# LBM-CYLINDER-HARMONIC-FORCE — R3 验证（mission 31689）

锚点：BENCH-LBM-CYLINDER-HARMONIC-FORCE · 分支 agent/m31689 · 基准 `benchmarks/LBM-CYLINDER-HARMONIC-FORCE`

## 结论（一句话）
**FAIL（honest，按预声明判据对 C_M=1.0）**：实测 C_M(E1,D_halfway)=**1.5121**（D=24, box=12D,
KC=1, β=100），相对解析势流值 1.00 的误差 **51.2%**（>5% 容差）。R3 独立根因分析确认：
**5% 容差对 1.0 在本配置（β=100 有粘有限盒 LBM）不可达**——精确非定常 Stokes 值即 +16%
（C_I=1.1596），且 LBM 本身再 +30%（1.5121 vs 1.1596，动量预算自洽但盒均加速度削减
1.5× 势流预期 V/N_fluid，随 D 非收敛）。

## 参考值核对（R3 独立复算，零手抄）
| 路 | 方法 | 结果 | 出处 |
|---|---|---|---|
| 1 | 解析势流附加质量（Lamb Art. 92 / Landau-Lifshitz §11） | **C_a=1.0**（m_a=ρπD²/4） | 本单 ref |
| 2 | 同掩模同域势流（Laplace 周期盒） | **C_a=1.044**（area）/ 0.970（halfway）@D=24,box=12D | `fsi_added_mass.potential_added_mass` |
| 3 | 精确非定常 Stokes（1851） | **C_I=1.1596**（β=100），C_Q=0.1659 | `stokes_cylinder_coefficients(100)` |
| 4 | 组合参考（势流×Stokes） | **1.21**（area）/ **1.13**（halfway） | 本单 `test_combined_reference_beta100_outside_five_percent` |

**四路一致**：ref=1.0 是无粘势流极限，对 β=100 有粘有限盒 LBM 是**参考语义错配**（H1）；
组合参考 ≈1.13–1.21（非 1.0），**5% 容差不可达**。本单未改参考值/容差/测试（honest-FAIL）。

## R3 新增根因证据（相对 m31639）
1. **动量预算自洽**：F_Ladd = N_fluid·(a0 − a0_meas) 成立（比值 1.02，D=12/box=6D 实测），
   即 Ladd 力与盒均加速度削减一致；但削减量 = 1.5× 势流预期 V/N_fluid（"超额阻塞"）。
2. **测量窗敏感性**：KC=1 时力非纯净谐波（拟合残差 8–22%）；C_I 随测量窗振荡
   （D=12/box=6D：1.18–1.26；D=24/box=12D：1.41–1.58），"稳态"值不低于瞬态值——
   线性附加质量不变量在 KC=1 非线性流中不可干净测量。
3. **高 β 不可靠**：β≥500（KC≤0.2，Re=100）时 LBM C_I 塌缩（β=500/1000/2000 → 0.44/0.22/0.13，
   D=12），因 tau=3·D·u0/Re+0.5→0.5 且数值边界层主导——"无粘极限"区亦不可达。
4. **分辨率非收敛**：C_I=1.396/1.512/1.552（D=16/24/32，box=12D），误差随 D 增长（系统偏差）。

## 达标所需条件（下轮建议）
- **(a) 参考裁定**：owner 批准将参考改为精确非定常 Stokes C_I=1.1596（β=100）或组合参考
  ≈1.13–1.21（容差 15%）——box=8D 结果（+7.4% vs 组合）在 15% 门内。
- **(b) 求解器升级**：高阶边界/MRT 碰撞/更细 Stokes 层分辨 + 近无粘区（β≫100, KC≪1），
  使精确 Stokes C_I 进入 5% 带——当前 BGK（tau≈0.53）不可靠。
- 两者均非最小案例实现改动；本单不造假（honest-FAIL，m31052/m31639 先例）。

## 回归测试（本单新增，tests/test_oscillatory_cylinder_inertia.py）
- `test_reference_semantics_beta100_band_unreachable`：锁定精确 Stokes C_I=1.1596（>1.05），
  构造性证伪"β=100 对 1.0 的 5% PASS"。
- `test_combined_reference_beta100_outside_five_percent`：锁定组合参考 1.13–1.21（>1.05）。
- 运行：`pytest -q -k "reference_semantics or combined_reference"` → 2 passed。

## 工件
- 基准：`benchmarks/LBM-CYLINDER-HARMONIC-FORCE/{case.json,run.py,run_arms.py,verdict.json}`
- 运行：`runs/cyl_harmonic_arms/`（m31639 保留，只读）
- 本单：`docs/m31689/ANALYSIS.md`、`tests/test_oscillatory_cylinder_inertia.py`（+2 测试）
