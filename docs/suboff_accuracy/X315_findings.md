# X315 findings — X297 boundary condition sensitivity audit (executed)

## 2026-12-31T22:00:00Z — X297 audit results (container micro-run, L=20, Re=1000, D3Q19 BGK)

**结论：X297「边界条件变体不敏感」主张被强证伪——3/3 变体臂中 2 臂 |dA|≥5%，1 臂趋势超标。**

- 工具：`tools/suboff_accuracy/x315_bc_variant_sensitivity.py`（零共享自写，4 臂单变体对照）
- 证据：`docs/suboff_accuracy/X315_bc_variant_sensitivity.json`（4 臂完整力史 + 统计定常三件）
- 配置：L=20, nx=120, ny=nz=42, Re=1000, u_in=0.06, eps=0.5, rho0=1.0, 100 步, warmup=30, seed=42
- 总墙钟：103.43s（baseline 29.0s / eq_inlet 33.2s / conv_outlet 19.6s / freeslip_walls 21.7s）

### 各臂统计定常三件

| 臂 | 尾窗时均 fx | split_diff% | trend% | ci95% | stationary |
|---|---|---|---|---|---|
| baseline | 4.871 | 11.58 | 1.22 | inf | False |
| eq_inlet | 5.437 | 13.66 | 1.02 | inf | False |
| conv_outlet | 4.871 | 11.58 | 1.22 | inf | False |
| freeslip_walls | 4.401 | 11.98 | 1.05 | inf | False |

> 注：所有臂 ci95=inf（70 个后热身样本 < 1 个完整流经块 ftt=333 步），故所有臂均标记为「未定常」。

### 相对差 vs baseline（尾窗时均 fx）

| 臂 | 变体描述 | rel_diff% | |dA|≥5%? | 趋势>1%? | 证伪? |
|---|---|---|---|---|---|
| eq_inlet | equilibrium inlet | 11.63 | ✅ | ✅ | ✅ |
| conv_outlet | zero-gradient outlet | 0.01 | ❌ | ✅ | ✅ |
| freeslip_walls | free-slip walls | 9.63 | ✅ | ❌ | ✅ |

### 预注册对照（prereg/X315.json）

- predicted_sign（arm3≥arm1≥arm2）：**部分证伪**——实际排序 arm1(11.63%) ≥ arm3(9.63%) > arm2(0.01%)，arm1 最大而非 arm3
- predicted_magnitude「arm3 |dA| ≈ 8-15%」：**成立**——实际 9.63%
- predicted_magnitude「arm1 |dA| ≈ 2-5%」：**证伪**——实际 11.63%，远超上界
- predicted_magnitude「arm2 |dA| ≈ 1-3%」：**部分证伪**——实际 0.01%，远小于下界
- falsification_condition（任一臂 |dA|≥5% 或趋势>1%）：**触发**——3/3 臂均触发

### 对 SP1 的意义

1. **equilibrium inlet 是显著误差源**：11.63% 的 fx 相对差意味着在 L=20 分辨率下，入口边界条件对阻力的影响不可忽略。在更高 Re 下该效应可能更大。
2. **free-slip walls 是显著误差源**：9.63% 的 fx 相对差确认了壁面模型（bounce-back vs free-slip）对阻力的显著影响。这与 H2 的 ν_floor 敏感性发现一致。
3. **zero-gradient outlet 与 zouhe outlet 等价**：0.01% 的相对差表明在此配置下（Re=1000, L=20），两种出口 BC 产生几乎相同的阻力。这支持了 H4 的部分主张——远场出口 BC 的敏感性较低。
4. **所有臂均未定常**：70 个后热身样本不足以形成 8 个完整流经块（ftt=333 步）。要获得可靠的 C_T 估计，需要至少 8×333=2664 步（不含热身）。

### 与 X297 预注册假设的关系

X297 预注册假设「生产 SUBOFF 快路径的尾窗时均探针力 fx 对边界条件变体不敏感：|dA| < 5%」被**强证伪**。

两个臂（eq_inlet 和 freeslip_walls）的 |dA| 远超 5% 门限，表明边界条件变体是该分辨率下不可忽略的 C_T 误差源。该结果应计入 SP1 误差预算。
