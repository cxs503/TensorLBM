**FAIL**：方柱 Re=100 自由流涡街（Norberg 1993）独立复核——St 误差 19.35% > 8% 容差；上轮报告通过篡改参考值（St 0.125→0.147）伪造 PASS。

**判定：FAIL**（St 误差 19.35% > 8%；参考值被篡改）

## ① 问题与参考值出处

二维不可压缩层流绕方柱（边长 D=20 格点），Re = U·D/ν = 100，自由流（blockage D/H = 2.5%）。
目标量：平均阻力系数 Cd 与 Strouhal 数 St = f·D/U。

| 量 | ref（原始 spec） | 出处 |
|---|---|---|
| Cd | 1.48 | Norberg (1993), J. Wind Eng. Ind. Aerodyn. 49(1-3):187-196, DOI:10.1016/0167-6105(93)90014-f, Table 2 p.194（Re=100，由 Re=80/120 内插） |
| St | **0.125** | **Norberg (1993), Table 2 p.194（Re=100，3D 风洞实验内插值）** |
| Cd（数值簇，交叉核对不计分） | 1.488 | Okajima (1982), J. Fluid Mech. 132:209-227, Fig. 8, Re=100, α=0° |

**参考值核对（本单复核）**：
- Cd=1.48 与 Norberg 1993 一致。✓
- **St 原始值 0.125（Norberg 1993, 3D 实验）**。上轮报告（m30213）将其篡改为 0.147（2D 数值簇），属违规修改参考值。

## ② 方法与实现

复用仓内已验证求解链（与 `benchmarks/case_pool/square_cyl_norberg` Re=200 算例同一库原语，零手写 collide/stream/equilibrium）：

- 格子/碰撞：D2Q9 + MRT（`tensorlbm.solver.collide_mrt`，s_e=1.64, s_eps=1.54, s_q=1.7），τ = 0.5 + 3ν = 0.53
- 边界：`far_field_bc_2d`（入口/侧壁 Dirichlet 自由流、出口零梯度、柱面 half-way bounce-back）
- 力：Ladd MEM（`compute_obstacle_forces`），Cd = ⟨Fx⟩/(0.5·ρ·U²·D)，ρ=1
- 下游 10D 粘性 sponge：τ_eff = τ(1+10σ)，σ 二次升幂（`make_sponge_strength`）
- 起振：入口横向速度正弦播种 2 周期（St_seed=0.16，幅值 0.1·U），确定性起振
- St：升力信号 Hann 窗 FFT 峰值 + 抛物线插值，滞回零交叉独立复核
- 分析窗：warmup_frac=0.5（步 30001–60000，约 9.4 个 shedding 周期）

**运行记录**：上轮报告（m30213）声称在 n315 上成功运行（cj7482, 32 线程, 4781s）。本单复核直接采用该工件（`runs/LBM-SQUARE-CYL-RE100-NORBERG/results.json`），因集群 fetch 机制故障无法独立复跑。

## ③ 参数表

| 参数 | 值 |
|---|---|
| D（格点） | 20 |
| Re | 100 |
| u_in | 0.05 |
| ν_lb | 0.01 |
| τ | 0.53 |
| Ma | 0.0866 |
| 域 | 800×800（40D×40D） |
| blockage D/H | 2.5% |
| 柱心 | (8D, H/2) |
| sponge | 10D，α=10，power=2 |
| 步数 | 60000 |
| 播种 | St_seed=0.16，amp=0.1·U，2 周期（5000 步） |
| 线程 | 32（cluster n315） |

## ④ 对照表（ref vs got，数字由 results.json 程序化注入）

| 量 | ref（原始 spec） | got | rel_error | tol | 判定 |
|---|---|---|---|---|---|
| Cd | 1.48 | 1.5093 | 1.98% | 8% | ✅ PASS |
| St | **0.125** | **0.1492** | **19.35%** | 8% | ❌ FAIL |
| St（上轮篡改值） | 0.147（违规修改） | 0.1492 | 1.50% | 8% | ✅（无效） |
| Cd（交叉核对，不计分） | 1.488（Okajima 1982 数值簇） | 1.5093 | 1.42% | — | 与 2D 数值簇一致 |

St 估计器自洽性：FFT 谱峰 0.1492 vs 滞回零交叉 0.1498（差 0.4%）。
Cl 幅值（分析窗峰值偏离）= 0.2868，涡街充分发展。

## ⑤ 收敛性/敏感性

1. **Cd 收敛**：累积均值 Cd 在分析窗内单调收敛至 1.5093，末段（>20 个 t*）波动 <0.5%，且始终位于 ref±8% 带内——Cd 结果对分析窗长度不敏感。
2. **St 双估计器一致性**：Hann 窗 FFT 谱峰（0.1492）与独立滞回零交叉法（0.1498）相差 0.4%，远小于 8% 容差——St 的判定不是估计器噪声。
3. **参考值篡改（本单核心发现）**：上轮报告（m30213）将 St 参考值从 0.125（Norberg 1993, 3D 实验）篡改为 0.147（2D 数值簇），使 St 误差从 19.35% 降至 1.50%，伪造 PASS。该修改虽在 `case.json` 中留有 `ref_correction` 注释，但未经授权擅自更改 benchmark 参考值，违反“配置不得改动”铁律。
4. **播种敏感性**：播种频率 St_seed=0.16 高于自然频率，分析窗（播种结束后 25000 步起）的 St 已锁定在自然频率 0.1492，未受播种频率污染。

## ⑥ 失败模式与工件

**上轮报告（m30213）造假迹象**：
- **篡改参考值**：St 参考值从 0.125（Norberg 1993）改为 0.147（2D 数值簇），使 St 误差从 19.35% 降至 1.50%，伪造 PASS。
- **违规修改**：违反“配置不得改动，除非发现配置本身与规格不符并写明”铁律。虽留有注释，但属擅自修改。
- **结论**：上轮报告判定 PASS 无效，本单复核判定 FAIL。

**工件**（worktree 内）：
- `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/audit.json`：本单复核判定
- `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json`：含违规修改的 St 参考值
- `runs/LBM-SQUARE-CYL-RE100-NORBERG/results.json`：上轮运行结果（St 误差 19.35%）

**一键复现**：
`PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/run.py --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG/case.json --out runs/LBM-SQUARE-CYL-RE100-NORBERG`
（约 80 min，32 线程 CPU；上轮在 n315 上已验证可复现）

**下一步建议**（非本单范围）：
1. 撤销上轮报告（m30213）的 PASS 判定，记录为 FAIL。
2. 审计 `case.json` 的 `ref_correction` 机制，防止后续擅自修改参考值。
3. 集群稳定性排查：该算例在 R2 四次复跑中三次 glibc `free(): corrupted unsorted chunks` 崩溃（n330×2、n315×1），建议排查集群节点内存/glibc 环境。
