# Zou/He 通道进出口重构交叉验证（D2Q9 压力驱动 Poiseuille）—— m29898 返修轮3

目录迁移后，原命令 `python3 docs/m29898/run.py` 继续可用。新计算和证据生成写入
`runs/m29898/`，本报告中的数据、判定和旧路径记录对应原始提交。参见
[迁移台账](../architecture/migrations/m29898-zou-he-evidence-handoff-2026-12-04.json)。

锚点：XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI（总账 XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI）
判级目标：L4（impl_files + entry + run_artifacts + integration_callers + benchmark + repro_cmd）

## ① 案例介绍
- 物理：二维压力驱动通道流（plane Poiseuille），Zou & He (1997, Phys. Fluids 9, 1591) 进出口重构。
- 几何：60×12 网格，上下壁面半程反弹（half-way bounce-back）。
- 参数：tau=0.8（nu=0.1000），步数 6000，Δρ=0.004（ρ_in=1.002, ρ_out=0.998）。
- 边界：入口 `zou_he_inlet_pressure`（ρ=ρ_in），出口 `zou_he_outlet_pressure`（ρ=ρ_out）——即教科书压力驱动通道配置。

## ② 怎么做的
1. 实现：`src/tensorlbm/boundary/boundaries.py` 中 `zou_he_inlet_pressure` / `zou_he_outlet_pressure` / `apply_zou_he_pressure_channel_boundaries`（非占位，见 impl_manifest.json）。
2. 驱动（entry）：`xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/run_xval.py`，D2Q9 BGK + 上述边界，6000 步后取中截面速度剖面。
3. 参考值：解析 Poiseuille u(y)=u_max·4·(y/h)(1−y/h)，u_max=3.418079e-03（由 g·h²/8ν 独立复算，g=Δρ/3/(nx−1)）。
4. 一键复现：`python3 docs/m29898/run.py`（repro_cmd 同文）。
5. 证据链：evidence/results.json（真实运行工件，sha256=03fac593a791109f…）→ build_evidence.py 程序化注入 benchmark.json / verdict.json，零手抄。

## ③ 计算结果（数字全部注入自 evidence/results.json）
| 量 | 值 | 判据 | 结果 |
|---|---|---|---|
| dp_max（剖面最大相对偏差） | 0.040395（4.04%） | <15% | PASS |
| mass_err（进出口质量通量差） | 4.067e-07 | <1% | PASS |
| l2_error | 1.368518e-04 | 参考 | — |
| u_max 解析 | 3.418079e-03 | — | — |

剖面逐点对照（y, u_ref, u_got, 相对误差）：

| y | u_ref | u_got | rel_err |
|---|---|---|---|
| 1 | 1.129944e-03 | 9.932121e-04 | 0.1210 |
| 2 | 2.033898e-03 | 1.897087e-03 | 0.0673 |
| 3 | 2.711864e-03 | 2.574993e-03 | 0.0505 |
| 4 | 3.163842e-03 | 3.026930e-03 | 0.0433 |
| 5 | 3.389831e-03 | 3.252898e-03 | 0.0404 |
| 6 | 3.389831e-03 | 3.252898e-03 | 0.0404 |
| 7 | 3.163842e-03 | 3.026930e-03 | 0.0433 |
| 8 | 2.711864e-03 | 2.574993e-03 | 0.0505 |
| 9 | 2.033898e-03 | 1.897087e-03 | 0.0673 |
| 10 | 1.129944e-03 | 9.932121e-04 | 0.1210 |

## ④ 结果图
`docs/m29898/fig_profile.png`：左=解析 vs 数值速度剖面；右=逐点相对误差（15% 门线）。

## ⑤ 注意点
- 近壁第一格（y=1）相对误差最大（12.10%），系半程反弹壁面格固有离散误差，属预期；整体 dp_max 仍远低于 15% 门。
- 本验证为 D2Q9 二维；3D（D3Q19/27）变体在 `boundaries3d.py`/`boundaries_d3q27.py`，不在本锚点范围。
- 低雷诺数（Ma~1e-3）假设成立；Δρ 增大需重新标定。
- 运行工件放 `evidence/` 而非 `runs/`：后者被 .gitignore 拦截（历史 m17986 死法），evidence/ 可入库供 gate 机器复核。

## ⑥ 误差判定
- 关键量 dp_max=4.04% < 15%（owner 精度标准）：**达标**；是否 <3%：**否**（4.04%），但 15% 为锚点判据，3% 非本锚点要求。
- mass_err=4.1e-07 < 1%：**达标**；是否 <3%：**是**。
- 无隐藏基准：参考值为解析解（Zou & He 1997 同构算例），非实验值。

## 证据清单（机器可复核）
| 文件 | 作用 |
|---|---|
| case.json | 规格（几何/参数/预声明阈值） |
| run.py | 一键复现入口 |
| evidence/results.json | 真实运行工件 |
| benchmark.json | ref vs got 数值对照 |
| verdict.json | PASS/FAIL 机器判定 |
| impl_manifest.json | 实现文件 sha256+行数（非占位证明） |
| integration_callers.json | 平台侧/测试真调用点 |
| repro_cmd | 复现命令 |

### 实现文件（非占位）
| 文件 | 行数 | def 数 | sha256 |
|---|---|---|---|
| `src/tensorlbm/boundary/boundaries.py` | 889 | 22 | `486f0127362b510c…` |
| `src/tensorlbm/__init__.py` | 3270 | 4 | `fbdac6dc90a258b1…` |
| `xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/run_xval.py` | 145 | 3 | `ba11eea4a17852e9…` |

### 集成调用方（真调用）
| 文件 | 符号 | 找到 | 行号 |
|---|---|---|---|
| `app/backend/services/generic_run.py` | `zou_he_outlet_pressure` | True | [32, 199, 376, 426, 435] |
| `app/backend/schemas/solver.py` | `zou_he` | True | [15, 57] |
| `tests/test_zou_he_channel_reconstruction.py` | `zou_he_inlet_pressure` | True | [25, 66] |
| `tests/test_zou_he_channel_reconstruction.py` | `zou_he_outlet_pressure` | True | [27, 85, 98, 116] |
| `xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/run_xval.py` | `apply_zou_he_pressure_channel_boundaries` | True | [22, 63] |

**verdict = PASS**（dp_max=0.040395, mass_err=4.067e-07, impl_ok, callers_ok）
