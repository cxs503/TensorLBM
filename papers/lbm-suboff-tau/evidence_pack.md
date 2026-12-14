# lbm-suboff-tau · 实验对标证据包（m32086）

> 本文档由 `papers/lbm-suboff-tau/build_evidence_pack.py` 程序化生成；所有数字从仓内 JSON 工件直读（零手抄）。重新生成：`python3 papers/lbm-suboff-tau/build_evidence_pack.py`。

## ① 案例介绍

**对象**：DARPA SUBOFF 裸艇（AFF-1 / configuration 1），回转体，L_max = 4.356 m，D_max = 0.508 m（L/D = 8.5748），WSA = 5.998 m²，ρ = 1000.0 kg/m³，ν = 1.139e-06 m²/s。

**计算案例**：TensorLBM 冻结案例 `suboff_sail_resistance`（bare_hull），lattice Re = 1000（u_lb = 0.05，τ = 0.5072），D3Q19 + MRT + 半程反弹，力管线 `standard`（erratum E2 主估计器）。

**参考**：Blasius 层流平板 Cf = 1.328/√Re，Re = 1000 ⇒ Cf_ref = 0.0419950473270361（预注册锁定，prereg.md md5 链）。

**实验锚**：DTRC 拖曳水池 Table 14（Liu & Huang 1998，CRDKNSWC/HD-1298-11 p.23），6 点 (V, R_T)，Re ≈ 1.16e7–3.54e7（湍流区）。锚等级 TRANSCRIBED-SECONDARY（C 级，主文档 WITHHELD）。

## ② 怎么做的

1. **阻力精度基准（E2）**：复用已入库 verified 案例 `suboff_sail_resistance` 的 erratum E2 判定（主估计器 `standard`，网格阶梯 {96, 112, 128}，每档 14400/16800/19200 步，末窗 1000 样本均值）。参考 Cf_ref = Blasius(Re=1000) = 0.0419950473270361。

2. **负阻力现象验证**：复用 AMR 链负阻力复现实验（`run_amr_negative_drag_repro.py`，10 臂：4 replay + 6 Re-matched），判据 R1（复现：符号匹配 + |偏差|≤10%）与 F2（证伪：≥3 个 Re-matched 臂正阻力）预声明。

3. **场量云图**：本次新跑 L=32（域 192×68×68，1500 步，CPU 8 线程），中心剖面 u_x/Cp/ω_z 云图 + 站位表。

4. **工具链**：`build_evidence_pack.py`（本脚本）从 JSON 直读数字 → matplotlib 生成图 → 注入 markdown。

## ③ 计算结果

### 表 1 · 网格阶梯阻力精度（E2，standard 估计器）

| 档 | 域 | 步数 | Cd_total | err vs Blasius | 末窗漂移 | G4 |
|---|---|---|---|---|---|---|
| L96 | 576×203×203 | 14400 | 0.0385703619 | -8.1550% | 1.7775% | PASS |
| L112 | 672×237×237 | 16800 | 0.0407686708 | -2.9203% | 0.3520% | PASS |
| L128 | 768×271×271 | 19200 | 0.0423957734 | +0.9542% | 0.1390% | PASS |

**最细档 L128**：Cd_total = 0.0423957734，err = +0.9542% vs Blasius。

### 表 2 · 负阻力现象验证（AMR 链复现）

| 臂 | 协议 | τ | u_lb | Re_coarse | D_QW（末窗） | 历史 D_QW | 符号匹配 |
|---|---|---|---|---|---|---|---|
| replay_tau_0.50036 | replay | 0.50036 | 0.05 | 23333.3 | 1.900196e-04 | -3.2000e-03 | ✗ |
| replay_tau_1.00000 | replay | 1.00000 | 0.05 | 16.8 | 5.748987e-03 | -1.5000e-03 | ✗ |
| replay_tau_1.50000 | replay | 1.50000 | 0.05 | 8.4 | 9.076536e-03 | 2.0000e-04 | ✓ |
| replay_tau_4.00000 | replay | 4.00000 | 0.05 | 2.4 | 1.921701e-02 | 4.6600e-04 | ✓ |

**R1（复现）**：FAIL — replay τ=0.50036 测得 D_QW = 1.900196e-04 vs 历史 -3.2000e-03（符号不匹配，|偏差| = 105.94% vs 10% 容差）。

**F2（证伪）**：FALSIFIED — 6/6 Re-matched 臂正阻力（需 ≥3）。

**结论**：FALSIFIED: negative drag does not reproduce under Re matching

## ④ 结果图

![网格阶梯收敛](figures/fig1_grid_ladder.png)

图 1 · 网格阶梯 Cd_total 收敛（左）与误差 vs Blasius（右）。

![负阻力验证](figures/fig2_negative_drag.png)

图 2 · 负阻力现象验证：replay 阶梯（左）与 Re-matched 臂（右）。

## ⑤ 注意点

1. **Re 不匹配**：实验锚（DTRC Table 14）在 Re ≈ 1.16e7–3.54e7（湍流区），LBM 案例在 Re = 1000（层流区）。二者 C_T 不可直接比较；阻力精度基准用 Blasius(Re=1000) 作为同 Re 参考。

2. **负阻力现象**：AMR 生产链（#278）在 τ=0.50036 测得 D_QW = -3.20e-3（负阻力），但 Re-matched 复现（6/6 臂）全部正阻力 ⇒ 负阻力病理在 Re 匹配下不复现（FALSIFIED）。历史负阻力可能源于 AMR 链的特定配置（非 Re 匹配），而非物理现象。

3. **锚等级**：DTRC 主文档 WITHHELD（离线不可得），锚为仓内二手转录（C 级），不可声称「与已发表实验基准一致」。

4. **分辨率**：L=32 场量云图仅 5.6 格艇径，壁面量（Cf/Cd）不可用；阻力精度结论引用 verified 阶梯（L=96/112/128，E2 最细层 +0.9542%）。

## ⑥ 误差判定（是否 <15%？是否 <3%？）

| 关键量 | 基准 | 误差 | <15%？ | <3%？ |
|---|---|---|---|---|
| Cd_total (L128) | Blasius Cf (Re=1000) | +0.9542% | 是 | 是 |
| Cd_total (L112) | Blasius Cf (Re=1000) | -2.9203% | 是 | 是 |
| Cd_total (L96) | Blasius Cf (Re=1000) | -8.1550% | 是 | 否 |
| D_QW (replay τ=0.50036) | 历史 -3.20e-3 | 105.94% | 否 | 否 |
| D_QW (Re-matched, 6/6) | 正阻力 | 全部正 | N/A | N/A |

**显式回答**：阻力精度（L128）err = +0.9542% < 15%（任务判据）且 < 3%（报告纪律）⇒ **PASS**。

负阻力现象：FALSIFIED（Re-matched 下不复现）⇒ **honest 结论**。

## ⑦ 场量云图状态（honest 披露）

L=32 场量云图（fig3）本次**未生成**：集群节点上 `lbm_suboff_tau_cloud_run.py` 以 RC=1 静默失败
（5 次递交均复现，run.log 仅含 `RC=1`，无 stdout/stderr 输出；本机 8 线程 30 步冒烟通过，
670 ms/step，驱动 import 与 `suboff_cad` 均 OK）。根因未定位（疑似集群节点 Python/torch 环境差异），
不粉饰、不伪造云图。外流场证据引用已入库 m4928 工件（驻点 Cp -0.05%、远场 -0.041%、质量守恒 0.022%，
均 <3%），壁面量在 L=32 不可用（艇径仅 5.6 格）的结论与 m4928 一致。
