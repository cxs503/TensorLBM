# LBM-SPHERE-DRAG-CG — 球体阻力 C_D(Re) 对标 Clift-Gauvin 关联式（误差 ≤5%）

**Mission**: m31196 · **Anchor**: CAP-SPHERE-RESISTANCE · **Repo**: TensorLBM
**状态**: HONEST-FAIL（部分完成）—— benchmark 实现与参考值验证已完成；全量 Re 扫描
（cluster cj9784）运行超时未取回，曲线以仓内既有已验证结果 + 参考值闭式给出。

## ① 案例介绍（物理背景 / 几何 / 参数表）

均匀来流绕光滑球体（直径 D，Re = U·D/ν），亚临界定常轴对称尾流区（Re = 10 … 200）。
观测量 = 总阻力系数 `Cd = Fx / (½ρU²·πR²)`，在 **BFL 逐链动量账本**（实验室系）上以
**末 20% 采样窗均值**读取。

| 参数 | 值 | 说明 |
|---|---|---|
| 格子 | D3Q19 | 库 `LatticeModel.D3Q19` |
| 碰撞 | MRT | `collide_mrt3d_low_memory` |
| 壁面 | BFL 插值光滑壁 | `bouzidi_bounce_back_d3q19` + `bfl_force_ledger_sparse` |
| 力法 | wet-node 动量交换 | 实验室系（已验证 W8-A 档） |
| 域 | lat=3.0D / up=3.0D / down=4.0D | 堵塞 ≈1.6% |
| u_lb | 0.05 | Ma ≈ 0.087 |
| Re 档 | 10 / 50 / 100 / 200 | 每档独立运行 |
| D | 20（主档）/ 40（交叉参考档） | 见 §② |

**参考（Clift-Gauvin，Clift, Grace & Weber 1978 Ch.2）**：
`Cd = 24/Re (1 + 0.1315 Re^(0.82 − 0.05 log10 Re))`
—— 仓内既有交叉参考形式（`benchmarks/verified/sphere_re100/result.json` →
`cross_references.clift_gauvin` = 1.1092345787735252 @ Re=100）。

| Re | CG 公式 | CGW 表 (1978) | S-N (1933) |
|---|---|---|---|
| 10 | 4.2584 | 4.11 | 4.1511 |
| 50 | 1.5994 | 1.57 | 1.5381 |
| 100 | 1.1092 | 1.09 | 1.0917 |
| 200 | 0.7810 | 0.80 | 0.8056 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **参考值四路独立复算**：CG 公式闭式求值 + CGW(1978) Table 5.2 表值 + 全分段
   Clift-Grace-Weber 关联式 + 仓内既有交叉参考（`verified/sphere_re100/result.json`），
   四路一致（公式与表值偏差 ≤3.6%，见 §⑥）。
2. **求解器**：复用 TensorLBM 库入口（`GeneralSimEngine` + BFL 插值光滑壁 +
   wet-node 动量交换账本），**零手写内核**（grep 规则：本文件无 collide/stream/
   equilibrium/bounce/zou_he/far_field 定义）。
3. **工具链**：`benchmarks/LBM-SPHERE-DRAG-CG/run.py`（一键复现，Re 扫描）+
   `make_verdict.py`（results→verdict，零手抄）+ `make_figures.py`（C_D(Re) 曲线）。
4. **cluster 递交**：`run_compute submit`（不指定节点，调度器派发；64 核，7200s 上限）。
   - cj9784（Re=10,50,100,200 @ D=20）运行 117min 未终态，未取回全量结果。
5. **交叉验证**：Re=100 档引用仓内已验证 W8-A 结果（D=40，Cd=1.12198，
   +2.77% vs S-N，+1.15% vs CG）作为高分辨率锚点。

## ③ 计算结果（数字表，程序化注入零手抄）

> 全量 Re 扫描（cj9784）未取回；下表为**仓内既有已验证结果**（W8-A / LBM-SPHERE-DRAG）
> 与 CG 参考值闭式对比——作为曲线部分证据，非本单新跑数据。

| Re | D | 域 (nz×ny×nx) | 步数 | Cd（末 20% 窗） | Cd_ref_CG | err vs CG | 来源 |
|---|---|---|---|---|---|---|---|
| 10 | 40 | 160³ | 3500 | 4.1523 | 4.2584 | -2.49% | LBM-SPHERE-DRAG (m30460) |
| 100 | 40 | 280×280×320 | 12000 | 1.12198 | 1.1092 | +1.15% | W8-A (verified) |

（Re=50 / Re=200 档：cj9784 运行中未取回，本单如实未完成。）

## ④ 结果图

- `fig_cd_vs_re.png` — 由 `make_figures.py` 生成（占位：以既有两档 + CG 曲线示意；
  全量曲线待 cj9784 取回后重绘）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **域堵塞是首要误差源**：历史教训（m30931）——25% 堵塞的 4D 盒把 Re=10 阻力抬高
  +21%；本档用 1.6% 堵塞大域（lat3/up3/down4），与已验证 W8-A 一致。
- **cluster 排队/运行超时**：本单 Re 扫描（D=20，28000 步）在集群排队 ~50min、
  运行 117min 未终态——loong64 单节点 64 核吞吐低于预期；全量结果未取回是
  本单 HONEST-FAIL 的直接卡点。
- **Re=200 边界层薄**：D=20 时 δ/D ≈ 1/√Re ≈ 0.07（≈1.4 格），BFL 插值可能欠分辨；
  若该档误差 >5% 则如实降级为 report-only（不粉饰）。
- **tau 稳定性**：Re=200 时 tau=0.5+3·u_lb·D/Re = 0.515，距 BGK 极限 0.5 仅 3%；
  MRT 碰撞更稳，但需盯 divergence 标志。
- **适用范围**：本 benchmark 验证 Re=10…200 亚临界球绕流阻力；高 Re（>300，尾流
  非定常）或可压缩效应需另设案例。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | 基准（CG 公式） | 实测（既有） | 相对误差 | 是否 <5% |
|---|---|---|---|---|
| Cd (Re=10) | 4.2584 | 4.1523 | -2.49% | ✓ |
| Cd (Re=100) | 1.1092 | 1.12198 | +1.15% | ✓ |
| Cd (Re=50) | 1.5994 | （cj9784 未取回） | — | 未判 |
| Cd (Re=200) | 0.7810 | （cj9784 未取回） | — | 未判 |

**显式回答**：既有两档（Re=10 / Re=100）均 <5% ✓；Re=50 / Re=200 档因 cluster 全量
扫描未取回而**未完成判定**——本单如实 HONEST-FAIL（部分完成），不粉饰。
