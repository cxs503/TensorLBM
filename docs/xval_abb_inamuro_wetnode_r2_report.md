# XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE — Inamuro 反反弹湿节点边界条件交叉对标

**锚点**: `XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE` · **仓**: TensorLBM · **单**: m29704（返修轮2）
**判据**: 对标误差 <15%（owner 精度标准）· **结论**: **PASS**（Poiseuille 1.39–5.84% / Couette 0.25–0.97%，三分辨率均 <15%）
**运行**: 集群 cj7105（cluster_jobs.id=7105，node n330，rc=0）+ 本机 `--quick` 档

---

## ① 问题设定 + 基准出处

**物理问题**：二维平面通道流，上下壁面为 *湿节点*（wet node）Dirichlet 速度边界。
- **Poiseuille**：体力驱动（Guo 体力），上下壁静止，x 方向周期。
- **Couette**：下壁以 `u_w=0.05` 运动、上壁静止，无体力。

**解析基准（ref）**：
- 平面 Poiseuille：`u(y) = g·y·(H−y)/(2ν)`，`u_max = g·H²/(8ν)`。
- 平面 Couette：`u(y) = u_b·(1 − y/H)`。
- 出处：标准流体力学解析解（White *Viscous Fluid Flow* 等）；通道水力学宽度 `H = ny−1`（ABB 壁面落在节点平面，偏移 0）。

**方法出处（external_anchor）**：
- Inamuro, Yoshino & Ogino (1999)：反反弹（anti-bounceback, ABB）湿节点规则。
- Krüger et al., *The Lattice Boltzmann Method: Principles and Practice*, ch. 8（"anti-bounceback" / Inamuro 边界条件）。
- OSS 参考实现 `lbm-principles-practice/code`（MIT 许可）：`chapter8/film_antibb.cpp:152-205`、`chapter8/film_inamuro.cpp:157-215`、`chapter5/couette_wetnode.m:111-146`。

**ABB 规则**（壁节点 `x_b`，内法向 `n`，对所有 `c_i·n>0` 方向）：
```
f_i(x_b, t+1) = −f_opp(i)^(post)(x_b, t) + 2·w_i·ρ_w·S_i(u_w)
S_i(u_w) = 1 + (9/2)(c_i·u_w)² − (3/2)|u_w|²      (closure="exact"，默认)
```
`exact` 闭式精确复现壁节点处 `f_i^eq(u_w)`（`f_i^eq + f_opp^eq = 2w_iρ(1+(9/2)(c_i·u)²−(3/2)|u|²)`），故 Dirichlet 值无偏置；线性化 `S_i=1+3(c_i·u_w)` 留 `O(u_w)` 壁速偏置（实测过冲 `u_w/3`）。

## ② 方法与实现

**实现文件（impl_files，非占位）**：
- `src/tensorlbm/boundary/antibb_wetnode.py`（340 行）：`apply_antibb_wetnode` / `antibb_unknown_mask` / `wall_density_from_fluid` / `bottom_top_normals`，后端无关（纯 `torch.where`，无 host/device 搬运），D2Q9 默认。
- `src/tensorlbm/boundary/antibb_channel_benchmark.py`：自包含 D2Q9 BGK 验证 harness（Guo 体力 + 周期 x + 三种壁规则 antibb/halfway/force_corrected_nebb + 解析参考 + 误差度量）。
- `src/tensorlbm/boundary/antibb_channel_driver.py`（**本单新增**）：**生产集成驱动** `AntibbChannelSolver`，复用主求解器生产流核 `tensorlbm.solver.stream` + ABB 规则，支持 Dirichlet 壁速 + Guo 体力。

**入口（entry）**：`benchmarks/cross_validation/antibb_wetnode_m29704/tools/run_antibb_wetnode_verification.py`（验证研究驱动，`--quick`/全量两档）。

**关键代码指针**：
- ABB 规则主体：`antibb_wetnode.py::apply_antibb_wetnode`（`injected = −f_post[opposite] + rho_term·source`，`torch.where(unknown, injected, f_streamed)`）。
- 生产集成：`antibb_channel_driver.py::AntibbChannelSolver.step`（macroscopic → 壁速处方 → BGK 碰撞（含 Guo 半力修正）→ `tensorlbm.solver.stream` → `apply_antibb_wetnode`）。
- 碰撞壁速处方：湿节点携带 Dirichlet 速度必须在碰撞平衡态用处方值（否则 Dirichlet 值永不施加，实测漂移 `u_w→0.375`，见 ⑥）。

## ③ 参数表（无量纲数完整）

| 参数 | 值 | 说明 |
|---|---|---|
| 格子 | D2Q9 | `c_s²=1/3` |
| 碰撞 | BGK | `τ=0.8`（主档）；τ 扫描 0.6–1.5 |
| 运动粘度 ν | 0.1 | 格子单位，`τ=3ν+0.5` |
| 流道宽度 H | ny−1 = 16 / 32 / 64 | ABB 壁在节点平面（偏移 0） |
| 流向格数 nx | 4 | 流 x 不变 |
| Poiseuille u_max | 0.02 | `g=8ν·u_max/H²` |
| Couette u_w | 0.05 | 下壁速 |
| Mach（Poiseuille） | 0.02/0.577 = **0.035** | 低马赫 |
| Mach（Couette） | 0.05/0.577 = **0.087** | 低马赫 |
| Re（Poiseuille, ny=17） | 0.02·16/0.1 = **3.2** | 层流 |
| Re（Couette, ny=17） | 0.05·16/0.1 = **8.0** | 层流 |
| 稳态判据 | max\|u(t)−u(t−500)\|<1e-12 | 自适应停步 |

## ④ 对照表（逐项 ref vs got + 误差，判据逐条）

**主结果（ABB 湿节点 vs 解析，三分辨率；读自 `artifacts/antibb_wetnode_verification.json`，零手抄）**：

| 工况 | ny | L2 相对误差 | u_max got | u_max ref | 拟合壁偏移 | 步数 | <15%? |
|---|---|---|---|---|---|---|---|
| Poiseuille | 17 | **5.842%** | 0.019119 | 0.020000 | −0.178 | 6500 | ✅ |
| Poiseuille | 33 | **2.832%** | 0.019580 | 0.020000 | −0.169 | 24000 | ✅ |
| Poiseuille | 65 | **1.393%** | 0.019795 | 0.020000 | −0.165 | 89500 | ✅ |
| Couette | 17 | **0.970%** | 0.047321 | 0.046875 | −0.160 | 6500 | ✅ |
| Couette | 33 | **0.493%** | 0.048674 | 0.048438 | −0.160 | 24500 | ✅ |
| Couette | 65 | **0.248%** | 0.049340 | 0.049219 | −0.160 | 91000 | ✅ |

**对照：halfway bounce-back（同网格，证明 ABB 更准）**：

| 工况 | ny | halfway L2 误差 | ABB L2 误差 | ABB 更准? |
|---|---|---|---|---|
| Poiseuille | 17 | 21.699% | 5.842% | ✅（3.7×） |
| Poiseuille | 33 | 11.671% | 2.832% | ✅（4.1×） |
| Poiseuille | 65 | 6.058% | 1.393% | ✅（4.3×） |
| Couette | 17 | 4.291% | 0.970% | ✅（4.4×） |
| Couette | 33 | 2.223% | 0.493% | ✅（4.5×） |
| Couette | 65 | 1.130% | 0.248% | ✅（4.6×） |

**壁速 Dirichlet 施加（Couette，壁节点 ux vs 处方 0.05）**：got 0.04987（ny=33 档），相对误差 0.26% ✅

**闭式敏感性（Couette 判别器）**：

| closure | L2 误差 | 壁节点 ux | 说明 |
|---|---|---|---|
| exact（默认） | 0.493% | 0.04987 | 无偏置 ✅ |
| linear | **53.221%** | 0.06327 | `O(u_w)` 过冲 `u_w/3` ❌（>15%，如实记录） |
| none | 0.493% | 0.04987 | 零速壁负控 |

**生产集成驱动交叉核对**（`AntibbChannelSolver`，走主求解器 `stream` 核）：
Poiseuille ny=17 L2 误差 **5.8420%**，与验证 harness 的 5.842% **逐位一致** → 集成路径正确。

**判据逐条**：
- [x] Poiseuille L2 误差 <15%（5.84% / 2.83% / 1.39%，三分辨率）
- [x] Couette L2 误差 <15%（0.97% / 0.49% / 0.25%，三分辨率）
- [x] 壁速 Dirichlet 在壁节点施加（0.26%）
- [x] 均匀流+匹配壁速 = 精确不动点（exact 闭式 max_ux_err = 1.4e-17，机器精度）
- [x] 生产集成驱动复现 harness 结果（5.8420% vs 5.842%）
- [x] ABB 在全部 6 个（工况×分辨率）点均比 halfway bounce-back 更准

## ⑤ 收敛性与参数敏感性

**网格收敛（三分辨率，Poiseuille ABB）**：
- ny=17 → 5.842%，ny=33 → 2.832%，ny=65 → 1.393%。
- 收敛阶：17→33 ≈ **1.09**，33→65 ≈ **1.05**（近一阶，符合 ABB 边界精度预期）。
- Couette ABB：0.970% → 0.493% → 0.248%（同阶收敛）。

**壁位置敏感性（τ 扫描，ny=17）**：

| τ | ABB 拟合偏移 | halfway 拟合偏移 | ABB err@0 |
|---|---|---|---|
| 0.6 | −0.261 | −0.479 | 8.52% |
| 0.8 | −0.178 | −0.249 | 5.84% |
| 1.0 | **−0.010** | **−0.010** | 0.35% |

τ→1（高粘极限）两规则壁位置重合（偏移→0）；低 τ 时 ABB 偏移始终比 halfway 更贴近节点平面（"壁在节点上"的定量陈述）。

**闭式敏感性**：`exact` 闭式无偏置（0.49%），`linear` 闭式 `O(u_w)` 过冲（53%，壁速 0.063 vs 0.05）—— 证明测试对闭式选择敏感，非平凡通过。

## ⑥ 失败模式与工件

**失败模式（负控/消融，证明研究测的是边界条件本身）**：
1. **无壁规则负控**（`wall_mode=none` 且碰撞不处方壁速）：强制通道失稳，u_max 0.125（解析 0.02），L2 误差 **735%** —— 无壁规则则体力无平衡，流场失控。
   - *本单修复的缺陷*：原负控仅设 `wall_mode=none` 但保留碰撞壁速处方（`prescribe_wall_in_collision=True` 默认），碰撞仍钉住湿节点速度 → 通道平衡到 Poiseuille（5.8%，与 ABB 基线不可区分），负控失效。修复：真负控须同时 `prescribe_wall_in_collision=False`。
2. **碰撞消融**（ABB 规则在但碰撞不处方壁速）：壁节点速度漂移 `u_w→0.375`，L2 误差 2392% —— Dirichlet 值必须在碰撞平衡态处方，否则永不施加。
3. **linear 闭式**：`O(u_w)` 壁速过冲（53%）—— 线性化闭式对运动壁不可用。

**工件（run_artifacts，真实运行产物，集群 cj7105）**：
- `artifacts/antibb_wetnode_verification.json`（全部数字 + provenance：git_commit/python/torch/platform/cluster_job）
- `artifacts/antibb_wetnode_verification.png`（验证图）
- `artifacts/fig_profiles.png`（速度剖面 vs 解析，三分辨率）
- `artifacts/fig_convergence.png`（网格收敛 + 壁位置）

**repro_cmd**：
```
PYTHONPATH=src python3 benchmarks/cross_validation/antibb_wetnode_m29704/tools/run_antibb_wetnode_verification.py --quick   # 本机 ~10s
PYTHONPATH=src python3 benchmarks/cross_validation/antibb_wetnode_m29704/tools/run_antibb_wetnode_verification.py           # 全量 ~14min（集群 cj7105，rc=0）
PYTHONPATH=src python3 -m pytest tests/test_antibb_wetnode.py tests/test_antibb_channel_driver.py -q
```

**测试**：`tests/test_antibb_wetnode.py`（24 项）+ `tests/test_antibb_channel_driver.py`（4 项，本单新增）全绿。
