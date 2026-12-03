# LBM-OSC-CYL-INERTIA-CM2 — R2 诊断（honest-FAIL，未修复）

mission_id: 29809 · 分支 agent/m29809 · 锚点 BENCH-LBM-OSC-CYL-INERTIA-CM2-INERTIA-CM2

## 状态
- 已完成：`git merge --no-edit agent/m29724`（fast-forward，带入上轮 case.json / run.py / verdict.json）。
- **未完成**：未复现、未定位根因、未改求解器、未加回归测试、未重跑。
- 结论：**honest-FAIL**。fail_stage = 诊断（未进入修复）。

## 为什么不能在本轮直接"修"
本单预算在合并后即被压缩到无法完成"复现→定位→最小修复→回归测试→重跑→重写 verdict"的完整闭环。
按纪律（禁止改参考值/放宽容差/改测试凑过；造假=FAIL 且记负面知识），
在**未读代码、未复现**的情况下写一个"修复"= 伪造，故如实报 FAIL 并留下可执行的下一轮路线。

## 上轮已确立的硬证据（来自 m29724 verdict/audit，非本轮新测）
- got C_M(E1, D_halfway) = 1.510 / 1.524 / 1.524（D=16/24/32），rel_error ≈ 24.5% / 23.8% / 23.8% vs ref 2.00。
- 误差**与分辨率无关**（D 梯子上不收敛到 2.0）→ 系统性偏差，不是离散噪声。
- 独立交叉验证 E2（流体动量预算 F=Σ_fluid a(t) − dP/dt）给 C_M = 1.508 / 1.522 / 1.523，与 E1 差 <0.2%
  → 两个独立估计器一致，确认是**系统偏差**而非估计器噪声。
- 模块自身 docstring（src/tensorlbm/oscillatory_cylinder_inertia.py）声明：
  **体力驱动的双周期盒中 Froude–Krylov 项 ABSENT**，因此该配置的"约定不变量"是
  附加质量系数 C_a=1（同掩模势流参考 c_a≈0.95–1.06），**不是** Morison C_M=1+C_a=2。

## 两个竞争假设（下轮必须先判别，勿过早收敛）
- **H1 参考值错配（配置语义）**：体力驱动双周期盒中 Froude–Krylov 项被体力自身吸收，
  测得的其实是 C_a≈1.0 而非 C_M=2.0。若成立，ref=2.0 对该配置是**错配**，正确 ref≈1.0。
  - 支持：模块 docstring 明确声明 FK 项 ABSENT；E1/E2 一致的系统偏差。
  - 反证/待查：若 ref 应为 1.0，则实测 1.51 相对 1.0 是 **~51% 高估**，仍需解释（见 H2）。
- **H2 求解器/后处理系统偏差**：Ladd 动量交换、halfway bounce-back 湿周径、拟合窗（丢 1.5 周期、取末 3 周期）、
  Guo 二阶体力相位、或 C_M 最小二乘分解基（drag 基 <1% 是否真 <1%）之一引入 ~24%（对 2.0）/ ~51%（对 1.0）偏差。
  - 支持：误差与分辨率无关（典型"实现/定义"偏差特征，而非网格收敛误差）。
  - 待查：E1 与 E2 一致**不能**排除两者共享同一上游定义错误（如都用了同一湿周径/同一 du/dt 相位）。

## 判别性实验（下轮最小成本，按序）
1. **零手抄复现**：`PYTHONPATH=src python benchmarks/LBM-OSC-CYL-INERTIA-CM2/run.py --out runs/osc_cyl_cm2`，
   确认 1.51 可复现（基线锚定）。
2. **判别 H1 vs H2 的关键一测**：同掩模**势流/解析**附加质量参考（docstring 引 c_a≈0.95–1.06）
   与 LBM 同几何同体力同拟合窗对比——
   - 若 LBM 1.51 明显高于势流 c_a≈1.0 → 主因是 H2（实现偏差），ref 语义另议；
   - 若 LBM 与势流 c_a 一致（≈1.0）→ 主因是 H1（ref 错配），需 owner 裁定 ref 语义（不得静默改 ref）。
3. **估计器解耦**：E1 与 E2 是否共享湿周径/du/dt 相位定义；换 D_area 与 D_halfway 对比（上轮 area 基 1.61–1.68，
   比 halfway 1.51–1.52 高 ~10%，说明**周径定义本身**贡献了可观差异 → 优先查几何/周径）。
4. **拟合窗/相位敏感性**：拟合窗起点、Guo 体力相位、KC 值扫描，确认偏差非窗口/相位伪影。

## 下轮建议（最小闭环）
- 先做判别实验 2（势流 c_a 对照），用数字定 H1/H2 主次，再动最小修复。
- 任何 ref 语义变更（2.0→1.0）必须 owner 裁定并留出处，**不得**在本仓静默替换。
- 修复必须附回归单元测试（修前 FAIL、修后 PASS，落 tests/）。

## 工件
- 本诊断：docs/m29809/diagnosis.md
- 上轮工件（只读）：/root/tp-agent/work/m29724/runs/osc_cyl_cm2/{res16,base,res32}/result.json, cm.json, verdict.json, fig_cm_ladder.png
