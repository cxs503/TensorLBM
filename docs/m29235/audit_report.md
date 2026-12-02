# m29235 交差核验：m23051 CASE-RT-INSTABILITY-ATWOOD（TensorLBM）→ L4

> 审计席：board-audit（m29235，2026-12-02）· 对象：m23051（succeeded，PR#2725 merged，commit 68820bcb6）
> 基准裁判：tensor_benchmark_cases 无该锚点行 → 回退到仓内预注册判据（±15% 线性 σ 门、±15% 终端 Fr 门）
> verdict 落表：tensor_maturity_verdicts id=1010（level=4，verdict_by=board-audit）

## ① 案例介绍（物理背景 / 几何 / 参数表）

二维单模 Rayleigh–Taylor 不稳定性，Atwood 数 A = (ρ₁−ρ₂)/(ρ₁+ρ₂) = 1/2（锚定值：单模 RT 中非线性最早介入的工况，(1−A)/(1+A) = 1/3）。重流体在上、轻流体在下，界面给单模扰动（波长 λ，初始幅值 a₀ = 0.01λ），判据量 = 界面尖峰侧小振幅增长率 σ（a(t) = a₀e^{σt}）与非线性终端速度（Froude 数 Fr）。

| 量 | 参考例取值 | 说明 |
|---|---|---|
| A | 0.500 | 题设锚定 |
| 网格 λ | 64（阶梯 96/128） | 每波长格数 |
| 界面厚度 δ | 2.0 cell（kδ = 0.196） | Allen–Cahn 平衡厚度 |
| g（lattice） | 2.0e-4 | Ma 约束下取值 |
| ν | 0.0050（τ = 0.515） | 黏性色散比 σ_visc/σ_inv = 0.9847 |

参考值谱系：Tryggvason–Scardovelli–Zaleski 2011（DOI 10.1017/cbo9780511975264，Crossref 书目记录 sha256 锁定于 ref/sources/crossref_tryggvason_2011.json）；数值参考全部由闭式公式在代码内求值（Chandrasekhar 1961 §92 等黏度 RT 增长率；Layzer–Goncharov C=1 二维终端速度），零手抄。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

m23051 的定位 = 对已在树内的算例主体（m20058 建）做**独立复核 + 补验证欠账 + 修缺陷**，不重跑既有结论。审计席（本单）的核验路径：

1. **取证**：读 m23051 result（tensor_dev_missions）→ 核 PR#2725 已 merged → 在 main 工作树逐项核工件存在性。
2. **独立复算**：`python3 -m pytest tests/test_rt_atwood_case_bundle.py -q` → **6 passed**（本席实跑）；`python3 verify/audit_bundle.py` → 11 项独立复核（从 history.csv 用独立最小二乘路径重推 σ 与 Fr，再对 case.json 与闭式参考）。
3. **基准裁判**：`SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='CASE-RT-INSTABILITY-ATWOOD'` → **0 行**（基准未登记平台表）→ 回退仓内预注册判据逐项核 got 数值。
4. **报告六段**：核 REPORT.md ①–⑥ 齐全（另有 m23051 增补节）。
5. **落表**：verdict 写入 tensor_maturity_verdicts（id=1010），maturity_gate 自动裁定。

工具链：TensorLBM 仓内求解器 `tensorlbm.rayleigh_taylor`（Boussinesq 双层 D2Q9，复用不另起炉灶）+ 驱动 run_case.py（7 例参数化）/ run_simladder.py（相似性阶梯）+ 独立审计 verify/audit_bundle.py + 程序化报告 make_report.py。

## ③ 计算结果（数字表，程序化注入零手抄）

独立审计 bundle（verify/audit_bundle.py，本席 2026-12-02 实跑，收敛态）：

| id | 检查 | 值 | 状态 |
|---|---|---|---|
| A0 | 闭式参考 vs ref_lock.py | rel_dev = 0.0 | OK |
| A1 | 线性 σ 从 history.csv 独立重推（主窗） | 2.77247256322754e-3（与 case.json 逐位一致，rel_dev 0.0） | OK |
| A2 | 终端 Fr 从前沿史独立重推（τ∈[4,6]） | 0.5955839123635018（vs case.json rel_dev 1.5e-6%） | OK |
| A3 | 终端门 vs Layzer–Goncharov C=1 | +5.56%（门 ±15%） | PASS |
| A4 | C_eff = 1/(πFr²) 自洽 | 0.897355 | OK |
| A5 | 格子马赫数 | 0.548258 | OK |
| A6 | Boussinesq 前沿对称 \|h_bub−h_spk\|/max | 3.9e-4 | OK |
| A7 | 窗内速度单位一致性 | 1.0 | OK |
| A8 | F4「非线性速度不可测」旧论断 vs 后续工件 | 1.0 | **STALE（如实标记）** |
| A9 | kξ→0 锐界面残差外推（W, P） | W=−5.53%，P=−3.28% | OK（未达 3% 平台标准，在 15% 算例门内） |
| A10 | REPORT.md 百分比数字溯源 | 42 引 / 0 未溯源 | OK |

主判据（预注册 ±15%）：σ_sim = 2.7725e-3 vs σ_visc = 3.0855e-3 → **−10.14% PASS**；终端 Fr = 0.595584 vs Fr_LZ(C=1) = 0.564190 → **+5.56% PASS**。

## ④ 结果图

`figures/audit_ref_vs_got.png`（make_audit_figure.py 从 case.json 工件程序化生成，零手抄）：
- 面板 A：10 个在树算例 σ_sim/σ_visc 比值，全部落在 ±15% 门带内（−10.1% ~ −13.4%）；
- 面板 B：终端 Fr 参考臂（S_ref，Ma=0.548，+5.56%）vs 半重力证伪臂（S_mach，Ma=0.366，−4.85%）——Mach 污染对照（late_l096 臂 Ma=0.879 时 Fr 误差 +38.8%，见 artifacts/late/ma_confound.md）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **tensor_benchmark_cases 无该锚点行**：基准裁判回退到仓内预注册判据；建议后续把 σ_visc 与 Fr_LZ(C=1) 两条参考登记进平台基准表。
2. **tensor_reports 无 m23051 报告行**（report_owed=TRUE）：仓内 REPORT.md 六段齐全，但平台报告欠账仍在（守望线会派补报单）。
3. **simladder 5 臂只落 2 臂**（S_ref、S_mach）：cj4553/cj4554 提交时仍 queued，终端速度结论目前是**单点 PASS**（+5.56%），且存在 31% 级 Mach 污染邻点——相似性阶梯未闭环。
4. **A8 STALE**：REPORT.md 旧 F4 论断已被后续工件推翻，审计如实标记（honest flag，非粉饰）。
5. **A9**：kξ→0 外推残差 W=−5.53%/P=−3.28%，未达 3% 平台标准（在 15% 算例门内）——锐界面极限尚有未消残差。
6. **run_case.py --aggregate 有 c["fr_lz"] 键名 bug**（m23051 已声明遗留）；audit_bundle.py 的 A10 扫描含自身上一轮输出（自引用），重跑一次即收敛（本席实测两轮收敛）。
7. 10 例主套件的 artifacts/runs/ 未入库（仅参考例与 kδ/simladder/late 工件在树）：§④ 表数字经 A10 溯源到在树工件（42/42），但主套件原始 case.json 不在树内，属可复现性弱项。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | got | ref | 误差 | 判据 | 是否 <3% |
|---|---|---|---|---|---|
| 线性增长率 σ（主判据） | 2.7725e-3 | 3.0855e-3（Chandrasekhar 1961 §92 闭式） | −10.14% | ±15% 预注册门 | **否**（−10.14% ≥ 3%；在 15% 算例门内 PASS） |
| 终端 Fr（次级门） | 0.595584 | 0.564190（Layzer–Goncharov C=1） | +5.56% | ±15% 预注册门 | **否**（+5.56% ≥ 3%；在 15% 算例门内 PASS） |
| kξ→0 残差（诊断，不设门） | W=−5.53% / P=−3.28% | 0（锐界面极限） | 见左 | 3% 平台标准 | **否**（均未达 3%） |

显式回答：**关键量误差均不小于 3%**（−10.14% / +5.56% / −5.53% / −3.28%），但全部落在该算例预注册的 ±15% 门内 → 按算例判据 PASS；按 3% 平台标准则不达。两把尺子都如实报。

## 判级结论

**L4（基准验证：完整算例 + 误差分析 + 可复现）**。
- L2 ✓ 真代码输入→计算→输出（run_case.py / run_simladder.py / ref_lock.py）；
- L3 ✓ 接入仓内主求解器 tensorlbm.rayleigh_taylor（复用不 fork）；
- L4 ✓ 完整算例（10 例套件 + 相似性阶梯 + kδ 支臂 + late 支臂）、逐项误差分析（闭式参考 + 独立重推）、可复现（tests 6/6 本席实跑绿、audit bundle 可重跑、repro_cmd 文档化）；
- L5 ✗ 属既有求解器之上的验证/审计 bundle，非新科研工程能力。

降级/返修触发项（不改变 L4 判定，但 gate 复核时注意）：平台基准表缺行、平台报告欠账、simladder 未闭环、--aggregate 键名 bug。
