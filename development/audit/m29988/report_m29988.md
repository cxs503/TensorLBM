# m29988 交差审计：m29970 CASE-MCMP-LAPLACE（L4 核验）

## ① 案例介绍（审计对象 / 物理背景 / 参数表）

**被审单**：m29970（CASE-MCMP-LAPLACE · 算例池 · 多组分静滴 Laplace 定律 · TensorLBM，已 succeeded）。
本单为**交差核验**（非重做）：独立取证 m29970 的交付三件套（run_artifacts / benchmark ref vs got / repro_cmd），
对照平台基准判据逐项核验，并给出 L0–L5 级别裁定。

**物理**：周期域内两组分（组分 1 液滴 / 组分 2 环境相）构成静止圆滴，界面张力 σ 使滴内压力高于环境；
二维圆滴（单位深度圆柱面）满足 Young–Laplace 律 `Δp = σ / R`。

**参数表**（`run_case.py::PROTOCOL`，运行前固定）：

| 参数 | 值 |
|---|---|
| 耦合常数 G12 | -2.5 / -2.75 / -3.0 |
| 初始半径 R_init | 12 / 16 / 20 / 24 |
| 主网格 n | 96 |
| 液滴/共存步数 | 12000 / 12000 |
| 平板界面 ny×nx | 192×8，20000 步 |
| τ | 1.0 |
| 判据容差 | <5%（tensor_case_pool id=16 注册 tol_policy） |

## ② 怎么做的（审计方法 / 流程 / 工具链）

**独立取证**（不依赖被审单自述）：
1. 读 m29970 工作树 `docs/m29970/report_m29970.md`、`benchmarks/case_pool/mcmp_laplace/maturity_evidence.json`、`artifacts/summary.json`；
2. 逐项核验三件套：**run_artifacts**（4 个工件 git-tracked 且非空）、**benchmark ref vs got**（27 行，与 summary.json 逐位对账）、**repro_cmd**（`run_case.py --quick` 冒烟实测可执行）；
3. **基准裁判**：`SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='CASE-MCMP-LAPLACE'` → **无行**；`tensor_case_pool` → id=16（case_code=MCMP-LAPLACE，tol_policy=<5%）存在但 status='dispatched'；
4. **独立复算**：`pytest` 三测试文件 21 passed；`run_case.py --quick --jobs 2` → `tol_family_pass=true, max_rel_err_law=2.5%`（54s）；
5. **报告六段核验**：①-⑥ 齐全（已发布 id=27355），但发现 ③ 段「逐半径」表**列映射错误**（详见 ⑤）。

**工具链**：psql（tensorplatform 只读）、pytest、run_case.py（--quick 冒烟）、maturity_gate.py::judge（机器复核模拟）。

## ④ 结果图

* `figures/audit_m29970_findings.png` —— Panel A：Laplace 半径无关性验证（σ_i=Δp·R 对 σ_fit 全部 <5%）；
  Panel B：报告「逐半径」表 rel_err 列缺陷（-2054% 为 Route-B 数据误标，真实 Laplace 误差 1.7%）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

* **报告缺陷（material）**：`docs/m29970/publish_report.py` 第 105–108 行用 `per_point` 的 `rel_err`/`within_tol`
  （**Route B 机械张量**跨路线误差：-20.54 分数 = -2054%）填充「逐半径 σ_i vs σ_fit」表，导致该表显示
  -2054%/-2106%/-2124%/-2139% 且全 ❌，**与同段「主判据」表（4/4 ✅，max 2.54%）和 ⑥ 段（1.71%/0.91%/1.80%/2.54% ✅）矛盾**。
  根因=列映射错误（应取 `per_case_rel_err`/`point_errors_5pct`），非数据造假——底层 summary.json / maturity_evidence.json 数值正确。
* **基准注册缺口**：`CASE-MCMP-LAPLACE` 不在 `tensor_benchmark_cases`（任务指定「唯一裁判」表），仅在 `tensor_case_pool`
  （id=16，status='dispatched' 未置 passed）。got 值（max 2.54%）在 case_pool 注册 <5% 容差内，判据满足但注册状态待闭合。
* **绝对 σ 锚（honest negative）**：σ_EOS/KB 与 Δp·R 无任何独立点落在 ±5%（0/12，-68~-69%）——本库总力为纯梯度力、
  表面张力是格点尺度效应；Laplace **半径无关性**判据（对公共倍数误差免疫）不受影响，仍成立。
* **局限**：本机无外网，教材/手册原始页码不可核验；`--quick` 冒烟用 n=64（非验收 n=96），仅证入口可执行。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 实测 | 相对误差 | <5% |
|---|---|---|---|---|
| max_rel_err_law（G=-2.5） | 5% 门 | 2.54% | — | ✅ |
| max_rel_err_law（G=-2.75） | 5% 门 | 1.75% | — | ✅ |
| max_rel_err_law（G=-3.0） | 5% 门 | 1.76% | — | ✅ |
| 逐点 σ_i vs σ_fit（G=-2.5, 4 点） | 5% 门 | 1.71/0.91/1.80/2.54% | — | ✅ 4/4 |
| 绝对 σ 锚（σ_dpR vs σ_EOS） | 5% 门 | 0/12 点 | -68~-69% | ❌（honest FAIL） |

**显式回答**：主判据（Laplace 律半径无关性）**全部 <5%**（最大 2.54%），基准验证成立；绝对 σ 锚 **0/12 点**，
如实判 FAIL（honest negative，与第 1/2/3 轮一致）。**裁定：L4（基准验证：完整算例+误差分析+可复现）**——
L5 未主张（无 external_anchor 文献锚）；报告「逐半径」表为渲染缺陷，建议修复 `publish_report.py` 列映射。
