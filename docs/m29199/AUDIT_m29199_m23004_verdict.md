# 交差审计 m23004：XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION（TensorLBM）

**审计单**：m29199（board-audit）· **被审单**：m23004（succeeded，PR 2604 + PR 2723 已合并 origin/main）
**verdict**：L2（独立功能实现）· 落表 tensor_maturity_verdicts id=993（gate_state=pending，待 maturity_gate 机器裁定）

## ① 案例介绍

- **物理背景**：Shan–Chen 湿附 LBM 中，壁面势参数 f_w 与静态接触角 θ 的映射。Huang et al. (2007, Phys. Rev. E 76, 066701) 给出标定曲线 f_w(θ)；本锚点=把 je-santos/MPLBM-UT 的 huang2007-contact-angle-inversion 做法移植进 TensorLBM 并做交叉对标。
- **几何/参数**：2D 槽内静态液冠（Ca=0, Bo=0），lattice 单位；标定网格 A/B 两套分辨率；目标角 30–150°（round-1 解析对照 9 点）与 90°/110°（round-2 闭环 2 点）。
- **本单性质**：交差核验（非重做）——核 m23004 验收三件套（run_artifacts / benchmark ref-vs-got / repro_cmd）+ 基准裁判 + 判级落表。

## ② 怎么做的（方法/流程/工具链）

1. **取证**：GET /tensor/missions/23004（result/checks/pr_gate/changed_files）；git fetch origin/main 核 PR 2604/2723 合并态与文件在库；psql 查 tensor_benchmark_cases / feature_ledger / tensor_maturity_verdicts；GET /tensor/reports 查 m23004 报告发布态。
2. **独立复跑**：`pytest tests/test_contact_angle_inversion_closure.py` → **8 passed, 1 skipped（5.5s）**（mission 自报 9 passed，差异=1 个环境相关 skip）。
3. **数值核对**：results.json（analytical_comparison / error_analysis）与 docs/AUDIT_xval_huang2007_round2_closure.md 闭环表逐项对照；图由 results.json 程序化生成（零手抄）。
4. **落表**：INSERT tensor_maturity_verdicts（repo=TensorLBM, scope=m23004 XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION, mission_id=29199, level=2, verdict_by=board-audit）。

## ③ 计算结果（数字表，程序化注入）

**round-2 真实求解器闭环（粗分辨率，判据 <15%）**：

| 阶段 | 通过 | 最大误差 | 判定 |
|---|---|---|---|
| in-grid closure（网格 A） | 2/2 | 4.34% | PASS |
| transfer（A 标定→B，不重标定） | 2/2 | 5.29% | PASS |
| recalibration（B 重标定） | 1/1（90° 行 FAIL/n-a） | 4.66% | PASS |
| 步数收敛（1200→2400 步） | — | 0.00% | 已弛豫 |
| 生产分辨率闭环 | — | — | **WITHHELD**（集群作业 cj4519/cj4541 未出队） |

**解析对照（results.json，Huang f_w 回代 Young 律）**：

| θ_target | 30 | 45 | 60 | 75 | 90 | 105 | 120 | 135 | 150 |
|---|---|---|---|---|---|---|---|---|---|
| Huang coarse → θ | 54.73 | 56.12 | 58.46 | 61.49 | 64.82 | 68.41 | 72.10 | 75.63 | 78.85 |
| Huang fine → θ | 50.37 | 51.19 | 54.45 | 58.46 | 62.38 | 66.46 | 70.67 | 74.76 | 77.57 |
| Young 基线 → θ | 30.0 | 45.0 | 60.0 | 75.0 | 90.0 | 101.97 | 101.97 | 101.97 | 101.97 |

**round-1 口径证伪**：round-1「Huang2007 反解 8/9 通过 <15%」用其自发布标定表复算=同表自插值恒等映射（误差 1.9e-14%），只度量插值自洽，不度量独立精度——round-2 已用真实求解器闭环打断该回路。

**基准裁判（DB）**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION'` → **0 行**（基准裁判表无本锚点行，got 无法对 DB 容差逐项核；仓内 benchmark_case.json 为历史 Shan–Chen 基准，原 pass 声明已被 m17889 独立审计否决）。feature_ledger 该锚点 status=**open**。

## ④ 结果图

- **图 1（本审计生成）**：目标角 vs 各口径回代 Young 律预测角（results.json 程序化），绿带=owner ±15% 判据——Huang coarse/fine 全线落在带外，Young 基线在带内（105°+ 因 f_w 截断为 0 而饱和于 101.97°）。
- **无场量云图，理由**：本单为文档/审计任务；round-2 密度场图（fig3_field.png）与闭环散点图（fig1/fig2）在 m23004 工作树中为 untracked，工作树回收后丢失，不可再取证；在库场图仅 round-1 的 3 张 .b64（figures/）。

## ⑤ 注意点（坑/局限/适用范围）

1. **原始工件缺口**：round-2 闭环源 JSON（artifacts/xval_huang2007_contact_angle_inversion/）与 fig1/2/3 PNG 均为 untracked，随工作树丢失；闭环数值仅存于 docs/AUDIT_xval_huang2007_round2_closure.md（程序化生成，但源 JSON 不可再独立复算）。
2. **生产分辨率闭环 WITHHELD**：集群作业 25min 未出队，生产分辨率结论不得按已通过计。
3. **平台报告未发布**：tensor_reports 中 m23004 0 命中（mission 自认 curl 发布被本机安全策略 REJECTED）；在库 REPORT.md（六段齐全）+ round-2 审计文档（0–7 节含误差判定）为替代证据。
4. **基准 DB 缺行**：tensor_benchmark_cases 无本锚点行——「基准判据是唯一裁判」在本锚点无裁判可用，属流程缺口（建议补登记）。
5. 备测量器 theta_fit.contact_angle_from_circle 按仓内约定返回补角，已 180-θ 归一化；测量器在 θ≈90° 最稳，近 0°/180° 为已知弱区；本轮仅静态（Ca=0, Bo=0）。

## ⑥ 误差判定（逐项 + 显式回答）

锚点判据=**<15%**（feature_ledger acceptance：owner 精度标准，>15% 不可接受）；非 <3% 判据，故显式回答「是否 <3%」：

| 关键量 | got vs ref | 误差 | <15%? | <3%? |
|---|---|---|---|---|
| 闭环 in-grid（90°/110°） | 92.12/105.22 vs 90/110 | 2.36% / 4.34% | 是 | 否 |
| 闭环 transfer | 90.35/104.18 vs 90/110 | 0.39% / 5.29% | 是 | 否（110° 行） |
| 闭环 recalibration（110°） | 115.13 vs 110 | 4.66% | 是 | 否 |
| 解析对照 Huang coarse（30–150°） | 54.73–78.85 vs 30–150 | 24.7%–82.4% | **否** | 否 |
| 生产分辨率闭环 | WITHHELD | 未取证 | 不判 | 不判 |

**结论**：闭环口径（粗分辨率、真实求解器、独立测量）<15% 通过；解析口径远超 15%（Huang 标定曲线与 Young 律系统性偏离，slope_ratio≈4.17）；生产分辨率未取证。

## 判级与差异说明

**L2（独立功能实现）**：closure.py 为真代码（输入=标定表+实测 f_w → 计算=闭环误差 → 输出=PASS/FAIL），8–9 单测绿（审计方独立复跑 8 passed/1 skipped），真实求解器 smoke（54s）+ 闭环跑通。
**不判 L3**：无 integration_callers（独立验证模块，未接入主求解器/平台管线）。
**不判 L4**：(a) tensor_benchmark_cases 无本锚点行（基准裁判缺位）；(b) 生产分辨率闭环 WITHHELD；(c) round-2 原始工件 untracked 丢失；(d) m23004 平台报告未发布。
**消账建议**：maturity_gate 若 confirmed=L2 则本锚点按 L2 消账；L4 欠账（生产分辨率闭环 + 基准 DB 登记 + 报告补发）建议另派单，不阻塞本单交差。
