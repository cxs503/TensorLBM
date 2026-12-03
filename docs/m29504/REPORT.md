# 交差审计 m18750（XVAL-LBM-THUEREY-VOF-MASS-EXCHANGE）——verdict L3 落表

mission 29504 · board-audit · 2026-12-02 · 对象 mission 18750（TensorLBM，succeeded，PR#2327 已并 main）

## ① 案例介绍（审计对象与物理背景）

m18750 是锚点 `XVAL-LBM-THUEREY-VOF-MASS-EXCHANGE` 第 2 轮（前轮 m18451 honest-FAIL）。
物理问题：自由面 LBM（Körner 2005 / Thürey 2007 系）中 INTERFACE/INTERFACE 质量交换
链路的选择器（何时"死链"）必须保持严格反对称 `+dm/-dm` 配对，否则自由面质量守恒
`I = Σρ_LIQUID + Σm_INTERFACE` 退化为账目巧合。该单交付：4 条 I/I 选择器
（repo/pair_symmetric/koerner/oss）接入主求解器 `koerner_step_2d`，并以
Martin & Moyce 1952 闸门溃坝（14 个数字化点）做积分对标。

## ② 怎么做的（审计流程）

1. 查 `tensor_dev_missions` id=18750：status=succeeded，result 含 checks/pr_gate（PR#2327 merged）。
2. 查 `tensor_benchmark_cases` WHERE anchor_slug='XVAL-LBM-THUEREY-VOF-MASS-EXCHANGE' → **0 行**。
3. 定位交付物现址：PR#2327（merge commit 01acaaf1c）并入 `xval/XVAL-LBM-THUEREY-VOF-MASS-EXCHANGE/`，
   后被 36d5b640b（2026-11-26 整合）移至 `development/verification/thuerey_vof_mass_exchange/`。
4. 逐项核验收三件套：run_artifacts 文件存在性 + 数值与报告对照；benchmark got 值；repro_cmd 可执行性。
5. 独立复跑：pytest 4 项测试；`run_operator_audit.py` 全量复跑。
6. 判级 L0-L5，INSERT `tensor_maturity_verdicts`（id=1076，level=3，gate_state=pending）。

## ③ 计算结果（审计取证数字表，全部程序化读取，零手抄）

验收三件套核验：

| 项 | 状态 | 证据 |
|---|---|---|
| run_artifacts | 9/9 存在 | `development/verification/thuerey_vof_mass_exchange/artifacts/db_*.json`（8 臂）+ `operator_audit.json` |
| 报告数值 vs 工件 | 一致 | 9 个 db JSON 的 Z_err_max/mean、drift、dead_links 与 REPORT.md 对照表逐项相等（如 repo a24: 16.67/8.94/0.0575/140） |
| 单元测试 | 4 passed | `tests/test_fs_mass_exchange_pair_symmetry.py` 本审计复跑（4.82 s） |
| 算子审计复跑 | 可复现 | `run_operator_audit.py` 本审计复跑，hydrostatic_column net_rel=1.254e-01 与工件一致 |
| 溃坝矩阵复跑 | 未复跑 | 8 臂 × 2-4 min；工件在库且内部自洽（标 not_run，不视为通过） |
| 报告发布 | 存在 | tensor_reports id=17451（5875 字符 markdown） |

benchmark got 值（M&M 1952 逐点 Z(T) 相对误差，来自 db_*.json）：

| arm | a | τ | max\|Z err\| % | mean % | drift % | <15%? |
|---|---|---|---|---|---|---|
| koerner | 24 | 1.0 | 16.67 | 8.94 | 0.057 | FAIL |
| oss | 24 | 1.0 | 16.67 | 7.27 | 62.91 | FAIL |
| pair_symmetric | 24 | 1.0 | 16.67 | 8.94 | 0.057 | FAIL |
| repo | 24 | 0.8 | 13.80 | 8.49 | 0.052 | PASS |
| repo | 24 | 1.0 | 16.67 | 8.94 | 0.057 | FAIL |
| koerner | 32 | 1.0 | 13.81 | 7.09 | 0.047 | PASS |
| oss | 32 | 1.0 | 21.76 | 11.99 | 79.71 | FAIL |
| pair_symmetric | 32 | 1.0 | 13.81 | 7.09 | 0.047 | PASS |
| repo | 32 | 1.0 | 13.81 | 7.09 | 0.047 | PASS |

## ④ 结果图

`fig_audit_benchmark_got.png`：左=各臂 max|Z err| vs 15% 判据线（绿=PASS/红=FAIL）；
右=库存漂移（oss 臂 62.9/79.7% 凸显 OSS 选择器守恒缺口，即该单不移植 OSS 选择器的量化依据）。
数据全部取自在库工件 db_*.json，非手抄。

## ⑤ 注意点（差异与局限）

1. **基准未注册**：`tensor_benchmark_cases` 对该锚点 0 行——基准裁判（唯一裁判）无注册
   ref/tolerance 可裁。got 值真实在库，但机器裁判无法逐项核容差。
2. **报告声称的图缺失**：REPORT.md §⑥ 声称 artifacts/ 含 `fig_dambreak_front.png`、
   `fig_error_vs_resolution.png`——仓库中不存在（PR#2327 merge stat 19 文件、零 PNG，从未提交）。
3. **repro 路径过期**：REPORT.md 写的 `xval/XVAL-LBM-THUEREY-VOF-MASS-EXCHANGE/` 已被
   36d5b640b 移至 `development/verification/thuerey_vof_mass_exchange/`；新路径复跑通过。
4. 溃坝 8 臂矩阵本审计未复跑（预算），仅核工件自洽性。
5. 同锚点兄弟 verdict id=1009（m22489，TensorPapers）曾判 L4 但 gate_state=reopened——
   与本审计对 L4 的保守态度一致。

## ⑥ 误差判定（是否 <3% / <15%）

- 本单是审计单，无新计算；被审计对象的积分精度判据是 owner 15% 线：
  **a=32 各守恒臂 13.81% < 15%（PASS）；a=24 各守恒臂 16.67% > 15%（FAIL）**——
  原报告如实标注，未粉饰。是否 <3%：不适用（溃坝闸门位置对标无 3% 判据，判据为 15%）。
- 算子级 I/I 净通量：repo/pair_symmetric/koerner 在 4 构型 net_rel ≤ 1.25e-01 且
  Σdm 绝对值 1e-8 量级（舍入级）；oss 在 surface_band 构型 net_rel=1.000（单向累加，
  守恒缺口）——与原工件一致。
- **判级结论：L3（系统集成）**。真代码接入主求解器 `koerner_step_2d`
  （`src/tensorlbm/free_surface_lbm_2d.py:394/624-655/688-690`），被
  `wave_tank_2d.py:653`、`free_surface_dispersion.py:814` 调用；4 项不变量测试通过；
  算子审计可复现。**不判 L4**：基准未注册进 tensor_benchmark_cases（唯一裁判无法裁）、
  a=24 臂超 15% 线、报告声称的图缺失。verdict id=1076 已落表，待 maturity_gate 裁定。
