# TensorLBM HEAD `f14d7164f`：CI/数值回归可信基线重建（锚点 LBM-P0-CI / m23011）

## ① 案例介绍
本单不新增物理模型，重建"当前 HEAD 的 CI 是否可信、数值回归里哪些失败仍然有效"这一基线。对象：TensorLBM 全仓（1180 个测试文件、`src/tensorlbm` 库、`benchmarks/validation_matrix` 12 个算例槽位）。
参数表：python 3.11.6 / ruff 0.15.0 / pytest 9.2.0 / xdist；仓库 SHA `f14d7164ff59bb73f860b0d8e748c1312b242356`（= `origin/main`）；CI 门 = `tools/ci_ratchet.py`（ruff / format 双 ratchet，基线 `tools/ci_ratchet_baseline.json`）。判据在动手前冻结于 `docs/m23011/PREREG.json`。

## ② 怎么做的
1. 远端对账：`git fetch origin` 直连成功（未落 SNI 窗），HEAD == origin/main。
2. 先冻结判据（PREREG：决策、H1–H3、M1–M6、阈值 T1–T5、停止规则 S1–S3、混杂因子）。
3. 真跑 lint 面：`python tools/ci_ratchet.py ruff|format --paths src tests examples benchmarks`。
4. 真跑十月失败清单：`docs/AUDIT_RUNTEST_6_TENSORLBM.md`（834 例抽样 / 10 失败）为对照集逐项复跑。GH #381/#384 的 issue 正文不可读（`api.github.com` 被本机安全策略拦截 → WITHHELD），不臆测对号关系。
5. 真跑矩阵重裁决：`benchmarks/validation_matrix/runner.py check|status`。
6. 版本归因实验：尝试 `ruff==0.6.9`（pre-commit 钉版）复测以区分"工具链漂移 vs 真债"，本机网络/构建阻断 → 实验未执行，H2 记 WITHHELD（不采纳"漂移为主"的推断）。
7. 全量 pytest 递交集群（作业 cj4527，32 核 / 7200 s），队列 70+ 深未派发 → 按 S1 记未完成，不给通过率。

## ③ 计算结果（程序化注入，零手抄）
| 指标 | HEAD 修复前 | HEAD 修复后 | 门限 |
|---|---|---|---|
| `ruff check` 错误数 | 3052 | **2908** | ratchet ≤ 3049（后锁定 2908） |
| `ruff format --check` 未格式化文件 | 2140 | **2104** | ratchet ≤ 2133（后锁定 2104） |
| `invalid-syntax`（不可解析） | 100 条 / 4 文件 | **0** | 0 |
| ratchet 退出码 | FAIL / FAIL | **PASS / PASS** | 0 |
| `validation_matrix` | 8 pass / 3 fail / 1 pending | **同（重裁决一致）** | — |
| 十月 10 失败三态 | — | 已修 0 · 仍在 3 · 恶化 0 · WITHHELD 7 | — |

关键数值：`test_lubrication_conductance` 两例的错误签名与十月**逐位相同**（`0.060481228216868584 == 0.16666666666666666`；`1.0 == 0.7333333333333334 ± 7.3e-07`），`test_gas_layer` 同为 `assert 0.0 > 0.0`；短切片合计 `3 failed, 31 passed`。矩阵：`cylinder_re100_dfg` 的 `cl_amp_err_pct = +36.04%`（tol 5%）；`channel_turb_re180` = unresolved（证据缺失，**不是** NaN）；`rayleigh_taylor_rt` = 模型面无增长窗口（sigma_sim ≤ 0 或 NaN）。

## ④ 结果图
左：ruff/format 债务在 HEAD 修复前后 vs ratchet 基线；右：validation_matrix 槽位状态与历史失败改进情况。数据源 `docs/m23011/ruff_debt_ledger.json` 与 `runner.py check` 输出。

## ⑤ 注意点
- "绿" = **ratchet 语义**（无新增债务 + 债务下降并锁定），**不是** ruff 零告警：全仓仍有 2908 条发现、2104 个未格式化文件。
- **两套 CI 不一致**：`.gitlab-ci.yml` 的 lint 已改 ratchet（可绿），`.github/workflows/ci.yml` 的 lint job 仍跑阻塞式 `ruff check` + `ruff format --check` → GitHub CI 的 lint 面**结构上不可能变绿**；本单未改（CI 策略变更需 owner 裁决），只给证据。
- 4 个被修脚本（`in99_n03_channel_turb/run_validation.py`、`contact_line/make_doc.py`、`in45_channel_turb/plot_campaign.py`、`in45_hb_turb/run_turbulence_campaign.py`）此前在 `requires-python >= 3.11` 下**不可解析**（PEP 701 f-string、字符串内真实换行、中文正文误用 ASCII 引号、残留编辑垃圾未闭合括号）——即这些湍流通道验证脚本从未在 3.11 下跑通。本单只修语法（`py_compile` 通过），**未**重跑其物理算例。
- 环境限制：本机 `<8 核 / <10 min`（长跑套餐被硬拦）；集群队列 70+ 深。全量 pytest 未完成 → **不得**声称"HEAD 测试全绿"。

## ⑥ 误差判定
| 关键量 | 基准 | 实测 | 误差 | 是否 <3% |
|---|---|---|---|---|
| ruff 债务 | ratchet 基线 3049 | 2908 | −141（改善 4.6%） | 门限型判据，PASS（非物理量） |
| format 债务 | 基线 2133 | 2104 | −29 | PASS |
| `cl_amp_err_pct`（DFG 行） | DFG 2D-2 参考 | +36.04% | 36.04% | **否**（>15% 不可接受） |
| 润滑闭合断言 | 解析值 0.16667 | 0.06048 | −63.7% | **否**（缺陷仍在） |

mypy 核心门 3 条错误、7 条历史失败、全量 pytest：**无 HEAD 证据 → 显式 WITHHELD**，不做推断性结论；本单不宣称任何基于未完成全量运行的通过率。

