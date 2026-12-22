# TensorLBM HEAD `4e92a3495`：CI/数值回归可信基线重建 —— 诊断报告（锚点 LBM-P0-CI / m34416）

**判定：CI 在 HEAD 上非全绿 → 触发负控，提交本诊断报告。** GH #381/#384 再核验 = WITHHELD（issue 正文不可读，不臆测对号关系）。

## ① 案例介绍
本单不新增物理模型，重建"当前 HEAD 的 CI 是否可信、债务基线是否自洽"这一基线，并对 CI 门做真跑裁决。对象：TensorLBM 全仓（`src/tensorlbm` 库 + `tests/` + `benchmarks/` + `examples/`）。
参数表：python 3.11.6 / torch 2.7.1 / ruff 0.15.0；仓库 SHA `4e92a34951482e51e0fa82bc233ebb46354f8e00`（= `origin/main`，`git ls-remote` 对账一致）。
CI 门有两套：GitHub Actions lint job 跑 `tools/lint_ratchet.py --check`（基线 `tools/lint_baseline.json`，ledger `LBM-P0-RUFF`）；GitLab CI 跑 `tools/ci_ratchet.py ruff|format`（基线 `tools/ci_ratchet_baseline.json`，floor 2101/3028）。

## ② 怎么做的
1. 远端对账：`git ls-remote origin` 直连成功，HEAD == origin/main（4e92a3495）。
2. 真跑 GitHub CI lint 门：`python tools/lint_ratchet.py --check`（含 `--json` 机器可读输出）。
3. 真跑 GitLab CI 门：`python tools/ci_ratchet.py ruff|format --paths src tests examples benchmarks --json-out`（证据落 `evidence_ruff.json` / `evidence_format.json`）。
4. 归因实验：`git archive ea9ca221f`（ci_ratchet 基线 commit）解出到 /tmp，同 scope/同 exclude 跑 ruff，做 (file, rule) 对级 diff 与 format 文件集 diff（`debt_delta.json`）。
5. 数值回归面：快切片 `pytest tests/test_acoustic_pulse_2d.py`（8 例，6.56 s）；全量 pytest 未跑（本机 <8 核/<10 min 硬限，集群队列深）→ 不宣称任何全量通过率。
6. GH #381/#384：`api.github.com` 被本机安全策略拦截（legacy_ban），`git ls-remote` 亦无 `refs/pull/381|384` → issue 正文不可读，记 WITHHELD，不臆测对号关系（与 m23011 同态）。

## ③ 计算结果（数字全部来自 `verdict.json` / `debt_delta.json`，零手抄）
| 门 | 指标 | 基线 | HEAD 实测 | Δ | 状态 |
|---|---|---|---|---|---|
| GitHub lint（lint_ratchet） | ruff_check_findings | 3014 | 3052 | +38 | **REGRESSED** |
| GitHub lint（lint_ratchet） | unformatted files | 2186 | 2195 | +9 | **REGRESSED** |
| GitHub lint（lint_ratchet） | invalid_syntax | 0 | 0 | 0 | ok |
| GitLab（ci_ratchet） | ruff | 3049 | 3097 | +48 | **REGRESSED** |
| GitLab（ci_ratchet） | format | 2133 | 2245 | +112 | **REGRESSED** |
| pytest 快切片 | test_acoustic_pulse_2d.py | — | 8 passed / 2 warnings / 6.56 s | — | PASS（切片） |

**基线台账失同步（本单新发现）**：三份台账互不一致——lint 基线 ruff=3014 / format=2186；ci_ratchet 基线 3049 / 2133；ci_ratchet floor 3028 / 2101。且 `tools/lint_baseline.json` **不记录测量 commit SHA**，导致 +9 个 format 回归文件无法精确钉死（只能给出相对 ea9ca221f 的 churn 集）。这是"可信基线"名不副实的结构性原因之一。

**归因（vs ea9ca221f，(file,rule) 对级 diff）**：新增对 326 / 消失对 150（含行号漂移噪声，净门差 +38/+48）。新增按规则分布：I001 129、F401 121、F841 23、E402 17、F541 13、E401 10、F821 5、F811 2、F822 1、F601 1、E701 1、E702 2、E731 1。主体是 `benchmarks/` case-pool 脚本的风格债（未用导入/导入排序），少量真 bug 类（F821 未定义名，如 `src/tensorlbm/allen_cahn_lbm.py:549 ForceChainConfig`、`src/tensorlbm/finite_wing_induced_drag.py:766 ar`）混在存量里。

## ④ 结果图
`fig_ci_gates.png`：左=GitHub CI lint 门（lint_ratchet）基线 vs HEAD（+38 ruff / +9 format）；右=GitLab CI 门（ci_ratchet）基线 vs HEAD（+48 / +112）。数据源 `debt_delta.json`。本单为 CI 诊断任务，无物理场量云图；图以门指标对比曲线替代，理由在此写明。

## ⑤ 注意点
- "绿" = ratchet 语义（债务不增），**不是** ruff 零告警：HEAD 仍有 3052 条 ruff 发现、2195 个未格式化文件（lint scope）。
- 两套 CI 门 + 三份台账数字互不一致（3014/3049/3028；2186/2133/2101），且 lint 基线无 commit 锚 → 任何"基线重建"必须先统一台账并记录测量 commit，否则门的可信度无法审计。
- 本单**未改**任何基线数字、未改 CI 策略（ratchet 基线只降不升，上调需 owner 裁决；m23011 已留同判）。
- 全量 pytest 未跑 → 不宣称"HEAD 测试全绿"；快切片 8/8 通过仅证明测试面可收集可运行。
- 环境限制：本机 <8 核 / <10 min；集群队列深，全量递交未在本单预算内完成。

## ⑥ 误差判定
| 关键量 | 基准 | 实测 | 偏差 | 是否 <3% |
|---|---|---|---|---|
| ruff 债务（lint 门） | 基线 3014 | 3052 | +38（+1.26%） | 门限型判据（ratchet 只判增不判值）：**FAIL**（REGRESSED） |
| format 债务（lint 门） | 基线 2186 | 2195 | +9（+0.41%） | 门限型判据：**FAIL**（REGRESSED） |
| ruff 债务（ci 门） | 基线 3049 | 3097 | +48（+1.57%） | 门限型判据：**FAIL** |
| format 债务（ci 门） | 基线 2133 | 2245 | +112（+5.25%） | 门限型判据：**FAIL** |
| GH #381/#384 再核验 | 应通过 | 不可读 | — | **WITHHELD**（无基准可读，原因已声明，不冒充通过） |
| 全量 pytest | 应全绿 | 未跑 | — | **NOT_RUN**（不冒充全绿） |

**结论**：机器判据「GH #381/#384 再核验通过；CI 全绿」两项均未达成（一项 WITHHELD、一项 FAIL）→ 本单按负控交付诊断报告，honest FAIL，不粉饰。
