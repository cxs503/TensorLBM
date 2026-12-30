# X188 — 独立对抗审计：X181 OpenFOAM 12 参照带工件与证据门

审计对象：`docs/suboff_accuracy/X181_of12_band.json`（`tools/suboff_accuracy/x181_of12_band.py`，commit `67126b518cfec3f5dbdea63289b47dfdd0ed6466`）。
范围：0 求解器步、0 远端作业、容器内独立复算 + 16 类预声明变异回放；不做任何物理精度或实验对标判定。

## 1 独立复算（不导入被审实现）

全部派生量由冻结输入独立重算（6 实验锚点、4+4 RANS 记录、2 带摘要、29 条 LBM 归档行、对比块）。

| 块 | 最大相对差 |
|---|---|
| experimental_anchors | 0.000e+00 |
| openfoam12_band | 0.000e+00 |
| standalone_band | 0.000e+00 |
| comparison | 0.000e+00 |
| normalization | 0.000e+00 |
| lbm_archived_ct_excluding_D1_D2 | 0.000e+00 |

全局最大相对差 = 0.000e+00（门 ≤1e-12）。
X02 归档 26 条 source pointer 全部解析并与 C_T 逐位一致：26/26。

## 2 缺陷 D1：H2 行 `rel_err_pct` 100× 单位混用（阻断级）

— `h2_analyze.py` 定义 `rel_err = abs(ct - CT_REF) / CT_REF`（无符号比值，见 `tools/suboff_accuracy/h2_analyze.py`）。
— X181 把该比值直接写入与 X02 百分数字段共用的 `rel_err_pct`（第 521 行）。

| row_id | C_T | 存档 rel_err_pct | H2 归档 rel_err | 正确有符号 % | 倍数 | 丢符号 |
|---|---|---|---|---|---|---|
| H2:wm60_re12e6 | 0.0108240511 | 2.44495578 | 2.44495578 | 244.495578 | 100 | False |
| H2:wm60_re12e6_nf5 | 0.20136559 | 63.0883481 | 63.0883481 | 6308.83481 | 100 | False |
| H2:wm120_re12e6_archived_partial | -0.0238729055 | 8.59799667 | 8.59799667 | -859.799667 | -100 | True |

合计 3 行，绝对倍数 100× 者 3/3，丢符号 1 行（负 C_T 的 wm120 行）。

## 3 缺陷 D2：X02 行 source 摘要过期（阻断级，探索性发现，未预注册）

8/26 条 X02 行的 `source_sha256` 与当前磁盘文件（`benchmarks/LBM-SUBOFF-BENCH/results.json`）不一致：

| row_id | 存档摘要前 12 | 当前摘要前 12 |
|---|---|---|
| bench:S0-A1:primary | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A1:runner_full_window | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A3:primary | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A3:runner_full_window | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A5:primary | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A5:runner_full_window | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A1-G0:primary | 253c14cd1d7e | 6bcd7fd92acb |
| bench:S0-A1-G0:runner_full_window | 253c14cd1d7e | 6bcd7fd92acb |

指针值（C_T）与当前文件逐位一致（26/26），故是来源摘要陈旧而非数值错误；X181 只对指向 results.json 的行做指针绑定，且从不对行级摘要重算。

## 4 旧门回放：16/16 变异被 --check / 生成路径假接受

| id | 变异 | 旧门 rc | 旧门接受 | 严格门接受 | 严格门违规码 |
|---|---|---|---|---|---|
| A1 | scope.solver_runs 0 (int) -> 0.0 (float) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A2 | scope.remote_solver_jobs 0 (int) -> 0.0 (float) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A3 | scope.source_root_checked_during_generation false (bool) -> 0.0 (float) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A4 | comparison.Re_matches false (bool) -> 0 (int) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A5 | openfoam12_band.records[0].cells 382279 (int) -> 382279.0 (float) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A6 | openfoam12_band.records[0].final_iteration 800 (int) -> 800.0 (float) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A7 | lbm_archived_ct[0].sp0_canonical true (bool) -> 1 (int) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| A8 | lbm_archived_ct[0].comparable_to_main_anchor true (bool) -> 1 (int) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, TYPE_ALIASING |
| S1 | source: all 8 records Re_L -> 13000000 (breaks Re = rho*U*L/mu identity) | 0 | True | False | SOURCE_INVALID |
| S2 | source: record 0 Cd +1e-4 (breaks Cd = pressure_Cd + viscous_Cd) | 0 | True | False | SOURCE_INVALID |
| S3 | H2: record 0 rel_err -> 999.0 (inconsistent with C_T / C_T_ref) | 0 | True | False | D1_H2_REL_ERR_PCT_UNIT, D2_ROW_SOURCE_SHA_STALE, VALUE_MISMATCH |
| S4 | X02: bench:S0-A3:primary comparable_to_main_anchor false -> string "false" | 0 | True | False | SOURCE_INVALID |
| S5 | X02: bench:S0-A1:primary stationarity.status -> "stationary" while triple violates thresholds | 0 | True | False | SOURCE_INVALID |
| S6 | source: record 1 operating_conditions.D_m -> 0.5588 (conditions differ inside band) | 0 | True | False | SOURCE_INVALID |
| S7 | source: standalone record 4 F_N +10% (raw+value; breaks Cd*q*A roundtrip) | 0 | True | False | SOURCE_INVALID |
| S8 | X02: bench:S0-A1:primary C_T_ref -> 0.003667 (mixes in AFF-8 reference) | 0 | True | False | SOURCE_INVALID |

旧门接受 16/16；严格门拒绝 16/16。

A1–A8 为纯保存件类型混淆（Python 相等：`True==1`、`0==0.0`），`--check` 的 `existing != payload` 字典相等放行；
S1–S8 为输入一致性变异后重算生成，旧验证器缺少 Re 恒等式、Cd=压差+摩擦、H2 rel_err 一致性、严格布尔、定常状态一致性、带内工况一致、F_N roundtrip、AFF-8 参考混用检查而放行。

## 5 严格门结果

— 原工件：拒绝，11 条违规（{'D2_ROW_SOURCE_SHA_STALE': 8, 'D1_H2_REL_ERR_PCT_UNIT': 3}）。
— 修正件 `docs/suboff_accuracy/X188_of12_band_corrected.json`：接受（0 违规）。
— 合法控件：C1=True, C2=True, C3=True（C1 键序重排、C2 浮点 +1e-13 扰动、C3 确定性重生成）。

## 6 最小修复 diff 提案（不改既有文件）

文件 `tools/suboff_accuracy/x181_of12_band.py` 第 521 行：

```python
                "rel_err_pct": record.get("rel_err"),
                "rel_err_pct": (ct - 0.003142) / 0.003142 * 100.0,  # signed percent, matches X02 rows
```

Convert the H2 ratio to the signed percent convention and assert the value against (ct - C_T_ref) / C_T_ref * 100.0 before emitting the row.

## 7 注意点与限制

- Same repository and same executor; no second model has reviewed this audit.
- The independent recompute shares the repository inputs and the frozen protocol thresholds.
- The audited tool's --source-root option was not exercised (the external source tree is unavailable).
- No solver was run; no physical C_T accuracy or experimental comparison is claimed.
- The corrected artifact is a companion file; the X181 artifact is left unchanged.
- D2 与 X02 行级摘要检查为审计中新发现，属探索性观察，未列入预注册盲预测。

## 8 证据索引

- `docs/suboff_accuracy/X188_of12_band_audit.json`：本审计的机器读源（复算、D1/D2、16 类变异、严格门、修复提案）。
- `docs/suboff_accuracy/X188_of12_band_corrected.json`：修正伴随件（H2 有符号百分数、行级摘要刷新、`rel_err_convention` 显式标注）。
- `docs/suboff_accuracy/X188_prereg.json`：盲预测。
- `tools/suboff_accuracy/x188_of12_band_gate.py`：独立复算 + 严格门 + 变异回放 + `--check`。
- `tools/suboff_accuracy/x188_test_of12_band_gate.py`：41 项回归/对抗测试。
