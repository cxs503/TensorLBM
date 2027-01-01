# L=120 SUBOFF 形状优化证据 `mean_cd` 口径缺陷 · 独立审计

任务：theme-adapp-1231-2357-79（AD_APP，验证欠账）。审计对象：`docs/evidence/ad_opt120/eval_L120.json`（m35922 落盘）。

## 1 缺陷

`tools/opt120_collect.py::force_stability` 的 `mean_cd` 定义为 **全采样步均值**：

```python
mean_cd = statistics.fmean(vals) / (q * s_ref)   # vals = 全部 fx 采样（含 300→0.8 早期瞬态）
```

而 `eval_L120.json` 的 `cd.mean` 与 `improvement_rel` 均取自该 `mean_cd`。独立复算（本审计脚本，零手抄）确认：

| part | 报告 mean_cd | 全步均值复算 | 收敛尾均值（2001-4000） |
|------|--------------|--------------|--------------------------|
| baseline r1 | 0.30986770326711227 | 0.30986770326711227 | 0.10088909168627296 |
| baseline r2 | 0.30986770326711227 | 0.30986770326711227 | 0.10088909168627296 |
| optimized r1 | 0.3089135294106741 | 0.3089135294106741 | 0.10151338189496072 |
| optimized r2 | 0.3089135294106741 | 0.3089135294106741 | 0.10151338189496072 |

4/4 part 的「报告值 = 全步均值」逐位一致（rel_tol 1e-12），且「报告值 ≠ 收敛尾均值」。

## 2 影响：优化方向判读反转

- **报告口径**（全步均值）：`improvement_rel = +0.003079`（+0.31%，方向=decrease）——声称优化使阻力下降。
- **收敛口径**（最后 flow-through 2001-4000）：`improvement_rel = -0.006188`（-0.62%，方向=increase）——**优化使收敛阻力上升 0.62%**。

即：`eval_L120.json` 的「优化使阻力下降 0.31%」是**假阳性**。真实收敛阻力上升 0.62%，优化方向判读完全反转。

## 3 根因

`force_stability` 的 `mean_cd` 是「全运行时间平均」统计量（含 300→0.8 的 flow-through 瞬态），
而 `suboff_shape_opt.summarize_final` 的 `converged_fx` 用的是「最后 flow-through 均值」。
`package_eval` 把前者写进 `cd.mean`，`aggregate_eval` 又用它算 `improvement_rel`——两处口径不一致。

`force_stability` 内部其实已算出正确的收敛块均值（`block_mean_cd` ≈ 0.0994/0.0996/0.0993/0.0991），
但 `cd.mean` 未采用它。

## 4 修复建议（本单只出审计，不改既有文件）

- `package_eval` 的 `cd.mean` 应改用 `force_stability` 的 `block_mean_cd` 末块（或 `summarize_final` 的 `converged_fx` 口径）。
- `aggregate_eval` 的 `improvement_rel` 应基于收敛口径重算。
- 既有测试 `test_theme_adapp_1229_1630_86_evidence_audit.py` / `test_theme_adapp_1230_2103_71_shape_opt_evidence_reconcile.py` 钉死的 0.3099/0.3089 是**缺陷值**，修复后须同步更新（本单未改，留给修复单）。

## 5 证据

- 审计脚本：`tools/theme-adapp-1231-2357-79_mean_cd_audit.py`
- 证据 JSON：`docs/evidence/adapp_1231_2357_79/mean_cd_audit.json`
- 测试：`tests/test_theme-adapp-1231-2357-79_mean_cd_audit.py`（5 项，含负对照）

## 6 结论口径

偏差 + 参考资格说明：本单为**独立审计**，不声称「修复完成」。修复与既有测试断言更新留给后续修复单（异模型验证）。
