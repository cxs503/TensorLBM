# L=120 SUBOFF 形状优化证据 `mean_cd` 口径缺陷 · 修复

任务：theme-adapp-1231-2347-74（AD_APP，缺陷修复）。修复对象：`tools/opt120_collect.py::force_stability`（m35922 落盘的 L=120 形状优化证据分析脚本）。

## 1 缺陷

`force_stability` 的 `mean_cd` 原定义为**全采样步均值**：

```python
"mean_cd": statistics.fmean(vals) / (q * s_ref)   # vals = 全部 fx 采样（含 300→0.8 早期瞬态）
```

`package_eval` 的 `rec["cd"]["mean"]` 与 `aggregate_eval` 的 `improvement_rel` 均取自该 `mean_cd`。独立审计（m37695，#4735）确认：`docs/evidence/ad_opt120/eval_L120.json` 的「优化使阻力下降 0.31%」是**假阳性**——真实收敛阻力（最后 flow-through 2001-4000）上升 0.62%。

## 2 修复

`force_stability` 的 `mean_cd` 改为**收敛尾均值**（最后 20% 步的 tail 均值）：

```python
tail_vals = [v for _, v in tail]                       # 最后 20% 步（s > 0.8 * last）
"mean_cd": statistics.fmean(tail_vals) / (q * s_ref)   # 收敛尾均值
```

同时新增 `tail_mean_fx` 字段（尾均值力）供审计留痕。`package_eval`/`reanalyze_eval`/`_group_eval`/`aggregate_eval` 均通过 `rec["stability"]["mean_cd"]` / `rec["cd"]["mean"]` 自动继承修正后的定义，无需额外改动。

## 3 修正后数值（零手抄，全部从 `fx` 历史复算）

| part | 报告 mean_cd（全步均值） | 修正后尾均值（最后 20%） | 最后 flow-through（2001-4000） |
|------|--------------------------|---------------------------|-------------------------------|
| baseline r1 | 0.30986770326711227 | 0.09933863165336845 | 0.10088909168627291 |
| baseline r2 | 0.30986770326711227 | 0.09933863165336845 | 0.10088909168627291 |
| optimized r1 | 0.3089135294106741 | 0.10034576803607088 | 0.10151338189496077 |
| optimized r2 | 0.3089135294106741 | 0.10034576803607088 | 0.10151338189496077 |

| 口径 | improvement_rel | 方向 |
|------|-----------------|------|
| 报告（全步均值） | +0.003079（+0.31%） | decrease（假阳性） |
| **修正后（尾均值，最后 20%）** | **-0.010138（-1.01%）** | **increase（回归）** |
| m37695 审计（最后 flow-through，最后 50%） | -0.006188（-0.62%） | increase（回归） |

三种「收敛」口径均显示**方向反转**：优化使收敛阻力上升（回归），而非下降。尾均值（最后 20%）与最后 flow-through（最后 50%）的幅度差异（-1.01% vs -0.62%）源于收敛窗口宽度不同，方向一致。

## 4 验证

- 新增 fail-closed 测试 `tests/test_theme_adapp_1231_2347_74_mean_cd_fix.py`（4 项）：
  - 合成瞬态反例：`force_stability.mean_cd` 必须等于尾均值（≠全步均值，全步均值被瞬态主导）；
  - `tail_mean_fx` 字段落盘；
  - L=120 归档证据：修正后 `improvement_rel` 必须为负（回归）、方向=increase、幅度 >5e-3；
  - 修正后 `mean_cd` 与独立尾均值复算逐位一致（rel <1e-12）。
- `python3 -m pytest tests/test_theme_adapp_1231_2347_74_mean_cd_fix.py -v` → **4 passed**。
- 证据 JSON：`docs/evidence/theme_adapp_1231_2347_74/mean_cd_fix.json`（零手抄）。

## 5 结论口径

偏差 + 参考资格说明：本单为**缺陷修复**（改 `force_stability` 的 `mean_cd` 定义），不声称「工程验收通过」。修复后 L=120 形状优化确认算的 `improvement_rel` 从假阳性 +0.31% 反转为真实回归 -1.01%（尾均值口径）/ -0.62%（最后 flow-through 口径）。工程验收留给异模型验证单；既有测试断言（钉死 0.3099/0.3089 的审计测试）未改动，本单只新增文件 + 局部修 `opt120_collect.py`。
