# T09 g_ad 列缺陷 · 根因与修复记录（theme-adapp-1231-2005-09）

## 1 缺陷
已合并工件 `docs/evidence/ad_opt1/sensitivity_ranking_m37518.json`（PR #4688 / m37518）的
`ranking` 表 4 行 `g_ad` 全部等于 `stern_len_mult` 的梯度 `-95.50743917870153`，而正确值应互异：

| rank | parameter      | 缺陷工件 g_ad | 正确 g_ad（Evaluator 重算） |
|------|----------------|---------------|------------------------------|
| 1    | r_over_l       | -95.50743917870153 | 7391.8369051499385 |
| 2    | l_over_d_mult  | -95.50743917870153 | -989.1102883562803 |
| 3    | stern_len_mult | -95.50743917870153 | -95.50743917870153 |
| 4    | nose_len_mult  | -95.50743917870153 | -57.459428165927704 |

排序（rank 列）本身正确（r_over_l 第一），因为排序由 `g_scaled = g_ad * theta0` 驱动，
而 `g_scaled` 在提取循环里是逐参数正确计算的——只有 `g_ad` 列被写坏。
工件内部自相矛盾：若 4 行 g_ad 真同值，则 |g_scaled| 应为
{r_over_l: 14.33, 其余: 95.51}，r_over_l 不可能排第一。

## 2 根因
`tests/test_t09_sensitivity_ranking_m37518.py::test_sensitivity_ranking_fp64` 的**陈旧循环变量**：

```python
# 提取循环：结束后 g_ad 残留为最后一个参数 stern_len_mult 的值
for param in HULL_PARAMS:
    step_key = min(fd_results[param].keys(), key=lambda k: float(k))
    g_ad = fd_results[param][step_key]["g_ad"]
    scaled_grads[param] = g_ad * theta[param]

ranked = sorted(scaled_grads.items(), key=lambda kv: abs(kv[1]), reverse=True)
# ranked 只携带 (param, g_scaled)，不含逐参数 g_ad

# 写工件循环：float(g_ad) 用的是上面残留的陈旧变量
for rank, (param, g_scaled) in enumerate(ranked, start=1):
    ranking_table.append({..., "g_ad": float(g_ad), ...})
```

`HULL_PARAMS` 末位是 `stern_len_mult`，故 4 行 g_ad 全被写成 -95.507。

### 排除项（证据）
- Evaluator（`src/tensorlbm/suboff_shape_opt.py` audit 模式）正确：独立重跑得互异值，
  且 AD 与中心差分 FD 交叉验证 rel_err ~ 1e-8（≤1e-5 判据）。
- 测试模块的 `_run_audit` 提取逻辑正确：单独导入调用得互异值。
- 缺陷仅在写工件循环；`src/tensorlbm/suboff_shape_opt.py` 最后改动（f4d8afdd9）早于
  m37518，Evaluator 侧无相关后续改动。

## 3 修复
1. 提取循环新增 `g_ad_by_param[param] = g_ad`；写工件循环改用
   `float(g_ad_by_param[param])`（局部化，未动任何断言）。
2. 重生成修正工件（4 行 g_ad 互异，与重算一致）。
3. 新增 fail-closed 门测试 `tests/test_theme-adapp-1231-2005-09_t09_gad_gate.py`：
   - 对修正工件：零 blocking（PASS）；
   - 对重构的原缺陷（4 行 g_ad 同值）：判 D01 blocking（FAIL）——证明门能抓住本缺陷；
   - 重算梯度互异且 AD-FD ≤1e-5。
   判据（预注册，写死在测试里）：重算一致 ≤1e-9；AD-FD ≤1e-5；派生列复推 ≤1e-12。

## 4 结论口径
本单为**缺陷修复 + 工件更正**，非工程验收。修正工件的 g_ad 数值由生产 Evaluator 的 AD
梯度给出，并经 FP64 中心差分 FD 独立交叉验证（rel_err ≤ 1.23e-7）；参考资格=仓内
Evaluator audit 模式（AD 与 FD 双通道），非外部实验参考。工程可用性待独立复核。

## 5 复跑
```
PYTHONPATH=src python -m pytest \
  tests/test_t09_sensitivity_ranking_m37518.py \
  tests/test_theme-adapp-1231-2005-09_t09_gad_gate.py -q
```
（6 passed；容器 L=12 × 10 步 FP64 微算例，0 远端作业。）
