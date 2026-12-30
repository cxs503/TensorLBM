# 混合算力三列账 waste 分量自洽性修复（theme-siteadapt-1230-0640-93）

## 背景与缺陷
「不浪费算力」demo 的核心记账 = 三列账（利用率 / 有效效率 / 浪费）。独立审计
`theme_siteadapt_1229_1625_84`（findings F1/F2，material）发现：生产者
`examples/hybrid_compute_demo/analyze_scale.py` 把 waste 的三个分量存成
`idle + interference + baseline_slack`，而**闭合恒等式**（在全部实测轮次上闭合）是

```
waste = idle + interference - baseline_slack
```

即 `baseline_slack` 是**贷项**（串行基线比队列内项目的单核 CPU 时间跑得快，省下的时间
应**减去**），不是加项。旧代码用 `+slack` 存储，导致三个分量和比 waste 列多出
`2 * baseline_slack`（20/20 轮，fastbatch 上 1621–17618 域秒，slowbatch 上 1178–4591 域秒）。

## 修复
`analyze_scale.py` 的 `waste_components_domain_s` 改为：

```python
"baseline_slack": rnd(-slack, 1),
```

并就地注释闭合恒等式。修复后三个分量**精确**求和到 `waste_domain_s` 列
（`idle + interference + baseline_slack == waste`，rounding 内）。

## 验证（容器内，无远端依赖）
1. **证据闭合**：`docs/evidence/hyb_scale_fastbatch/*.json`（7 个 counted round）与
   `docs/evidence/hyb_scale1/*.json`（9 个 round）共 20 个实测轮次上，
   `waste = idle + interference - baseline_slack` 的 max abs residual = **0.1** 域秒
   （存储值 1 位小数舍入），≤ 0.2 容差 → 闭合恒等式成立。
2. **生产者修复**：`analyze_scale.py` 现存 `"baseline_slack": rnd(-slack, 1)`。
3. **代数恒等式**（合成值）：`waste = idle + interference - slack` 与
   `idle + interference + (-slack) == waste` 均 < 1e-12；旧符号 `+slack` 恰好
   超支 `2 * slack`（复现审计 F1）。

## 测试
`tests/test_theme_siteadapt_1230_0640_93_waste_closure.py`：
- 证据闭合恒等式（参数化 20 轮）；
- 生产者负号断言；
- 代数恒等式（合成值）；
- 证据发现健全性（≥7 轮，含 fastbatch 与 slowbatch）。

## 结论口径
- 偏差：修复前 `idle+interference+baseline_slack - waste = 2*baseline_slack`
  （fastbatch 最大 17618.4 域秒）；修复后闭合 residual ≤ 0.1 域秒（舍入）。
- 参考资格：闭合恒等式源自独立审计 F1（`theme_siteadapt_1229_1625_84`），
  本单为修复 + 复现验证；**不**自证工程可用，待独立复核。
