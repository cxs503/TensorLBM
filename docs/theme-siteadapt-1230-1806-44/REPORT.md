# DONE — T14 residual gate rejects 16/16 coherent evidence tampering cases; 185 tests pass

## 1. 案例介绍
T14 重测证据用于 SUBOFF 混合计算演示的三列账：墙上时间利用率、有效效率和浪费。证据文件包含轮次、单域基线、分类统计、排除轮次和可复现性摘要。本单不修改求解器、几何或物理模型，因此不涉及 Cb/L/B 几何验证；目标是保护 SUBOFF 性能结论所依赖的证据完整性。

## 2. 方法
- 从精确基线提交 `54f53b9c2367e33ffbb484c454bcc42dc54a628e` 加载旧门，从工作树提交 `e27dd35bc203c30ba3be10c60a174cb045d7364d` 加载累积严格门。
- 预声明 16 类单概念或协同变异，覆盖轮次挑选、隐藏/伪造排除轮次、稳态聚合、speedup 与浪费分量恒等式、plan/per_class/checks 交叉账、UTC 语义、节点亲和性和比值范围。
- 严格门重新计算全部合格轮次集合，验证排除账与七项聚合，检查 `speedup = t_serial/wall`、`idle = allocated - busy`、`baseline_slack = t_serial - (busy - interference)`，并交叉核对 plan、per_class、checks 与 n_ok。
- 时间戳必须携带显式 UTC 偏移；批次检测不得晚于报告生成。CLI 额外支持按 SHA-256 固定源文件字节。

## 3. 计算结果
| 指标 | 结果 |
|---|---:|
| 旧门假接受 | 16/16 |
| 严格门拒绝 | 16/16 |
| 严格门崩溃 | 0 |
| 历史证据接受 | 4/4 |
| 合法控件接受 | 6/6 |
| 来源哈希错配拒绝 | True |
| 新增 pytest | 30 passed / 0 failed / 0 skipped |
| 回归 pytest | 155 passed / 0 failed / 0 skipped |
| 远端作业 | 0 |

逐案例结果见 `audit.json` 与 `audit.md`；测试原始输出见 `pytest_new.json`、`pytest_regression.json`。

### 严重度分级
| 严重度 | 数量 | 发现 |
|---|---:|---|
| HIGH | 6 | cherry_pick_counted_round、hide_ineligible_round、steady_aggregate_tamper、waste_component_coherent_tamper、checks_ok_coherent_tamper、per_class_count_coherent_tamper |
| MEDIUM | 10 | forge_excluded_count、forge_excluded_list、speedup_identity_tamper、plan_count_tamper、naive_generated_timestamp、future_batch_timestamp、node_affinity_tamper、float_rc、steady_round_out_of_range、idle_slot_out_of_range |

HIGH 项可直接改变轮次集合、稳态利用率、浪费分解、检查通过数或工作负载组成；MEDIUM 项破坏来源、时间、节点或展示字段的可信度。逐项复现与错误码见 `audit.md`。

## 4. 结果图
本单是证据完整性工具修复，没有计算物理场，因此不生成场量云图或物理解曲线。结果图替代为 `audit.md` 的 16 行基线/当前对照表和 `summary.json` 的机器可读汇总；所有数字均由 JSON 程序化注入。

## 5. 注意点
- 归档指标不包含原始 item 历史，语义门能闭合内部合同，但不能独立证明远端负载确实执行；精确来源接受仍需 SHA-256 固定。
- 既有 small 证据中 `n_ok < n_items` 属于正确性警告，本单保持“执行账与正确性验收分离”的既有合同，没有把警告改成通过声明。
- 严格门对 `ledger_counted` 使用封闭字段集；未来新增指标需显式升级 schema。
- 本单为执行者侧对抗审计，不是异模型工程验收。
- 处置：基线合同 request changes；当前严格门已修复全部预声明案例，独立复核 pending。

## 6. 误差判定
本题无连续物理参考值，“是否 <3%”不适用。离散验收结果为：旧门假接受 16/16，严格门漏拒 0/16，合法控件误拒 0/6。结论：待独立复核。

## 7. 复跑与资源
```bash
python3 tools/theme-siteadapt-1230-1806-44_t14_residual_audit.py --out docs/theme-siteadapt-1230-1806-44/audit.json --md docs/theme-siteadapt-1230-1806-44/audit.md
PYTHONPATH=$PWD/src pytest -q --disable-warnings tests/test_theme-siteadapt-1230-1806-44_t14_residual_gate.py
PYTHONPATH=$PWD/src pytest -q --disable-warnings tests/test_theme-siteadapt-1229-1820-70_retest_gate.py tests/test_theme_siteadapt_1229_1846_92_retest_semantics.py tests/test_theme_siteadapt_1229_1943_37_repro_semantics.py tests/test_theme_siteadapt_1229_2112_09_node_selection.py tests/test_theme-siteadapt-1230-1627-76_strict_json_evidence.py
```
- 墙钟：约 5.3 分钟（CLAIMS 登记至报告生成）。
- 工具调用：以平台事件流为准确来源，本报告不手工抄数。
- 远端机时：0 节点·小时；GPU：0。
