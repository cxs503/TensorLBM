# T14 严格 JSON 证据门修复与对抗审计

## 1. 案例介绍
T14 重测门负责 SUBOFF 生产算例的非钉节点重测证据，三列账负责墙上时间利用率、有效效率和浪费。证据文件是 JSON；若解析器对重复键采用 last-key-wins，或接受 NaN/Infinity，则同一文件可被不同工具解释为不同结果。本单不修改求解器、几何或物理模型，因此不涉及 Cb/L/B 几何验证；目标是保护 SUBOFF 主锚 C_T 误差预算所依赖的性能证据完整性。

## 2. 方法
- 在重测门与三列账中加入严格 JSON 解析：重复键直接拒绝，NaN/Infinity/-Infinity 直接拒绝。
- `check` 与 `audit-mutations` 捕获解析失败，写出 `invalid_json` 报告并以 rc=1 退出；三列账 `--check` 输出 `INVALID_JSON` 原因并以 rc=1 退出。
- 新增一键对抗审计：从基线 `ea45115d9` 加载旧工具，从工作树提交 `f923264cb935` 加载新工具，分别执行 17 个预声明案例。
- 测试覆盖顶层/嵌套重复键、三类非有限常量、截断 JSON、非法 UTF-8、缺失文件、混合有效/无效输入及 canonical 控件。

## 3. 计算结果
| 指标 | 结果 |
|---|---:|
| 基线重复键/非有限常量假接受 | 9/9 |
| 基线畸形 JSON 崩溃 | 4/4 |
| 修复后歧义/畸形输入拒绝 | 13/13 |
| canonical 控件接受 | 4/4 |
| pytest 通过总数 | 136 |
| 远端作业 | 0 |

### pytest 明细
| 证据文件 | passed/total | failed | skipped |
|---|---:|---:|---:|
| `pytest_ledger_contract.json` | 34/34 | 0 | 0 |
| `pytest_new.json` | 27/27 | 0 | 0 |
| `pytest_node_selection.json` | 48/48 | 0 | 0 |
| `pytest_retest_semantics.json` | 27/27 | 0 | 0 |

## 4. 结果图
本单是证据完整性工具修复，没有计算物理场，因此不生成场量云图或物理解曲线。上表与 `audit.json` 中的逐案例基线/当前结果即为结果图替代；所有数字由 JSON 程序化注入。

## 5. 注意点
- Python 默认 `json.loads` 对重复键采用最后值，并接受 NaN/Infinity；因此“能解析”不等于“证据无歧义”。
- 基线 receipt 案例必须同时保留其引用的 stdout/stderr 文件，否则缺失流文件会掩盖重复键问题。
- 尝试运行既有 `tests/test_theme_siteadapt_1230_0640_93_waste_closure.py` 时，pytest 9 在参数化 id lambda 处收集失败（rc=2）；本单未修改该测试，也未把该收集错误计为通过。
- 本单只证明 T14 证据门的 JSON 完整性行为，不宣称 SUBOFF 工程可用性；工程验收待独立复核。

## 6. 误差判定
本题无连续物理参考值，“是否 <3%”不适用。离散验收结果为：歧义/畸形输入拒绝 13/13，canonical 控件接受 4/4，对应漏拒/误拒均为 0。结论：待独立复核。

## 7. 资源与复跑
- 墙钟：约 11.2 分钟（从 CLAIMS 登记到报告生成）。
- 工具调用：以平台事件流计数为准，本报告不手抄。
- 远端机时：0 节点·小时；GPU：0。
- 一键审计：`python3 tools/theme-siteadapt-1230-1627-76_strict_json_audit.py --baseline-ref ea45115d9 --out docs/theme-siteadapt-1230-1627-76/audit.json --md docs/theme-siteadapt-1230-1627-76/audit.md`
