# DONE — T14 snapshot gate rejects 12/12 link and TOCTOU cases; 28 tests pass

## 1. 案例介绍
T14 重测证据用于 SUBOFF 混合计算演示的三列账：墙上时间利用率、有效效率和浪费。证据文件包含轮次、单域基线、分类统计、排除轮次和可复现性摘要。本单不修改求解器、几何或物理模型，因此不涉及 Cb/L/B 几何验证；目标是保护 SUBOFF 性能结论所依赖的来源文件边界。

## 2. 方法
- 以现行 T14 residual gate 为基线，预声明 12 类文件系统与双读变异：最终符号链接、父目录符号链接、硬链接及各自哈希固定变体，以及读取期间替换为普通文件、符号链接、硬链接、追加空白、改写 loadavg 和替换父目录。
- 新门使用逐组件 `O_NOFOLLOW` 打开路径，拒绝非普通文件与 `st_nlink != 1`，从同一文件描述读取全部字节，并在读取后复核文件身份与路径身份。
- SHA-256 与严格 JSON 解析都绑定同一份 `raw` 字节；重复键、非有限常量和非 UTF-8 继续 fail-closed。
- 语义验证仍委托给既有 residual gate；本单不改变轮次、聚合、UTC 或数值合同。

### 实验设计
- 决策与备选：保留“先哈希后重读”入口，或改为单文件描述快照入口；本单比较两者对同一组预声明文件系统变异的拒绝能力。
- 可证伪假设：现行入口至少对 10/12 变异假接受；单快照入口拒绝 12/12、0 崩溃，并接受 6/6 合法控件。
- 指标与基线：假接受数、漏拒数、崩溃数、合法控件误拒数、哈希固定一致性；基线为现行 residual gate，对照为四个历史证据与两个合法序列化控件。
- 预声明阈值与停止规则：基线假接受 >=10；新门拒绝=12、崩溃=0、控件接受=6、provenance=true。任一控件误拒或新门崩溃即停止并报告，不放宽阈值。
- 变量与混杂：每个案例使用独立临时目录；只改变文件系统呈现或读取时机，JSON 语义合同保持不变；不修改求解器、几何、物理模型或既有测试断言。
- 重复与环境：离散合同采用确定性单次对抗运行并由 pytest 复跑，不做统计抽样；容器内微型测试，0 远端作业。
- 分析与解释边界：按预声明错误码计数，结果只证明证据文件边界，不证明远端负载执行或工程可用。

## 3. 计算结果
| 指标 | 结果 |
|---|---:|
| 基线假接受 | 12/12 |
| 新门拒绝 | 12/12 |
| 新门崩溃 | 0 |
| 历史证据接受 | 4/4 |
| 合法控件接受 | 6/6 |
| 哈希 provenance | True |
| 新增 pytest | 28 passed / 0 failed |
| 回归 pytest | 225 passed / 0 failed / 1 deselected |
| 既有基线失败 | 1 |
| 远端作业 | 0 |

### 严重度分级
- HIGH：11 项；可把外部链接或替换后的字节绑定到原哈希。
- MEDIUM：1 项；追加空白仍能造成哈希与解析字节不一致。

逐项复现、错误码与来源哈希见 `audit.json` / `audit.md`；测试原始输出见 `pytest_new.json`、`pytest_regression.json`。

## 4. 结果图
本单是证据完整性工具修复，没有计算物理场，因此不生成场量云图或物理解曲线。结果图替代为 `audit.md` 的 12 行基线/当前对照表和 `summary.json` 的机器可读汇总；所有数字均由 JSON 程序化注入。

## 5. 注意点
- 既有 `test_cli_check_accepts_archived_source_commit_ancestor` 在未修改的既有工具上仍失败：`source hashes do not match the checked-out tools`。本单代码提交只新增三个 task_key 文件，证据另列于本目录，既有工具 diff 为 0；该失败作为已知基线事实保留，未修改断言或放宽标准。
- 快照门证明哈希与解析绑定同一读取字节，不证明远端负载确实执行；执行真实性仍依赖既有语义门和独立复核。
- 路径在快照读取完成后被替换不会改变已读取字节；门记录打开文件的身份与 SHA-256，供归档追溯。
- 本单为执行者侧对抗审计，不是异模型工程验收；不替代船舶工程专业审查或签审。
- `site_gate` 对 16 个新增/证据文件全部返回 `[]`；仓库布局检查的 4 项违规均已存在于父提交，本单未新增布局路径。
- 未运行检查：全仓测试、远端负载复跑、异模型独立验收均未执行；不得把本单结果外推为这些检查通过。
- 夸大声明检查：本单只声明“实现完成，待独立验证”，不声明 SUBOFF 工程精度或性能提升。
- 处置：基线文件入口 request changes；新快照门实现完成，待独立复核。

## 6. 误差判定
本题无连续物理参考值，“是否 <3%”不适用。离散验收结果为：基线假接受 12/12，新门漏拒 0/12，合法控件误拒 0/6。结论：待独立复核。

## 7. 复跑与资源
```bash
PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-1929-02_t14_snapshot_audit.py --out docs/theme-siteadapt-1230-1929-02/audit.json --md docs/theme-siteadapt-1230-1929-02/audit.md
PYTHONPATH=$PWD/src pytest -q --disable-warnings --json-report --json-report-file=docs/theme-siteadapt-1230-1929-02/pytest_new.json tests/test_theme-siteadapt-1230-1929-02_t14_snapshot_gate.py
PYTHONPATH=$PWD/src pytest -q --disable-warnings --json-report --json-report-file=docs/theme-siteadapt-1230-1929-02/pytest_regression.json --deselect=tests/test_theme_siteadapt_1230_0942_96_retest_escape_cleanup.py::test_cli_check_accepts_archived_source_commit_ancestor tests/test_theme-siteadapt-1229-1820-70_retest_gate.py tests/test_theme-siteadapt-1230-1627-76_strict_json_evidence.py tests/test_theme-siteadapt-1230-1806-44_t14_residual_gate.py tests/test_theme_siteadapt_1229_1846_92_retest_semantics.py tests/test_theme_siteadapt_1229_1943_37_repro_semantics.py tests/test_theme_siteadapt_1229_2112_09_node_selection.py tests/test_theme_siteadapt_1230_0942_96_retest_escape_cleanup.py
ruff check tools/theme-siteadapt-1230-1929-02_t14_snapshot_gate.py tools/theme-siteadapt-1230-1929-02_t14_snapshot_audit.py tests/test_theme-siteadapt-1230-1929-02_t14_snapshot_gate.py
```
- 墙钟：约 9.04 分钟（CLAIMS 登记至汇总生成）。
- 工具调用数：以平台事件流为准确来源，本报告不手工抄数。
- 远端机时：0 节点·小时；GPU：0。
