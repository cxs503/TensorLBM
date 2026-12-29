# X62 对抗性复核报告 — X07 SUBOFF 吞吐账

## 1 复核对象、合同与独立性

- 复核对象：X07 实现提交 `3120872a9`、既有复核 `7403f6e61`，以及当前工作树中的 X07 工件。
- 复核产物：`tools/suboff_accuracy/x07_throughput_ledger.py`、`x07_test_throughput_ledger.py`、`docs/suboff_accuracy/X07_throughput_table.json`、`X07_throughput_table.md`。
- 合同：X07 应从 SP0 的 9 条吞吐记录出发，把关键数值绑定到仓内原始 JSON 指针，只复算同批次、同代码、同 L 的缩放组，并且不产生新的 C_T 或定常性结论。
- 独立性限制：复核者与实现者共享同一工作树上下文，由同一执行者完成；没有第二模型或第二执行者复跑。因此本报告是实际复现后的对抗性复核，不冒充独立验证。

## 2 范围与已执行检查

- 阅读 X07 源码、21 个既有测试、SP0 输入、8 个原始证据文件、既有 X07 复核与共享协议。
- 运行 X07 基线：`python3 tools/suboff_accuracy/x07_throughput_ledger.py --check`，退出码 0。
- 运行 X07 既有测试：21 passed，1 warning。
- 预声明并执行 24 个输入语义突变；X07 静默接受 18 个，检出 6 个。
- X62 独立门拒绝 24/24；基线通过 37 项独立检查。
- 构造无 `.git` 源码归档：X07 `--check` 退出码 1，X62 `check` 退出码 0。
- 联合回归：X07 + X62 共 56 passed，1 warning。
- 5 个 X62 新增文件严格站点扫描全部 `[]`；`git diff --check` 通过。

复现入口：

```bash
python3 tools/suboff_accuracy/x62_x07_mutation_audit.py audit
python3 tools/suboff_accuracy/x62_x07_mutation_audit.py check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x07_test_throughput_ledger.py tools/suboff_accuracy/x62_test_x07_mutation_audit.py
```

## 3 按严重度排序的发现

### F1 — 高：X07 对 18/24 个元数据语义突变静默接受

证据：X62 审计 JSON 的 `summary.n_x07_silent=18`、`n_x07_detected=6`。静默接受覆盖：

- `source`：7 个单记录变体 + 1 个慢批双记录组合；
- `basis`：4 个测量性质变体；
- `procs`：2 个基准记录变体；
- `batch`：2 个基准记录变体；
- `cells_total`：1 个变体；
- `configuration`：1 个快路径变体。

复现：运行 `x62_x07_mutation_audit.py audit`，查看 `results[*].x07.silent_accept`。这些突变不改变 X07 的算术/原始指针失败签名：基线为 `n_arithmetic_failed=1`、`n_raw_failed=1`，最大残差分别为 `5.4566714304313383e-05` 与 `1.2252399428163786e-05`。

影响：下游可把错误来源路径、外推/冒烟读数、进程数、批次或网格元数据当作已核验事实，进而污染算力预算、core-hours 与 cell-step/s。X07 仍适合作为只读汇总，但不能单独承担 fail-closed 证据门。

### F2 — 高：X07 `--check` 在无 `.git` 归档中失败

证据：归档实测 X07 退出码 1，末尾为 `ValueError: JSON output does not match a fresh build`；X62 退出码 0。根因是 X07 把 `source_commit` 纳入语义比较，而 `_source_commit` 在无 Git 元数据时返回 `null`。

影响：源码归档、离线复核与无元数据分发包无法复现 X07 的检查成功状态。建议把提交号作为可选溯源字段，不要让它决定内容一致性；若需要提交号，应在独立字段中显式报告“不可用”。

### F3 — 中：`--check` 的 `OK` 不等于审计全通过

证据：X07 基线 `--check` 退出码 0 并打印 `OK`，但同一 JSON 的 `summary.all_checks_passed=false`，算术 8/9、原始指针 17/18。

影响：只读退出码的自动化可能把“输出可复现”误认为“证据无缺陷”。建议区分 `check`（输出一致性）与 `audit`（证据门）两种退出码/状态。

### F4 — 低：JSON Pointer 根指针与空键指针未区分

证据：X07 `_get({'': 7}, '/')` 返回整个字典 `{'': 7}`；RFC 6901 规定 `''` 是根、`'/'` 是空字符串键。X62 的独立解析器已实现正确区分并有测试。

影响：当前 18 个指针均不受影响；若未来加入空键或根指针，可能取错值。建议按 RFC 6901 修正。

## 4 测试是否断言不变量

- X07 既有测试覆盖数值合法性、算术不一致、坏指针、缩放一致性与输出篡改，能证明若干核心不变量。
- 既有测试没有覆盖 SP0 元数据与原始证据之间的来源绑定、测量性质真实性、进程/批次/网格元数据篡改，以及无 Git 归档。
- X62 新增 35 个测试，其中 24 个逐一断言预声明突变的 X07 结果与 X62 拒绝结果；其余覆盖指针语义、哈希清单、报告/ Markdown 篡改、独立缩放、来源绑定与汇总重算。

## 5 未运行项

- 未运行全仓测试套件。
- 未运行求解器、远端作业或 GPU 作业；未产生 C_T、流经时间或定常性结果。
- 未做第二执行者、异模型或不同指令集环境的独立复跑。
- 未验证 X62 清单被协同重写时的抗性；这是信任锚模型的使用边界，必须由独立复核重新建立基线。

## 6 过度声明检查

- X07 没有声称新的 C_T、定常性、硬件优劣或最优配置；这一点保持正确。
- X07 的 `source_commit` 不能替代逐输入提交身份；其单一值是“最后触及任一输入路径”的提交，不是所有输入的统一实验身份。
- X62 的 24/24 拒绝证明的是相对已提交清单的 fail-closed 性，不证明清单内容本身物理正确。

## 7 处置与补救

- X07 作为只读吞吐账：**approve with notes**。
- X07 若被下游当作 fail-closed 证据门：**request changes**。
- X62 门、清单与审计证据：**待独立复核**。

建议补救顺序：① 为 source/basis/procs/batch/cells_total 建立原始证据绑定或采用审查过的清单；② 将提交号移出语义相等判断；③ 区分输出一致性与证据通过状态；④ 修正 RFC 6901 根指针。

## 8 图像说明

本单是纯静态证据门审计，没有求解器场数据，因此不生成场量云图或物理对照曲线；所有结果均为 JSON 指针、哈希、突变与退出码证据。
