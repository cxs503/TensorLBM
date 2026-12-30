DONE — implementation complete, pending independent verification — 12/12 invalid ledger records rejected

# T14 通用三列账证据合同修复

## 1. 案例介绍与合同

三列账是 SUBOFF“不浪费算力”演示的核算基础：`utilization = useful_s / wall_s`，`effective_efficiency = useful_core_s / (requested_cores * wall_s)`，`waste = 1 - effective_efficiency`。本单发现两处可被机器接受但语义不成立的记录：

1. `useful_core_s` 只与总墙钟核时比较，未与“有用窗口内可用核时”比较。4 核作业可声称 `useful_s=1 s`、`useful_core_s=300 core-s`，仍得到 `effective_efficiency=0.75`。
2. `validate_ledger_record` 重算时丢弃 `claimed_useful_steps`，且不校验 `useful_steps_equiv`，因此标定步数血缘可被篡改而继续通过 `--check`。

参考资格：仓内 canonical 合同与 `docs/theme-siteadapt-1230-0416-37/ledger_sample.json` 的 4 份存档样本；本单不引入实验物理参考。

## 2. 方法

- 以精确基线提交 `3a65524da560a3420ad698600734c0efe9c99970` 加载旧实现，以工作树加载修复实现。
- 预声明 12 类非法记录：6 类直接计算输入、6 类序列化记录变异；要求全部 fail-closed 且原因码匹配。
- 预声明 8 个合法边界控件，包含零有用功、单核有用、全核有用、标定归一化、容差内舍入与排队墙钟口径。
- 对 4 份存档样本独立重算三列，并按记录字段复核 `useful_steps_equiv`。
- 所有变异在深拷贝上进行；崩溃计为未拒绝，不计为通过。

## 3. 计算结果

| 指标 | 结果 |
|---|---:|
| 旧实现接受非法记录 | 9/12 |
| 修复实现拒绝非法记录 | 12/12 |
| 修复实现崩溃 | 0 |
| 预期原因码齐全 | True |
| 合法控件接受 | 8/8 |
| 存档样本独立重算 | 4/4 |
| 三列最大相对差 | 0.000e+00 |
| 新增+既有 canonical 测试 | 57 passed, 0 failed, 0 skipped |
| 相关 T14 回归测试 | 64 passed, 0 failed, 0 skipped |

| 非法案例 | 路径 | 基线 | 修复后 | 原因码 |
|---|---|---|---|---|
| useful_window_overclaim | compute | accepted | rejected | USEFUL_CORE_OVER_WINDOW |
| zero_useful_window_nonzero_core_time | compute | accepted | rejected | USEFUL_CORE_OVER_WINDOW |
| claimed_steps_without_calibration | compute | accepted | rejected | CALIBRATION_REQUIRED |
| claimed_steps_mismatch | compute | rejected | rejected | CALIBRATION_AS_NUMERATOR |
| peak_addition_regression | compute | rejected | rejected | PEAK_ADDITION, USEFUL_CORE_OVER_WINDOW |
| useful_over_wall_regression | compute | rejected | rejected | USEFUL_OVER_WALL |
| tampered_useful_steps_equiv | validate | accepted | rejected | STEPS_EQUIV_MISMATCH |
| string_useful_steps_equiv | validate | accepted | rejected | STEPS_EQUIV_MISMATCH |
| missing_useful_steps_equiv | validate | accepted | rejected | INVALID |
| nonnull_steps_without_calibration | validate | accepted | rejected | STEPS_EQUIV_MISMATCH |
| tampered_claimed_steps_in_record | validate | accepted | rejected | CALIBRATION_AS_NUMERATOR |
| self_consistent_but_impossible_window_record | validate | accepted | rejected | USEFUL_CORE_OVER_WINDOW |

## 4. 结果图

本单是证据合同与后端纯函数修复，不产生速度场、压力场或物理响应曲线，因此不适用场量云图或物理解析对比曲线。上表即预声明变异矩阵；原始机器可读结果见 `audit.json`。

## 5. 注意点与局限

- 新增不变量为 `useful_core_s <= requested_cores * useful_s`；它约束的是有用窗口内的核时上界，不改变既有三列公式。
- `claimed_useful_steps` 现在必须伴随 `calibration_s`；canonical 输出保留该字段，记录校验同时重算 `useful_steps_equiv`。
- 未提交远端作业，未测量真实节点性能、队列等待或多节点扩展性。
- 两个既有检查在本工作树 checkout 上失败，均不导入本单修改文件：一个在 pytest 收集阶段因参数 ID 函数报错；另一个因归档源提交不在当前 HEAD 祖先链上而拒绝。原始日志见 `unrelated_pytest.json` 与对应 `.txt`，未修改这些测试或放宽标准。
- 涉及船舶工程的结果不替代专业审查与签审；本单只修复核算证据合同。

## 6. 误差判定

- 语义漏拒率：`0/12 = 0%`，低于预注册的 3% 上限；参考资格为上述 canonical 合同与存档样本，不是实验数据。
- 存档样本三列重算最大相对差：`0.000e+00`，满足 `<=1e-12`。
- 物理精度对标：不适用；本单没有新的物理算例或实验参考。
- 结论仅表述“偏差 + 参考资格”，工程验收留给异模型独立复核；执行者不自批。

## 选定具体任务

修复通用三列账的两处假接受：`useful_core_s` 可超过 `requested_cores×useful_s`，且记录中的 `claimed_useful_steps/useful_steps_equiv` 可被篡改而不被 `--check` 拒绝。验收：修复前复现 2/2 类假接受；修复后 12/12 预声明非法记录 fail-closed 拒绝且 0 崩溃，canonical 与 8/8 合法边界控件接受；4 份存档样本三列最大相对差 <=1e-12；新增 pytest >=20 通过。

## 实际命令与退出码

```text
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_siteadapt_1230_1254_82_ledger_contract.py tests/test_theme-siteadapt-1230-0416-37_three_col_ledger.py -q
rc=0

PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme-siteadapt-1229-1820-70_retest_gate.py tests/test_theme_siteadapt_1229_1846_92_retest_semantics.py -q
rc=0

python3 tools/theme_siteadapt_1230_1254_82_ledger_audit.py --baseline-ref 3a65524da560a3420ad698600734c0efe9c99970 --out docs/theme-siteadapt-1230-1254-82/audit.json --md docs/theme-siteadapt-1230-1254-82/audit.md
rc=0
```

既有检查失败记录：

| 命令 | rc | 日志 |
|---|---:|---|
| `PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_siteadapt_1230_0640_93_waste_closure.py -q` | 2 | `unrelated_pytest_1.txt` |
| `PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_siteadapt_1230_0942_96_retest_escape_cleanup.py -q` | 1 | `unrelated_pytest_2.txt` |

## 测试证据

- `pytest.txt` / `pytest.json`：57 passed，0 failed，0 skipped。
- `related_pytest.txt` / `related_pytest.json`：64 passed，0 failed，0 skipped。
- `audit.json` / `audit.md`：12/12 非法记录拒绝，8/8 合法控件接受，4/4 样本重算。
- `site_gate.json`：所有新增/修改文件自检结果。

## 去重说明

查了 `CLAIMS.jsonl`、仓内近 30 条提交与 GitHub 未合并 PR 标题（#4383、#4373、#4329）。最近直接前置为 canonical 三列账函数与 waste 分量闭合；本单增量是有用窗口核时上界与标定步数血缘，未重复既有任务。

## 资源消耗

- 墙钟：约 8 分 40 秒（登记至报告生成）。
- 工具调用：约 45 次（人工计数）。
- 远端作业：0；核数、waited_s、wall_s、rc 均不适用。
- 容器测试：仅纯函数与 pytest，无物理算例。

## 未完成项

- 真实节点上的三列账性能复测：未做，需协调官另派计算单。
- 异模型独立复核：待执行。
- 两个既有无关检查失败：已保留原始证据，未修复，避免扩大本单范围。
