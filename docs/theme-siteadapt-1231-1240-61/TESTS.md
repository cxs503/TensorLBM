# 测试证据（theme-siteadapt-1231-1240-61）

所有命令均在容器内、工作树根目录执行；下列行是 pytest 的原样结尾行。

## 1 本单新增测试

```
$ python3 -m pytest tests/test_theme_siteadapt_1231_1240_61_fastpath_ledger_audit.py -q
6 passed, 1 warning in 10.20s
```

覆盖：审计器变异自检（20 类变异全部拒绝、0 崩溃、合法记录接受）、负浪费记录被拒、
重复键/非有限 JSON 被拒、基准新增 `ledger_violations` 护栏（越界 / 负有用窗口 / 非有限）、
真实微冒烟记录端到端审计（阻断项为空 + 6 类语义提示齐全）、
相位探针（进程树轮询 CPU 与内核子进程记账一致 + 同一次运行的规范三列账）。

## 2 审计器变异自检（落盘证据）

```
$ python3 tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py --selftest \
      --out docs/theme-siteadapt-1231-1240-61/auditor_selftest.json
```

`auditor_selftest.json`：`n_mutations=20`、`n_rejected=20`、`n_crashes=0`、
`legitimate_accepted=true`、`ok=true`。

## 3 既有测试（回归检查）

```
$ python3 -m pytest tests/test_theme_siteadapt_1230_0222_98_sres_contract.py -q
31 passed, 1 warning in 0.35s
```

修复前（`benchmarks/suboff_fast_cpu_node.py` 为合并三列账后的版本、本单改动之前）：
`1 failed, 30 passed`，失败项
`test_main_returns_failure_when_any_repeat_fails`（`KeyError: 'utilization'`）。
把该文件临时换回三列账合并前的版本后同一测试 `1 passed`，
证明这是已合并改动带来的既有回归，而非本单引入；本单在 `summarize()` 内修复。

```
$ python3 -m pytest tests/test_theme_siteadapt_1231_0624_44_three_col_ledger.py \
      tests/test_suboff_fast_cpu_node_smoke.py -q
9 passed, 1 warning in 57.23s
```

即：已合并的三列账自带测试（4 项）与基准冒烟契约（5 项）在本单改动后全部通过，
三列的数值与语义未被改动。

## 4 未运行的检查

- 未在远端队列上运行（本次结论只需要同一次运行内的比值，容器微冒烟已足够）；
- 未做指令级忙等分离（无硬件计数器），如实记为未量化；
- 未跑全仓测试套件（仅跑了与被改动文件直接相关的 4 个测试文件）。
