# X328 — 独立复核已合并 m37673「三列账分母盲区修复」（PR #4725）

- 时间: 2027-01-01T03:52Z（容器，纯函数，无求解器、无远端作业）
- 对象: `benchmarks/suboff_fast_cpu_node.py` 新增 `ledger_denominator_audit()` +
  `run_repeat` 合并逻辑 + 证据 `docs/evidence/theme-siteadapt-1231-2305-57/blindspot_demo.json`
- 预注册: `prereg/X328.json`（kind=audit, target=m37673，先于任何运行写入）
- 工具: `tools/suboff_accuracy/x328_denom_audit_independent.py`
- 测试: `tools/suboff_accuracy/x328_test_denom_audit_independent.py`（7 passed, 0 failed, 0 skipped）
- 证据: `docs/suboff_accuracy/X328_denom_audit_independent.json`

## 裁决（六组检查全过，all_pass=true）

| 组 | 检查 | 结果 |
|---|---|---|
| A | demo JSON 全部派生数字零共享复算（true_cpu_util=100/(50·16)=0.125、stored=0.25、rel_err=1.0、closure=1.0、分量求和=total、eff=stored、waste=1−stored） | 最大偏差 0.0（≤1e-12 门） |
| B | 旧门 `ledger_violations` 对坏记录（stored 0.25 vs true 0.125，闭包=1）返回 `[]` | 复现，盲区属实 |
| C | 1001 点 cpu_util∈[0,1] 扫描：自产记录（eff=u, waste=1−u）触发 CLOSURE_BROKEN 次数 | 0/1001（闭包检查对自产记录恒不触发，与 m37673 主张一致） |
| D | 自写零共享突变矩阵：10 突变（核数/墙钟 factor-2 公式错、分量双计/漏计、tol 边界 2^-9 与 2^-9+1e-9、util 0/1、负 total、分子双计）+ 4 控件（正确、10× 尺度、3 位小数舍入、tol 内） | 9/9 需旗突变全部被新审计捕获；4/4 控件 0 误报；**旧门对全部 10 突变均返回 `[]`**（盲区对每类系统性错误都成立） |
| E | tol=2e-3 标定：3 位小数舍入在 wall≥0.1 s 下最大偏差 9.42e-4 < 2e-3，最坏舍入记录审计返回 `[]` | 通过 |
| F | 集成：`run_repeat` 调用审计并把旗并入 `ledger_violations`（静态源码检查 + `dict.fromkeys` 去重行为） | 通过 |

## 结论口径（偏差 + 参考资格说明，禁「验证通过」）

- m37673 的三项主张（盲区存在、新审计捕获系统性 cpu_util 错误、tol 标定合理）在本审计的
  零共享复算下**全部成立**；偏差：无（A 组最大偏差 0.0）。
- 参考资格：本审计为容器内纯函数复核，未运行求解器、未产生 C_T；对「修复正确且完整」的
  判定限于 `ledger_denominator_audit` 的函数级行为与 `run_repeat` 的合并接线，不含
  端到端基准运行（`run_repeat` 需真实作业，超出本单预算）。
- 已知局限（非缺陷，记录在案）：
  1. 默认 tol=2e-3 在二进制浮点下不可精确表示：实数意义下恰好等于 tol 的偏差
     （0.125+2e-3 与 0.125 之差 = 0.0020000000000000018）会被严格 `>` 比较判为超差。
     灰区，不影响 O(0.1) 量级系统性错误的检出；本审计用 2^-9（可精确表示）验证了
     严格 `>` 的边界语义（恰好 tol 不旗、tol+1e-9 旗）。
  2. 审计只能发现「存储原语 vs 存储 cpu_util」的不一致：若 `n_cpus_allowed` 或
     `wall_external_s` 本身被错存（原语级错误），且 cpu_util 与错存原语自洽，则两条旗
     都不触发——这与 m37673 文档声明的契约一致（core 分母是亲和掩码而非请求核数），
     属契约边界而非实现缺陷。
- 状态: 待独立复核（执行者不自批）。
