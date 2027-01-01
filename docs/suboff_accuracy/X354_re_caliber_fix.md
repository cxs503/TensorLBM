# X354 · Q6 修复提案：X21 归档 Re 口径（声明 Re vs 碰撞 resolved Re 无披露）

- lane X354 · kind=audit · target=X21 · mission m38009 · 2027-01-01T18:30Z
- 纯容器静态审计：0 求解步、0 远端作业、0 节点·小时。
- 状态：待独立复核（执行者不自批）。

## 1 缺陷（X21 定谳，本单只读引用）

X21（`docs/suboff_accuracy/X21_implied_re_audit.md`，49 项测试全绿）对 4 个
`benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json` 的记账审计：

| 工件 | 声明 Re (`configuration.reynolds`) | 碰撞 Re (`configuration.resolved_reynolds`) | 阶梯比 | X21 实测 C_T/线(声明 Re) |
|---|---|---|---|---|
| S0-A1 | 1.1647265e7 | 1.0e5 | 8.586e-3 | 24.88 |
| S0-A1-G0 | 1.1647265e7 | 1.0e5 | 8.586e-3 | 35.59 |
| S0-A3 | 2.3294530e7 | 1.0e5 | 4.293e-3 | 26.77 |
| S0-A5 | 3.1479095e7 | 1.0e5 | 3.177e-3 | 13.45 |

三个不同声明 Re 共用同一个碰撞 Re=1e5；C_T 按声明 Re 对照 ITTC-1957 摩擦线
产生 13–36× 的误导偏移，而工件内**没有任何字段披露**声明/碰撞两个口径相差
2–5 个量级。X21 结论：其假设「未被证伪，但也未完成区分实验；不得当作已验证」。

## 2 本单交付（只新增文件，不改既有文件）

| 文件 | 作用 |
|---|---|
| `tools/suboff_accuracy/x354_re_caliber_gate.py` | fail-closed Re 口径门：提取声明/碰撞 Re，算阶梯比；阶梯 <1e-2 且无披露字段（`re_ladder` 对象 / `re_ladder_disclosed` / `re_caliber_note`）→ 判缺陷；声明 Re 在场但碰撞 Re 缺失 → 判缺陷（口径不可证）；`--check` 对真实仓 rc=1 |
| `tools/suboff_accuracy/x354_make_re_caliber_patch.py` | 可复跑的最小修复 diff 生成器（幂等：已打补丁的树上重跑产生空 diff） |
| `docs/suboff_accuracy/X354_re_caliber_fix.patch` | 最小修复 diff：4 个 solver_runs 各加 1 个 `configuration.re_ladder` 披露对象（re_declared / re_resolved / resolved_over_declared / note），`git apply --check` 干净，不改任何既有数值 |
| `tools/suboff_accuracy/x354_test_re_caliber_gate.py` | 反例测试 9 项（见 §4） |
| `docs/suboff_accuracy/X354_re_caliber_fix.json` | 证据（程序化生成，零手抄） |

阶梯门限 1e-2 直接取自 X21 预注册证伪条件 (b)：`Re_collision/Re_declared >= 1e-2`
即「无阶梯」。

## 3 关键数值（原样引用，全部来自 X354_re_caliber_fix.json）

- 门对真实仓：**4 工件、4 缺陷、0 错误 → FAIL，rc=1**（缺陷在场，fail-closed）。
- 阶梯比（本门独立复算，与 X21 一致）：8.586e-3 / 8.586e-3 / 4.293e-3 / 3.177e-3。
- 补丁：4 文件、2296 字节、每文件仅新增 1 个 `re_ladder` 字段；
  `git apply --check` 干净；应用后既有数值逐键比对 0 改动。
- 应用补丁后同 4 工件：门判 **ok_disclosed ×4 → PASS，rc=0**（fail→pass 翻转）。

## 4 测试证据

命令：`python3 -m pytest tools/suboff_accuracy/x354_test_re_caliber_gate.py -v`
结果：**9 passed, 0 failed, 0 skipped**（0.88 s，容器内）。

覆盖：未披露阶梯→fail / `re_ladder` 披露→pass / `re_caliber_note` 披露→pass /
无阶梯→pass / 缺碰撞 Re→fail（fail-closed）/ 无 Re 字段→跳过 /
真实仓 4/4 缺陷 rc=1 且阶梯比与 X21 一致（rel 1e-3）/ 补丁翻转 rc=1→rc=0
且既有值逐键不变 / 补丁幂等。

## 5 口径与限制

- 本单**不计算任何 C_T**（0 求解步），故无定常三件、无 `ct_normalization`
  适用项；门只审计 Re 记账字段，不碰 C_T 归一化分母（湿面积口径属
  X55/X321/X335 缺陷，不同问题）。
- 披露字段是**记账修复**，不改变任何物理量：碰撞仍跑在 resolved Re，
  本单只让工件自证口径，使 C_T 与摩擦线/参考值的对照可以按 resolved Re
  重做，消除 13–36× 误导偏移。
- 合入路径由协调官决定（Q6 格式：最小修复 diff + 反例测试，放新文件）。
- 结论口径：偏差 + 参考资格说明，禁「验证通过」；工程验收留给异模型验证单。
