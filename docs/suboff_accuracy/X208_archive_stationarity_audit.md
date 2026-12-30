# X208 — X200 归档定常复审的独立对抗审计

**Disposition: REQUEST_CHANGES；待异模型独立复核。**

## 1. 案例、契约与参考资格

审计对象是 X200 归档力史复审（目标提交 `f0893e42ee4c171a49d190a01e780033621759ed`）及其四份输入：
`S0-A1-G0`、`S0-A1`、`S0-A3`、`S0-A5`。冻结协议要求：热身至少 2 个流经时间（FTT），采样窗口至少占总步数 20%，至少 8 个完整 FTT 块，两半均值差不超过 2%，后半段趋势不超过 1%，FTT 分块 CI95 不超过 1%。

本单只审计归档定常性与延长账，不重新计算物理阻力。四份归档的 X200 分类为 0/4 定常，本审计复现该分类；但没有求解器运行、没有实验 C_T 对比，因此**不能回答物理偏差是否 <3%**。涉及船舶安全的工程结论不替代专业审查与签审。

## 2. 方法与执行路径

1. 对 X200 源码、X200 输出和四份归档逐一绑定 SHA-256。
2. 独立校验稠密力史的长度、有限数值和连续 `step` 标签。
3. 从 `grid_shape[0]/lattice_speed` 独立计算 FTT，并复用冻结 X59 门获得统计量。
4. 独立执行结构下限公式：目标热身 = max(现有热身, 2 FTT)；目标采样 = max(8 FTT, 目标热身 × 20% / 80%)；最少新增步数 = 目标总步数 − 现有总步数。与 X124 `extension_plan` 逐项交叉核对。
5. 用真实 `S0-A1-G0` 力史重复十次构造 12000 步控件，保持原几何与格速，使控件已有 10 个完整 FTT 块但统计未定常，以检验 `can_save`。
6. 交换真实归档的 step 1/2 标签，检验 X200 是否忽略证据身份。
7. 对严格证据门执行 16 类预声明单概念变异和 4 个合法排序控件。

复现命令：

```bash
PYTHONPATH=$PWD:$PWD/src python3 tools/suboff_accuracy/x208_archive_stationarity_audit.py --check
PYTHONPATH=$PWD:$PWD/src pytest -q tools/suboff_accuracy/x208_test_archive_stationarity_audit.py
```

## 3. 计算结果

| 归档 | FTT（步） | 热身 FTT | 完整块 | X200 延长步数 | 协议结构下限 | 少算步数 | X200 定常 | X200 can_save |
|---|---:|---:|---:|---:|---:|---:|---|---|
| S0-A1-G0 | 1000.000000 | 0.600000 | 0 | 8000 | 8800 | 800 | false | false |
| S0-A1 | 1333.333333 | 0.450000 | 0 | 10667 | 12134 | 1467 | false | false |
| S0-A3 | 1333.333333 | 0.450000 | 0 | 10667 | 12134 | 1467 | false | false |
| S0-A5 | 1333.333333 | 0.450000 | 0 | 10667 | 12134 | 1467 | false | false |

四份归档均为 0 个完整 FTT 块，CI95 不可用，分类复现为未定常。X200 的延长步数在 4/4 归档上低于协议结构下限：`S0-A1-G0` 少算 800 步，其余三份各少算 1467 步。

构造控件结果：总步数 12000，热身 2000，FTT 1000.0，完整块 10；两半均值差 4.126948600%，趋势 12.580495634%，CI95 6.575829619%。X200 返回 `stationary=false`、`estimated_steps_to_stationary=0`、`can_save=true`；严格门返回 `stationary=false`、`can_save=false`。该控件只是真实序列的构造延伸，不是物理运行。

step 标签变异：X200 输出完全不变，严格门拒绝。严格门对 16/16 预声明变异全部拒绝，对 canonical 与 4/4 合法排序控件接受。

## 4. 严重度排序的发现

### X208-F1 — HIGH：延长步数漏掉 ≥2 FTT 热身

X200 `estimate_steps_needed` 只按 `8 − 当前完整块` 乘 FTT，未把现有热身推进到 2 FTT，也未核对 20% 采样窗口。四份真实归档全部受影响；结构下限必须同时覆盖新热身和后续 8 个 FTT 采样块。复现：运行 `--check`，查看 `archives[*].shortfall_steps`。

### X208-F2 — HIGH：`can_save` 在统计未定常时假接受

X200 使用 `can_save = stationary or estimated_steps == 0`。当完整块已 ≥8、但漂移/趋势/CI95 超限时，`estimated_steps==0` 使 `can_save=true`。构造控件以 10 个完整块、CI95 6.575829619% 复现 1/1 假接受。复现：运行 `--check`，查看 `derived_control.target_false_accept=true`。

### X208-F3 — MEDIUM：力史身份未绑定且 step 标签被忽略

X200 计算了 `steps` 列表却从未使用，输出不含源路径或 SHA-256。交换 step 1/2 标签后，X200 输出逐字段不变；严格门按连续、唯一、有序标签拒绝。复现：运行 `--check`，查看 `step_label_mutation`。

## 5. 严格门变异覆盖

- `source_sha256_flip`: rejected
- `source_path_alias`: rejected
- `target_commit_alias`: rejected
- `run_id_alias`: rejected
- `total_steps_bool`: rejected
- `warmup_steps_string`: rejected
- `flow_through_zero`: rejected
- `n_blocks_inflated`: rejected
- `stationary_true`: rejected
- `can_save_true`: rejected
- `extension_understated`: rejected
- `statistical_guarantee_true`: rejected
- `extra_run_key`: rejected
- `drop_run`: rejected
- `duplicate_run`: rejected
- `ci95_string`: rejected

合法控件仅改变 `runs` 与 `sources` 的排列顺序；严格门按身份集合校验，4/4 接受。canonical 证据接受，X200 风格的少算延长步数证据被拒绝。

## 6. 未执行项与独立性限制

- 未运行求解器，未生成本地或远端物理力史。
- 未预测延长后的未来漂移、趋势或 CI95；结构下限不保证统计定常。
- 未做实验 C_T 对比、网格收敛或工程验收。
- 统计量复用冻结 X59 门；FTT、窗口、完整块和结构下限由本单独立复算。
- 本单与 X200 由同一执行者完成，异模型独立复核尚未进行；不得把本审计视为工程验收。

## 7. 过度声明与处置

X200 的“0/4 可救”当前分类可复现，但 `estimated_steps_to_stationary` 不是协议结构下限，`can_save` 也不等价于统计定常。X200 输出还不能证明来源未被替换或 step 标签未损坏。据此对 X200 作出 **REQUEST_CHANGES**；本单不修改既有文件。

建议修复：

1. 用 X124 的 `extension_plan` 语义替换 `estimate_steps_needed`，并明确 `statistical_success_guaranteed=false`。
2. 将 `can_save` 定义为当前 `stationary`，删除 `or estimated_steps == 0`。
3. 输出源路径、SHA-256、warmup FTT、窗口比例、完整块和全部失败原因。
4. 拒绝非连续、重复、乱序或非有限力史。
5. 增加“≥8 块但统计未定常”和四份归档精确延长下限回归测试。

## 8. 证据与图件说明

机器证据：`docs/suboff_accuracy/X208_archive_stationarity_audit.json`。本单只有归档力史和证据门分析，没有速度/压力场，故仓内不附场量云图；API 进展报告另附力史与延长账比较图。
