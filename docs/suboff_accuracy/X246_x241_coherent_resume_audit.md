# X246 — X241 同步内嵌/override 续跑元数据审计

## 1. 案例介绍

本单审计 SUBOFF 续跑归档的元数据证据门，不运行流体求解器。输入来自 X241 已归档的同构续跑夹具：前序工件 2 个力史样本（step 1–2），当前工件 2 个新样本（step 3–4），另有 runner-carried-prefix 形态。物理背景是 AFF-1 裸艇阻力计算，但本单只检查续跑元数据合同，不计算或评价 C_T。

X241 已保证调用方 override 与 current 内嵌对象一致；本单覆盖其残余路径：二者被同步篡改时，非身份字段仍可进入合并工件。

## 2. 方法

X246 在委托 X241 前执行以下 fail-closed 检查：

1. `benchmark_meta` 与 `configuration` 的键集合必须与前序工件一致，拒绝新增审批/验证/定常声明。
2. 除 `chunks/steps/n_series_samples` 外的元数据必须与前序工件逐字段类型敏感一致。
3. 除 `steps/resumed_from_step` 外的配置必须与前序工件一致；因此 `warmup_steps` 不可在续跑中漂移。
4. 当前 `steps`、`n_series_samples` 必须与当前力史一致；`resumed_from_step` 必须等于前序最后步号。
5. `chunks` 必须等于前序 chunks 追加一条 production 来源记录：`steps=前序 meta.steps`、`n_series=len(前序力史)`、`resumed_from_step=前序 meta.resumed_from_step`。
6. 通过上述检查后才调用 X241 的 override 绑定与 X236/X231 合并门。

## 3. 计算结果

- 预声明变异：**16**；X241 假接受 **16/16**。
- 其中 **12/16** 的变异实际进入合并工件；其余由摘要重算或既有检查归一化。
- X246 拒绝 **16/16**，合法控件接受 **6/6**，X241/X246 崩溃均为 **0/0**。

| 变异 | X241 接受 | 进入合并工件 | X246 接受 | X246 拒绝原因 |
|---|---:|---:|---:|---|
| `coherent_warmup_shift` | true | true | false | current configuration.warmup_steps conflicts with previous artifact |
| `coherent_warmup_bool` | true | true | false | current configuration.warmup_steps conflicts with previous artifact |
| `coherent_resumed_shift` | true | true | false | current configuration.resumed_from_step does not match previous last step |
| `coherent_resumed_null` | true | true | false | current configuration.resumed_from_step must be an integer |
| `coherent_config_steps_shift` | true | false | false | current configuration.steps does not match current force series |
| `coherent_meta_steps_shift` | true | false | false | current benchmark_meta.steps does not match current force series |
| `coherent_meta_n_series_shift` | true | false | false | current benchmark_meta.n_series_samples does not match current force series |
| `coherent_chunks_cleared` | true | true | false | current benchmark_meta.chunks does not match production resume provenance |
| `coherent_chunks_n_series` | true | true | false | current benchmark_meta.chunks does not match production resume provenance |
| `coherent_chunks_resumed_from_step` | true | true | false | current benchmark_meta.chunks does not match production resume provenance |
| `coherent_chunks_steps` | true | true | false | current benchmark_meta.chunks does not match production resume provenance |
| `coherent_chunk_extra_approval` | true | true | false | current benchmark_meta.chunks does not match production resume provenance |
| `coherent_meta_extra_approval` | true | true | false | current benchmark_meta keys differ from previous artifact: missing=[], extra=['engineering_acceptance'] |
| `coherent_config_extra_verification` | true | true | false | current configuration keys differ from previous artifact: missing=[], extra=['verification'] |
| `coherent_meta_extra_stationarity` | true | true | false | current benchmark_meta keys differ from previous artifact: missing=[], extra=['stationarity'] |
| `inconsistent_one_then_three_legacy_control` | true | false | false | current benchmark_meta.n_series_samples does not match current force series |

### 合法控件

| 控件 | X241 接受 | X246 接受 | 合并步号 |
|---|---:|---:|---|
| `canonical_safe_merge` | true | true | [1, 2, 3, 4] |
| `json_roundtrip` | true | true | [1, 2, 3, 4] |
| `reordered_keys` | true | true | [1, 2, 3, 4] |
| `runner_carried_prefix` | true | true | [1, 2, 3, 4] |
| `valid_one_then_three_chunks` | true | true | [1, 2, 3, 4] |
| `inherited_benign_note` | true | true | [1, 2, 3, 4] |

## 4. 结果图

本单是零求解器步的静态数据合同审计，没有速度/压力/阻力场量，故不生成场量云图或物理对比曲线。上表与机器可读 JSON 是完整证据；论文级平台报告会明确说明无图原因。

## 5. 注意点与局限

- X241 的 `one_then_three_chunks` 旧控件只截断力史，没有同步修正 `resumed_from_step`、`n_series_samples` 与 chunk 的 `n_series`；X246 将其作为预声明反例拒绝，并另建按 production 语义修正的合法控件。
- 严格门拒绝 current-only 未知字段；前后序共同继承的 benign note 仍接受。这是有意的证据合同收紧，兼容性影响应独立复核。
- 实现与测试由同一执行者完成；异模型独立复核未运行。
- 未运行求解器、未使用远端或 GPU、未评价统计定常、网格收敛或工程 C_T 精度。

## 6. 误差判定与处置

本单没有实验参考值，也不声称物理误差百分比。X241 的合同缺陷量为 **16/16 假接受**，其中 **12/16 持久化**；X246 对应拒绝 **16/16**。是否 SUBOFF C_T 相对实验值小于 3% **未评估**，原因是没有物理计算且本单不在参考精度范围内。

处置：**请求在 X241 作为 SP1 证据权威前修复或集成 X246 的语义绑定**；X246 伴随门实现完成，待独立复核。

## 7. 复现与资源

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x246_x241_coherent_resume_audit.py --build docs/suboff_accuracy/X246_x241_coherent_resume_audit.json
PYTHONPATH=. python3 tools/suboff_accuracy/x246_x241_coherent_resume_audit.py --check docs/suboff_accuracy/X246_x241_coherent_resume_audit.json
PYTHONPATH=. python3 -O tools/suboff_accuracy/x246_x241_coherent_resume_audit.py --check docs/suboff_accuracy/X246_x241_coherent_resume_audit.json
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x246_test_x241_coherent_resume_audit.py
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x241_test_x236_override_binding_audit.py tools/suboff_accuracy/x246_test_x241_coherent_resume_audit.py
```

测试：X246 聚焦 **41 passed**；X241+X246 合并 **93 passed**；0 failed，0 skipped。资源：0 求解器步、0 远端作业、0 GPU 作业、0 节点·小时。
