# X235 — X231 续跑合并工件输出绑定残余审计
**Disposition: REQUEST_CHANGES；待异模型独立复核。**
## 1. 案例、契约与参考资格
审计对象为 X231（提交 `f0152e4d45a8b106c2ae3731c2c4593e3a723e56`）的 `validate_merged_artifact`。X231 的合同是“claimed merge 必须与 fresh safe merge 一致”，并已覆盖身份、部分配置、力史和 `SUMMARY_KEYS`。本单检验其输出字段覆盖是否完整。
输入为 X231 归档的真实 4 样本同构续跑证据；本单不重新运行求解器，因此不声称复现物理 C_T，也不回答主锚偏差是否 <3%。该微算例仅作为证据门测试夹具。涉及船舶安全的工程结论不替代专业审查与签审。
## 2. 方法与执行路径
1. 从 X231 证据构造 fresh safe merge。
2. 对 merged 工件施加预注册的 12 类单字段篡改。
3. 分别调用 X231 与 X235 验证器；X235 在 X231 之上增加关键字段合同检查和完整 JSON 工件精确绑定。
4. 运行 6 类合法控件，覆盖 canonical、JSON roundtrip、键重排、runner-carried prefix、1+3 分块和 benign `audit_note`。
5. 一键 `--check` 从源码与输入重算证据并逐字段比较。
预注册：`docs/suboff_accuracy/X235_prereg.json`；机器证据：`docs/suboff_accuracy/X235_x231_output_binding_audit.json`；验证记录：`docs/suboff_accuracy/X235_verification.json`。
## 3. 计算结果
- X231 假接受：**12/12**。
- X235 拒绝：**12/12**。
- 合法控件：X231 **6/6**，X235 **6/6**。
- 求解器步、远端作业、GPU、节点小时均为 **0**。
| 变异 | 改动路径 | X231 | X235 |
|---|---|---:|---:|| reference_area_scale | `result.reference_area` | 假接受 | 拒绝 || reference_area_bool | `result.reference_area` | 假接受 | 拒绝 || reference_area_string | `result.reference_area` | 假接受 | 拒绝 || warmup_steps_shift | `configuration.warmup_steps` | 假接受 | 拒绝 || warmup_steps_bool | `configuration.warmup_steps` | 假接受 | 拒绝 || resumed_from_step_shift | `configuration.resumed_from_step` | 假接受 | 拒绝 || resumed_from_step_null | `configuration.resumed_from_step` | 假接受 | 拒绝 || chunks_cleared | `benchmark_meta.chunks` | 假接受 | 拒绝 || chunks_count_tampered | `benchmark_meta.chunks.0.n_series` | 假接受 | 拒绝 || result_extra_approval | `result.engineering_approved` | 假接受 | 拒绝 || config_extra_verification | `configuration.wall_model_verified` | 假接受 | 拒绝 || meta_extra_stationarity | `benchmark_meta.stationarity_status` | 假接受 | 拒绝 |
| 合法控件 | 样本数 | X231 | X235 |
|---|---:|---:|---:|| canonical_safe_merge | 4 | 接受 | 接受 || json_roundtrip | 4 | 接受 | 接受 || reordered_keys | 4 | 接受 | 接受 || runner_carried_prefix | 4 | 接受 | 接受 || one_then_three_chunks | 4 | 接受 | 接受 || benign_audit_note | 4 | 接受 | 接受 |
## 4. 严重度排序与证据
### F1 — HIGH：参考面积未绑定，可直接篡改 C_T 归一化口径
`result.reference_area` 不在 `SUMMARY_KEYS` 中，X231 对缩放、布尔和字符串三类篡改均返回空错误。X235 拒绝 3/3，诊断分别指向数值不一致或类型/正数合同。
### F2 — HIGH：热身与续跑来源元数据未绑定
`configuration.warmup_steps` 与 `configuration.resumed_from_step` 不在 `CONFIG_IDENTITY_KEYS` 中。移位、布尔混淆和置空共 4 类篡改被 X231 全部假接受；这些字段直接影响定常窗口解释和续跑来源审计。X235 拒绝 4/4。
### F3 — MEDIUM：分块来源清单未绑定
`benchmark_meta.chunks` 可被清空或伪造 `n_series`，X231 仍接受。X235 通过完整工件绑定拒绝 2/2。
### F4 — HIGH：未绑定审批/验证/定常声明可被注入
merged 的 `result.engineering_approved`、`configuration.wall_model_verified`、`benchmark_meta.stationarity_status` 额外键均被 X231 忽略。X235 以精确键集拒绝 3/3。合法控件中的 benign `audit_note` 因来自 current 且进入 fresh safe merge，仍被接受。
## 5. 复现、测试与偏差
```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x235_x231_output_binding_audit.py --build docs/suboff_accuracy/X235_x231_output_binding_audit.json
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x235_x231_output_binding_audit.py --check
PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x235_test_x231_output_binding_audit.py
```
本单 pytest：**34 passed, 0 failed, 0 skipped**；X231+X235 联合回归：**76 passed, 0 failed, 0 skipped**（1 个第三方弃用警告）。
预注册后首次运行出现 5/6 合法控件接受：JSON roundtrip 把定常辅助函数产生的 tuple 变成 list。修正仅为在比较前对双方做 JSON 规范化，未改变预声明变异或控件集合；最终 6/6。
## 6. 误差判定、限制与未运行项
- 本单没有物理参考值，不能判定 C_T 偏差是否 <3%；该问题为 **not_applicable**，不是通过。
- 证据门指标：X231 对非法输出假接受 12/12（目标 0/12）；X235 为 0/12 假接受、0/6 合法误拒。
- 未运行：生产 driver 集成、全仓测试、远端/GPU 求解、物理定常与主锚精度、并发文件替换、权限与资源耗尽测试。
- 独立性限制：实现与测试由同一执行者完成；未由异模型独立复核。X231 的原始微算例未在本单重跑。
## 7. 夸大声明与处置
X231 自称严格合并门，但其“strict”目前只覆盖选定字段，不能覆盖完整 merged 工件；该完成声明在输出绑定范围内被证伪。X235 只证明证据门缺陷与修复提案，不证明工程可用。
**处置：REQUEST_CHANGES。** 建议将 X235 的关键字段合同检查和完整工件精确绑定移植进 X231，或在生产入口调用 X235 累积门；由独立验证单确认集成与回归。
