# X308 — SUBOFF 参考链修复提案（X305 遗留缺陷的补丁 + fail-closed 门）

车道 X308（kind=audit；target = X305 对已合并 X52 参考值修复两项交付物的六条发现）。
预注册见黑板 `prereg/X308.json`（先于任何运行写入）。**0 求解器步、0 远端作业、0 GPU、0 节点·小时。**

## 1 结论（偏差 + 参考资格说明）

- 参考链门在当前 main 上 **fail-closed**：15 条阻断违规 / 32 条总计，条款 anchor_provenance, artifact_reference, config_guard, config_guard_divergence, derived_field。
- 在修复树上 **0 条阻断违规**（17 条非阻断，全部为已登记的 superseded 归档/证据副本）。
- 消费者侧集成测试：把已发布基准数字在「原工件 vs 修复工件」下逐字段比对，`results.json` 变化字段 0 / 877，`verdict.json` 变化字段 0 / 98；判定 FAIL → FAIL。
- 即：附体构型参考值污染**没有**改变任何已发布数字（聚合脚本自行按裸艇参考重算），但它留在 8 个可被消费者直接读取的工件字段里，且 AMR 配置类仍会静默继承该参考。
- 本单**不主张**这些工件的 C_T 可用：4 个唯一工件全部未定常（见 §6），本单只修复参考链与派生量自洽性。

## 2 独立复算的缺陷清单

| 工件（消费者域） | 锚点速度 kn | 锚点阻力 N | 存档参考 | 正确参考（注册表推导） | 参考偏移 | 存档误差% | 修复后误差% |
|---|---|---|---|---|---|---|---|
| `S0-A1-G0.json` | 5.92 | 87.4 | 0.003667 | 0.0031420662705313055 | +16.707% | 2949.027241 | 3458.417274 |
| `S0-A1.json` | 5.92 | 87.4 | 0.003667 | 0.0031420662705313055 | +16.707% | 2031.175464 | 2387.223296 |
| `S0-A3.json` | 11.84 | 332.9 | 0.003667 | 0.0029919732879286941 | +22.561% | 1943.222293 | 2404.198878 |
| `S0-A5.json` | 16 | 576.9 | 0.003667 | 0.0028392778547846219 | +29.153% | 2506.030465 | 1163.534778 |

- 消费者域 4 个工件全部带附体构型参考 0.003667（AFF-8）；归档域 4 个副本与消费者域逐字节相同（sha256 一致），证据副本域 4 个（X52 修复件）。
- **新发现 F7（high，超出 X305 范围）**：已合并的 X52 修复把 A1 锚点字面量 `0.003142` 套用到全部 4 个工件，但 A3（11.84 kn）与 A5（16.0 kn）声明的是不同锚点，注册表给出的裸艇参考分别是 `0.0029919732879286941` 与 `0.0028392778547846219`，套用字面量分别造成 +5.014% 与 +10.662% 的参考偏移（后者超过 5% 主门）。
- **新发现 F8（medium）**：`S0-A5` 存档的 `reference_error_pct` 无法由工件内任何字段复现——按运行器公式用 `result.Ct_cv` 复算为 878.327%，存档为 2506.030%，反解出的分子 0.0955631371594 在工件中不存在（最接近的 `drag_stationarity.mean` 相对差 8.2e-04）。
- F6（X305 已登记，本单复现）：`SuboffAMRWallModelConfig.validate()` 不检查 `ct_reference`，裸艇配置默认继承 AFF-8 参考；已合并的 LES 守卫在同样 6 个探针上拒绝 3 个带内值。

## 3 修复包（全部为新增文件，不改既有文件）

| 文件 | 作用 |
|---|---|
| `tools/suboff_accuracy/x308_reference_chain_gate.py` | 参考链 fail-closed 门（8 条款） |
| `tools/suboff_accuracy/x308_remediate_artifacts.py` | 由注册表推导修复值、生成记录与最小补丁 |
| `tools/suboff_accuracy/x308_verify_remediation.py` | 构建修复树并复核门/补丁/探针表 |
| `tools/suboff_accuracy/x308_consumer_integration.py` | 消费者侧集成测试（跑真实聚合脚本两遍） |
| `tools/suboff_accuracy/x308_guard_blast_radius.py` | 守卫补丁对既有测试的爆破半径 |
| `tools/suboff_accuracy/x308_test_reference_chain_gate.py` | pytest（27 项） |
| `docs/suboff_accuracy/X308_reference_chain_remediation.json` | 修复记录（12 条，含 sha256 与修复值） |
| `docs/suboff_accuracy/X308_artifact_reference_fix.patch` | 消费者域工件原地修复补丁（每工件 2 行） |
| `docs/suboff_accuracy/X308_amr_guard.patch` | AMR 守卫补丁（rel_tol 语义，与已合并 LES 守卫一致） |
| `docs/suboff_accuracy/X308_amr_guard_callsites.patch` | 配套调用点补丁（既有裸艇微算例声明 `ct_reference=0.0`） |

范围策略：消费者域（`benchmarks/`）原地修复；归档快照（`development/archived/`）与既有证据副本（`docs/suboff_accuracy/x52_fixed/`）**不改写**，由修复记录声明 superseded 并携带修复值，门据此把它们的违规降级为非阻断告警。

## 4 门的结果

| 树 | rc | 阻断违规 | 总违规 | 条款 |
|---|---|---|---|---|
| 当前 main | 1 | 15 | 32 | anchor_provenance, artifact_reference, config_guard, config_guard_divergence, derived_field |
| 修复树 | 0 | 0 | 17 | anchor_provenance, artifact_reference, derived_field |

补丁 `git apply --check`：`X308_amr_guard.patch` rc=0；`X308_amr_guard_callsites.patch` rc=0；`X308_artifact_reference_fix.patch` rc=0。

### 守卫探针表（修复树）

| 配置类 | 探针 | 带内（应拒） | 实测 |
|---|---|---|---|
| `SuboffWallModelLesConfig` | 0.003667 | True | rejected |
| `SuboffWallModelLesConfig` | 0.0036670000001 | True | rejected |
| `SuboffWallModelLesConfig` | 0.003668 | True | rejected |
| `SuboffWallModelLesConfig` | 0.0036743 | False | accepted |
| `SuboffWallModelLesConfig` | 0.0036633 | False | accepted |
| `SuboffWallModelLesConfig` | 0.003142 | False | accepted |
| `SuboffAMRWallModelConfig` | 0.003667 | True | rejected |
| `SuboffAMRWallModelConfig` | 0.0036670000001 | True | rejected |
| `SuboffAMRWallModelConfig` | 0.003668 | True | rejected |
| `SuboffAMRWallModelConfig` | 0.0036743 | False | accepted |
| `SuboffAMRWallModelConfig` | 0.0036633 | False | accepted |
| `SuboffAMRWallModelConfig` | 0.003142 | False | accepted |

## 5 守卫补丁的爆破半径

| 臂 | 测试文件 | 摘要 | rc |
|---|---|---|---|
| `current_tree_control` | `test_suboff_amr_observer_bracket.py` | 8 passed, 1 skipped, 1 warning in 14.95s | rc=0 |
| `current_tree_control` | `test_suboff_amr_wallmodel_runner_f5.py` | 11 passed, 1 warning in 13.96s | rc=0 |
| `source_guard_only` | `test_suboff_amr_observer_bracket.py` | 4 failed, 4 passed, 1 skipped, 1 warning in 4.35s | rc=1 |
| `source_guard_only` | `test_suboff_amr_wallmodel_runner_f5.py` | 5 failed, 6 passed, 1 warning in 5.16s | rc=1 |
| `source_guard_plus_call_sites` | `test_suboff_amr_observer_bracket.py` | 8 passed, 1 skipped, 1 warning in 13.11s | rc=0 |
| `source_guard_plus_call_sites` | `test_suboff_amr_wallmodel_runner_f5.py` | 11 passed, 1 warning in 15.34s | rc=0 |

结论：源守卫**单独**合入会打断 9 个既有裸艇微算例测试（它们的夹具继承了 AFF-8 参考）；与配套调用点补丁一起合入后，既有测试全绿。补丁必须成对合入。

## 6 局限与未做

- 4 个唯一工件全部**未定常**：半窗漂移 8.8%–123.1%、CI95 4.7%–116.6%、线性趋势 15.6%–174.8%，主导周期 2.000–2.013 步（Nyquist 模态）；且 `resolved_reynolds`=1e+05 与锚点 Re（1.165e+07–3.148e+07）差两个量级。**这些工件的任何 C_T 都不可引用**；修复只让参考链与派生量自洽。
- 未重跑任何求解器；未验证 AMR 守卫在真实 AMR 运行中的行为（仅 `validate()` 探针）。
- 未合入 src：按车道纪律只交付补丁与新文件，合入路径由协调官决定。
- 参考口径沿用工件自身的 `rho_kg_m3` 与 `wsa_m2`（实验 WSA 5.998 m²）；X55 记录的解析湿面积偏差（−0.107%）不在本单范围。
- 独立复核未做。

## 7 复现

```bash
python3 tools/suboff_accuracy/x308_reference_chain_gate.py --json <tmp>/gate.json
python3 tools/suboff_accuracy/x308_remediate_artifacts.py \
    --record-out docs/suboff_accuracy/X308_reference_chain_remediation.json \
    --patch-out docs/suboff_accuracy/X308_artifact_reference_fix.patch
python3 tools/suboff_accuracy/x308_verify_remediation.py \
    --out docs/suboff_accuracy/X308_remediation_verification.json
python3 tools/suboff_accuracy/x308_consumer_integration.py \
    --out docs/suboff_accuracy/X308_consumer_integration.json
python3 tools/suboff_accuracy/x308_guard_blast_radius.py build --tree <tmp>/x308_blast
python3 -m pytest tools/suboff_accuracy/x308_test_reference_chain_gate.py -q
```

待独立复核。
