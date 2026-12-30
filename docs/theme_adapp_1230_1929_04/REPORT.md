# DONE — GEMM population gate rejects 5/5 invalid layouts; 179 tests pass

## 1. 案例介绍

本单处理船舶几何优化可微求解链的输入可信度问题。`differentiable_step_gemm` 是 SUBOFF 阻力/几何梯度链的公共可微步入口；其 population 张量合同此前只覆盖 rank、方向数、空间尺寸和 dtype，没有覆盖 layout 与 device 物化状态。非 dense 或非物化状态可能静默返回 meta 结果，或把后端 `RuntimeError` 误记为求解失败，从而污染 C_T 梯度证据与故障归因。

工程映射：`scenario=infra-for:suboff`；`serves=pending-card`，移动“SUBOFF AD 优化输入合同 fail-closed 正确性”指标。本单不声称完成 C_T 物理精度验收。

## 2. 方法

预声明 5 类可构造非法 population：meta、sparse COO、sparse CSR、sparse BSR、nested jagged。先在修复前记录原始失败模式与 8 组合法控件哈希，再在 `_validate_population` 的 shape 检查前增加 dense-strided 与 concrete-device 门。修复后重跑同一探针，要求：

1. 5/5 非法输入在碰撞前以契约 `ValueError` 拒绝；
2. FP32/FP64 × split/packed × contiguous/noncontiguous 共 8 组合法控件，其 output、`grad_f`、`grad_tau` 与修复前逐位一致；
3. FP64 合法控件的 tau AD 梯度对中心差分相对误差 ≤ `1e-06`；
4. 既有 population、tau、roll-step、roll-mask 回归测试全部通过。

MKLDNN 张量在当前构建不可构造，作为 `not_run` 显式记录，不计入 5 类可构造验收。

## 3. 计算结果

### 3.1 修复前后汇总

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 非法输入总数 | 5 | 5 |
| 静默接受数 | 1 | 0 |
| 契约拒绝数 | 0 | 5 |
| 合法控件数 | 8 | 8 |
| 合法控件全部有限 | True | True |
| 最大 tau AD/FD 相对误差 | 6.052e-11 | 6.052e-11 |
| MKLDNN 未运行项 | 1 | 1 |

### 3.2 非法输入契约

| case | layout | device | error_type | message | contract_pass |
|---|---|---|---|---|---|
| meta | torch.strided | meta | ValueError | f must be on a concrete device | True |
| sparse_coo | torch.sparse_coo | cpu | ValueError | f must be a dense strided tensor | True |
| sparse_csr | torch.sparse_csr | cpu | ValueError | f must be a dense strided tensor | True |
| sparse_bsr | torch.sparse_bsr | cpu | ValueError | f must be a dense strided tensor | True |
| nested_jagged | torch.jagged | cpu | ValueError | f must be a dense strided tensor | True |

### 3.3 合法控件逐位与梯度证据

哈希仅显示前 16 位；完整值见 `results.json`。`baseline_comparison.valid_all_bitwise_match=True`。

| case | output sha256 | grad_f sha256 | grad_tau sha256 | tau AD/FD rel |
|---|---|---|---|---:|
| float32/packed/contiguous | 8e3d7efbabf8b990… | 90c629a7e7c8a376… | 7837fe57daf57870… | — |
| float32/packed/noncontiguous | aa15745898fc9df6… | d9b5fa11dc8e72a2… | df4588c3d35e4706… | — |
| float32/split/contiguous | a3261e64bfacd811… | 90c629a7e7c8a376… | 7837fe57daf57870… | — |
| float32/split/noncontiguous | d4438b9e0a46776e… | d9b5fa11dc8e72a2… | df4588c3d35e4706… | — |
| float64/packed/contiguous | 5bcd5d65d9b98155… | 4faae0e45820e4f2… | ab58f3d43d8e4116… | 2.0190790390827295e-11 |
| float64/packed/noncontiguous | 5f5a87afe1e28e1c… | 092b418730683aff… | df712cacf1079c74… | 2.6880414363839927e-11 |
| float64/split/contiguous | e5d74a05c51b87ec… | 4faae0e45820e4f2… | ab58f3d43d8e4116… | 6.051548217649664e-11 |
| float64/split/noncontiguous | 36457920c8ba4c9a… | 092b418730683aff… | edca0f9b91491b5c… | 6.03243471835525e-11 |

## 4. 结果图

本单是后端输入合同修复，不产生物理场量云图或 C_T 曲线；因此不嵌入 matplotlib 图。可审计证据为原始 JSON、完整张量哈希、失败模式表与 pytest 原始输出。该取舍符合“纯文档/后端任务无图必须写明理由”的报告要求。

## 5. 注意点

- 修复前 meta population 被静默接受；3 类 sparse population 与 nested jagged 泄漏后端 `RuntimeError`。
- 修复只增加 4 行公共入口校验；合法非连续 dense strided 视图仍 accepted，未改变数值路径。
- MKLDNN 用例因当前构建不支持构造而 `not_run`，未以 mock 代替。
- 本单未跑完整测试套件，未做远端作业，未做 SUBOFF 物理算例。
- 执行者不得自批工程可用；结论为“待独立复核”。

## 6. 误差判定

- 关键梯度量：tau AD 对中心差分最大相对误差 = `6.052e-11`，阈值 = `1.0e-06`。
- 是否 <3%：**是**，AD/FD 相对误差远低于 3%。
- C_T/实验物理误差：**未测**；本单只验证输入合同与梯度数值一致性，不声称船舶性能精度验收。

## 7. 命令与退出码

| 命令 | 退出码 | 结果 |
|---|---:|---|
| `PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_1929_04_population_materialization_contract.py --record-baseline --output docs/theme_adapp_1230_1929_04/baseline.json` | 0 | 修复前 1 接受、0 契约拒绝 |
| `PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_1929_04_population_materialization_contract.py --check --baseline docs/theme_adapp_1230_1929_04/baseline.json --output docs/theme_adapp_1230_1929_04/results.json` | 0 | 5/5 拒绝、8/8 逐位一致、PASS |
| `PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_adapp_1230_1929_04_population_materialization_contract.py -q` | 0 | 18 passed |
| `PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_adapp_1229_2127_15_population_contract.py tests/test_theme_adapp_1229_1825_76_tau_validation.py tests/test_theme_adapp_1230_1929_04_population_materialization_contract.py -q` | 0 | 132 passed |
| `PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_adapp_1230_0850_71_roll_step.py tests/test_theme_adapp_1230_1711_05_roll_mask_contract.py -q` | 0 | 47 passed |
| 五文件联合 pytest（完整命令见 `pytest.txt`） | 0 | 179 passed, 2 warnings |
| `site_gate.scan_strict` 逐文件扫描 | 0 | 全部 `[]` |

## 8. 去重说明

查阅 AD_APP 全部 CLAIMS、仓内近 30 条提交及相关文件历史；既有 population 合同只覆盖 shape/dtype，hard-mask layout 合同与 band_plan solid-weight layout 合同，均未覆盖 population 本体。GitHub open PR 查询返回 4 项（#4448、#4443、#4400、#4329），均与本单无关。本单增量是 population 的 layout/device 物化门与逐位回归证据。

## 9. 资源与未完成项

- 墙钟约 4 分 12 秒；工具调用约 69；远端作业 0，核数 0，waited_s=0，wall_s=0，rc=无。
- 未完成：MKLDNN 用例 `not_run`；完整测试套件未跑；SUBOFF C_T 物理算例未跑；独立复核待执行。
