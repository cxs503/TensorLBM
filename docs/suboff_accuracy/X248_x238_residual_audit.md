# X248 — X238 阻力归一化合同的有限浮点与严格 JSON 残余审计

## 1. 案例与合同

审查对象：X238 / `drag_coefficient` 与 `_load_weight_sidecar`，目标提交 `b882168521306ee1f43cb5d4ad58c2ada277c220`。
X238 声称对非有限、零、负、布尔与非数值输入 fail-closed；本单检查有限正实数在浮点运算中的溢出/下溢，以及默认 JSON 解析对重复键和非标准常量的处理。

## 2. 方法

- 数值参考：120 位十进制计算，输入先按生产 API 转为有限 binary64，再以 `Decimal.from_float` 精确表示；π 使用生产 `math.pi` 的精确十进制转换。
- 严格 sidecar：`object_pairs_hook` 拒绝任意层级重复键，`parse_constant` 拒绝 `NaN`/`Infinity`。
- 对照：同一输入分别调用生产 X238 函数与 X248 严格参考；记录精确返回类型、有限性与相对误差。
- 预注册阈值：普通合法控件相对误差 ≤2e-15；未在观察结果后调整。

## 3. 结果

- 数值边界：X238 缺陷 **5/5**；严格参考正确处理 **5/5**。
- sidecar 变异：X238 假接受 **4/4**；严格门拒绝 **4/4**。
- 普通合法控件：**12/12** 在阈值内；最大相对误差 **2.023e-16**。
- 合法 sidecar 控件：**2/2** 与生产解析一致。

| 数值边界 | X238 行为 | X248 参考 | 缺陷复现 |
|---|---|---|---:|
| denominator_overflow_returns_zero | accepted 0.0 | 2.727915724595e-200 | True |
| denominator_underflow_untyped | ZeroDivisionError | 2.727915724595e+200 | True |
| huge_integer_untyped_overflow | OverflowError | ValueError | True |
| dynamic_pressure_intermediate_underflow | ZeroDivisionError | 6.901703618631e-04 | True |
| coefficient_overflow_returns_inf | accepted inf | ValueError | True |

| sidecar 变异 | X238 行为 | 严格门 | 假接受 |
|---|---|---|---:|
| duplicate_invalid_then_valid | accepted 0.0583 | rejected | True |
| duplicate_valid_different | accepted 0.1166 | rejected | True |
| unused_nan_constant | accepted 0.0583 | rejected | True |
| unused_infinity_constant | accepted 0.0583 | rejected | True |

## 4. 严重度排序的发现

1. **HIGH / blocking — 有限正输入仍可静默产生错误 C_T。** 分母溢出返回 `0.0`，系数溢出返回 `inf`；二者都不是可用的有限阻力系数。
2. **MEDIUM — 可表示结果被非契约异常阻断。** 分母下溢与动态压力中间下溢抛 `ZeroDivisionError`；巨大整数抛 `OverflowError`，违反类型化拒绝合同。
3. **MEDIUM — sidecar 仍接受歧义 JSON。** 重复 `r_over_l` 键可把无效值或不同合法值静默覆盖；未用字段中的 `NaN`/`Infinity` 不参与语义却被接受。

## 5. 误差判定、局限与未运行项

普通公式最大相对误差为 **2.023e-16**，只说明数值实现一致性。物理 `C_T` 对实验锚点 `0.003142` 的偏差**未评估**，因为没有求解器运行；因此「是否 <3%」的答案是**未评估**，不是通过。

未运行：流求解器、远端/加速计算、物理实验对标、异模型独立复核、工程验收。审计由单一执行者完成；源文件哈希绑定审查字节，但不能替代独立复核。

## 6. 处置与复现

**请求在 X238 作为 SP1 归一化证据入口前修改**：采用溢出/下溢安全算术并把不可表示结果类型化为 `ValueError`；sidecar 使用严格 JSON 解析。

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x248_x238_residual_audit.py --run
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x248_x238_residual_audit.py --check
PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x248_test_x238_residual_audit.py
```

状态：**待独立复核**。
