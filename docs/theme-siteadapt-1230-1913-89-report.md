# DONE — implementation complete, pending independent verification — T11 gate rejects 16/16 identity mutations

## 1. 案例介绍

T11 比较同一 SUBOFF 母体 SDF 构造的软几何臂与硬无滑移臂：软臂使用生产映射 `w=sigmoid(phi/epsilon)`，硬臂使用 `w=1(phi>0)`；两臂进入同一 D3Q19 生产快速路径，以尾窗力计算 `C_D`，再比较 `C_D_soft/C_D_hard`。本单不重复 L=60 物理测量，而是审计既有 T11 严格门的证据合同：结果对象内的阈值和大部分运行身份字段是否可被篡改而仍获 PASS。

真实微型对照参数：L=20、Re=1000、u_in=0.06、epsilon=0.5、steps=5、warm=2、log_every=1、P=1、threads=1、pin=none。网格为 [42, 42, 120]，voxel Cb=0.438596491228。该微型算例只用于验证证据链与诚实失败判定，不用于物理精度验收。

## 2. 方法

### 2.1 预注册实验设计

- 决策：既有 T11 结果门是否足以拒绝“放宽验收阈值”和“伪造/缩短运行身份”两类高影响篡改。
- 基线/对照：以 8000 步、log_every=100 的合同一致合成控件为基线；真实 L=20 双臂微型算例作为运行身份对照。
- 预声明阈值：ratio∈[1.80,2.08]、tail CV<0.05、repeat ratio spread≤0.10、L/B∈[8.3,8.9]、voxel Cb∈[0.55,0.68]；这些值由新门冻结，不再信任结果对象自报值。
- 变量与混淆：16 个单点变异分别覆盖 8 个验收阈值、log_every 和 7 个 SRES 身份字段；每个变异只改一处，其余保持基线不变。
- 判据：旧门假接受数=16 且新门拒绝数=16；合法控件两门均 PASS；真实微型算例身份门 PASS、累积物理门保持 FAIL。
- 停止规则：不调宽阈值；任何漏拒即实现失败并保留反例。

### 2.2 实现

新增累积严格门，执行顺序为：

1. 调用既有 T11 数值审计器；
2. 逐项冻结预注册阈值；
3. 由 L 重建网格，核对 n_cells、r_over_l→L/B、solid/bbox→Cb；
4. 将 SRES 的 P/warm/steps/L/u_in/re/eps/r_over_l/grid/n_cells/pin/init/stream/tag/tau 绑定到配置与几何；
5. 由 steps/log_every 精确重建力史步号序列，核对行数、尾窗起止步；
6. raw 模式下要求 canonical 文件名、常规文件（拒符号链接），并逐行比对原始 fx 步号；
7. 合并两门结论，任一门 FAIL 即累积 FAIL。

证据身份：累积门脚本 SHA-256 `308fb3016b95a9a9b945ad28b7b4e1652522bfd16e690263a5fc24daec11a640`；上游审计器 SHA-256 `7888fda025afede4fca568e0572cb867a256afa5d0bbd6f5fbb67931302931dd`；真实微型结果 SHA-256 `2c4a106dd6fe7b3665e8851bc987980f2daca69e144dd85eb80a57686f3ab319`。

## 3. 计算结果

| 检查 | 结果 | 证据 |
|---|---:|---|
| 旧门假接受 | 16/16 | `mutations.json` |
| 新门拒绝 | 16/16 | `mutations.json` |
| 漏拒 | 0 | `mutations.json` |
| 新测试 | 45 passed / 0 failed / 0 skipped | `pytest-new.json` |
| 既有 T11 回归 | 28 passed / 0 failed / 0 skipped | `pytest-upstream.json` |
| 真实微型身份门 | 2/2 arms PASS | `micro-identity.json` |
| 真实微型累积门 | FAIL（identity=PASS） | `micro-cumulative.json` |

真实微型双臂原始数值：

| arm | rows | tail steps | C_D | tail CV | external wall_s |
|---|---:|---:|---:|---:|---:|
| soft | 5 | 5–5 | 7.38250384141 | 0 | 4.172628 |
| hard | 5 | 5–5 | -2.57482678709 | 0 | 4.172905 |

累积门保留的物理失败理由：upstream: voxel block coefficient outside the preregistered range; upstream: repeat 1 hard C_D is not finite and positive; upstream: no valid soft/hard C_D ratio。

## 4. 结果图

本单是结果合同/证据链审计，没有 dump 速度、压力或涡量场，因此场量云图不适用；也没有新的实验或文献物理参考曲线。结果采用原始力史、JSON 数值表和 16 类变异记录呈现，未用示意图替代物理证据。

## 5. 注意点

- 旧门从结果对象读取阈值，放宽 ratio/CV/几何边界后仍可 PASS；新门将 T11 预注册阈值冻结。
- 旧门只核对 SRES 的 L/u_in/r_over_l；steps/warm/re/grid/P/eps/tag 被改写时仍可 PASS。
- 旧门只检查 10% 尾窗内部一致性，不检查力史行数是否对应 steps/log_every；缩短力史并同步改写摘要与哈希仍可绕过旧门。
- 新门在 raw 模式下拒绝符号链接和跨臂文件名，防止证据目录边界与臂身份混淆。
- 真实 L=20 微型硬臂 C_D 为负、voxel Cb 不在 L=60 预注册区间，因此累积 verdict 必须保持 FAIL；身份门 PASS 不代表物理精度通过。
- 本单由同一模型执行，且与既有 T11 实现共享仓库上下文，不构成异模型独立复核。

## 6. 误差判定与结论

- 审计检出率：旧门假接受 16/16，新门拒绝 16/16，漏拒 0。
- 物理参考资格：本单没有实验/文献 C_D 参考；硬无滑移臂仅是数值基线，不能用于宣称绝对阻力精度。
- 是否 <3%：**不适用**。本单衡量的是证据合同缺陷检出，不是物理误差；不得把 100% 变异检出率误写成 C_D 误差 <3%。
- 未运行：L=60、8000 步软/硬物理比值；远端节点性能测量；异模型独立验收。
- 处置：实现完成，待独立复核；不自行宣布工程可用。

## 复跑

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1913-89-soft-hard-contract.py mutations --output docs/theme-siteadapt-1230-1913-89-evidence/mutations.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1913-89-soft-hard-contract.py identity --result docs/theme-siteadapt-1230-1913-89-evidence/micro/theme-siteadapt-1229-1754-52-result.json --evidence-dir docs/theme-siteadapt-1230-1913-89-evidence/micro --output docs/theme-siteadapt-1230-1913-89-evidence/micro-identity.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1913-89-soft-hard-contract.py audit --result docs/theme-siteadapt-1230-1913-89-evidence/micro/theme-siteadapt-1229-1754-52-result.json --evidence-dir docs/theme-siteadapt-1230-1913-89-evidence/micro --output docs/theme-siteadapt-1230-1913-89-evidence/micro-cumulative.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme-siteadapt-1230-1913-89-soft-hard-contract.py
```

## 资源与未完成项

- 容器测试墙钟：新测试 0.68 s；既有 T11 回归 40.54 s。
- 真实微型双臂 external wall 合计 8.345532 s。
- 远端作业：0；未申请节点机时。
- 未完成：L=60 物理对照、独立复核、工程验收卡落地后的目标 id 回填。
