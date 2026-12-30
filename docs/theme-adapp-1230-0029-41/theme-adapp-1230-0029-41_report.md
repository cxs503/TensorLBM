DONE — Boundary scalar gate rejects 16/16 alias and overflow cases; 180 tests pass

## 选定的具体任务（CLAIMS 登记行）
```json
{"task_key":"theme-adapp-1230-0029-41","theme":"AD_APP","topic":"T04-supplement (boundary scalar validation alias and overflow audit)","title":"加固可微边界标量合同：复现 .data/NumPy 未版本化别名绕过与巨整数 OverflowError，改为别名感知快照校验并保持合法梯度不变","accept":"预声明 >=12 类未版本化别名/溢出输入在修复前出现假接受或异常类型泄露，修复后 12/12 fail-closed 为 ValueError；>=8 组合法 float/0-dim tensor 前向逐位不变且 6/6 AD/FD 相对误差<=1e-6；新增 pytest>=24 通过；一键 --check 产出 JSON；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","mission":"m36403","ts":"2026-12-30T00:34:23.974252+00:00"}
```

## 1. 案例介绍
可微 D3Q19 LBM 的入口、出口与壁面规格接受 Python 实数或 0 维实张量。近期合同用 PyTorch `_version` 缓存构造期校验结果，但 `.data`、`.data =` 与 NumPy 共享视图可不递增原张量版本而改写标量；超大 Python 整数转 float 还会泄露 `OverflowError`。本单审计这条科研参数校验链，不改变任何物理算子。

## 2. 方法、流程与关键设置
- 预声明 16 个对抗输入：入口/出口/壁面/逐面覆盖的 `.data`、`.data =`、NumPy 别名，以及 3 个超大整数。
- 先在同一基线上运行审计并保存 `before.json`，再修改校验缓存，最后用同一脚本 `--check` 复跑。
- 修复：保留 `_version` 快速签名；为每个张量字段保存 detached 0 维快照；缓存命中时用 `torch.equal` 检查未版本化别名写入；值变化则完整重校验并刷新快照。
- 将 Python 实数转 float 的 `OverflowError` 归一化为 `ValueError`。
- 控制组：8 组 float/0-dim tensor 前向逐位对照；6 个边界参数方向的 AD 对中心差分（步长 1e-5，阈值 1e-6）。
- 被审阅提交：基线 `bf8054d25`；审计基线 `3527f3330`；修复 `e7e18f73a`。

## 3. 计算结果
| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 对抗输入总数 | 16 | 16 |
| 脆弱/未 fail-closed | 13 | 0 |
| 静默假接受 | 10 | 0 |
| 非 ValueError 异常 | 3 | 0 |
| 合法前向逐位相等 | 8/8 | 8/8 |
| AD/FD 通过 | 6/6 | 6/6 |
| 最大 AD/FD 相对误差 | 2.461e-10 | 2.461e-10 |

### 16 个对抗输入的原始结局
| case | 修复前 | 修复后 |
|---|---|---|
| `inlet.data.nan` | accepted | ValueError |
| `inlet.data.posinf` | accepted | ValueError |
| `inlet.data.zouhe_one` | accepted | ValueError |
| `inlet.numpy.nan` | accepted | ValueError |
| `inlet.numpy.posinf` | accepted | ValueError |
| `inlet.data_assign.nan` | accepted | ValueError |
| `outlet.data.one` | ValueError | ValueError |
| `outlet.data.nan` | ValueError | ValueError |
| `outlet.numpy.negative` | ValueError | ValueError |
| `wall_rho.data.zero` | accepted | ValueError |
| `wall_ux.data.nan` | accepted | ValueError |
| `wall_override.data.inf` | accepted | ValueError |
| `wall_override.numpy.negative_rho` | accepted | ValueError |
| `inlet.huge_int` | OverflowError | ValueError |
| `outlet.huge_negative_int` | OverflowError | ValueError |
| `wall.huge_int` | OverflowError | ValueError |

### 梯度明细（程序化注入）
| direction | AD | FD | relative error | pass |
|---|---:|---:|---:|---|
| `inlet.equilibrium.ux` | 3.309495432175e-01 | 3.309495432369e-01 | 5.847e-11 | True |
| `inlet.zouhe.ux` | -2.854998353688e+00 | -2.854998353641e+00 | 1.637e-11 | True |
| `inlet.equilibrium.rho0` | -1.381057195672e+00 | -1.381057195715e+00 | 3.157e-11 | True |
| `outlet.convective.u_conv` | 9.391180501294e+00 | 9.391180501339e+00 | 4.777e-12 | True |
| `wall.freestream.ux` | -6.528772581696e-01 | -6.528772582004e-01 | 4.723e-11 | True |
| `wall.override.ux` | -7.588352049927e-01 | -7.588352048060e-01 | 2.461e-10 | True |

## 4. 结果图
本单是后端数值合同审计，不求解物理场，因此没有场量云图或物理解曲线；上表与 `results.json` 即结果图替代。未生成与证据无关的装饰图。

## 5. 注意点、局限与适用范围
- **高严重度**：入口与壁面的未版本化别名可让 NaN/Inf/非物理密度静默进入边界算子；本单在构造期和使用期均 fail-closed。
- **中严重度**：超大整数统一为 `ValueError`，调用方不再需要额外捕获 `OverflowError`。
- **边界说明**：修复前 16 行中出口的 3 行已被 `_resolve_u_conv` 的二次检查拒绝，所以基线只计 13/16 脆弱；新增测试直接检查 `OutletSpec._validate()`，避免把二次兜底误当成缓存合同正确。
- **性能限制**：别名安全检查需要读取当前标量；在加速器上可能引入同步。本单未做加速器性能实验，不作性能无回归声明。
- **未运行**：完整 `tests/test_autograd_path.py` 两次触发 120 s 命令上限；只运行其边界相关子集 18/18。GPU、远端算力与全量回归未运行。
- **独立性限制**：修复与复核由同一执行者完成，尚无第二执行者复跑；不得把本报告视为独立批准。

## 6. 误差判定
- 合法前向：8/8 `torch.equal=True`，最大绝对差 0；满足逐位不变。
- 梯度：6/6 通过，最大相对误差 2.461e-10 < 3%，且远低于预声明 1e-6 阈值。
- 物理解误差：本单无实验/文献基准，不宣称物理误差 <3%；只宣称输入合同、前向等价与 AD/FD 一致性。

## 实际命令与退出码
```text
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1230-0029-41_boundary_alias_audit.py --expect-vulnerable --output docs/theme-adapp-1230-0029-41/theme-adapp-1230-0029-41_before.json
rc=0; adversarial_vulnerable=13/16, false_accepts=10, unexpected_exceptions=3

PYTHONPATH=$PWD/src python3 tools/theme-adapp-1230-0029-41_boundary_alias_audit.py --check --output docs/theme-adapp-1230-0029-41/theme-adapp-1230-0029-41_results.json
rc=0; adversarial_fixed=16/16, false_accepts=0, unexpected_exceptions=0

PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme-adapp-1230-0029-41_boundary_alias_contract.py tests/test_theme_adapp_1229_2353_28_boundary_numeric_contract.py tests/test_diff_common_boundary_step.py tests/test_gemm_step.py tests/test_differentiable_step_equivalence.py tests/test_mixed_ad.py
rc=0; 180 passed, 1 warning

PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_autograd_path.py -k "wall or outlet or boundaries or perface"
rc=0; 18 passed, 35 deselected, 1 warning
```

## 测试证据与去重
- 新增测试 45/45；合并边界与 AD 回归 180；边界子集 18。日志：`theme-adapp-1230-0029-41_pytest.txt`。
- 一键审计：`--check` rc=0；原始 JSON：`before.json`、`results.json`。
- 去重：已读 CLAIMS 最近 60 条、仓内最近 30 条提交、GitHub open PR（API 返回空列表）。最近边界工作 m36380 只覆盖普通 in-place 与构造期类型；本单增量是未版本化别名和巨整数溢出。
- 所有新增/修改文件 `site_gate=[]`，汇总见 `site_gate.json`。

## 资源消耗
- 墙钟：约 782 s（从 CLAIMS 登记到报告生成）。
- 工具调用：约 70 次（含并行调用）。
- 远端作业：0；GPU 作业：0；未使用节点机时。

## 完成度与处置
- 已实测：CPU 端 16/16 对抗输入、8/8 前向对照、6/6 AD/FD、45/45 新增测试。
- 部分实测：边界相关既有回归 180+18 通过；完整 `test_autograd_path.py` 未完成。
- 未做：加速器性能、完整全量回归、独立复跑。
- disposition：**escalate（待独立复核）**；执行者不自批。
