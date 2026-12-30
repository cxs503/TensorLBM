# Roll-stream 可微 GEMM 步合同一致性修复与证据

## 1. 案例介绍

SUBOFF 裸艇阻力 AD 优化链需要反复执行可微 LBM 步。`differentiable_step_gemm_roll` 是参考实现 `differentiable_step_gemm` 的 roll-stream 快速路径；两者对几何流体权重和 cumulant SGS 系数必须服从同一输入合同，否则非法权重或缺失系数会进入阻力梯度证据。

本单不求解新的物理工况，而是修复快速路径与参考路径的合同错位。场景为 `infra-for:suboff`，服务于 SUBOFF 主锚阻力误差证据中的 AD 优化链可信度指标。

## 2. 方法

1. 以参考实现为合同所有者，预注册 4 类非法流体权重：复数、布尔、整数、错形状。
2. 在修复前运行同一探针，记录 roll 路径的假接受与 SGS 入口缺失。
3. 最小修改 roll 路径：转发 `C_s/C_w/C_v` 给参考 SGS 系数校验器；在 dtype 转换前校验直接权重；在 soft geometry 返回后校验权重。
4. 对 2 种 dtype × 4 种合法权重范围比较前向、VJP、HVP；对 3 个 SGS 系数分别比较前向、VJP、HVP。
5. 对 16 类非法 SGS 输入比较异常类型与消息；运行 9 个聚焦 pytest 文件。

探针：`tools/theme_adapp_1230_2119_85_roll_step_parity.py`。代码提交：`e06711937aa8f4f12a3c5e0a4c05a8870155c9bf`。

## 3. 计算结果

### 3.1 非法流体权重

| 用例 | 修复前 roll | 修复后 roll | 修复后 reference/roll 合同 |
|---|---:|---:|---:|
| complex128 | 接受 | 拒绝 | 一致 |
| bool | 接受 | 拒绝 | 一致 |
| int64 | 接受 | 拒绝 | 一致 |
| wrong_shape | 接受 | 拒绝 | 一致 |

修复前 roll 假接受 **4/4**；修复后假接受 **0/4**。

### 3.2 合法权重与 SGS 的逐位一致性

| 检查 | 修复前 | 修复后 | 修复后最大绝对差 |
|---|---:|---:|---:|
| 合法权重前向/VJP/HVP | 8/8 | 8/8 | 0.0e+00 |
| cumulant SGS 前向/VJP/HVP | 0/3 | 3/3 | 0.0e+00 |
| 非法 SGS 合同一致 | 0/16 | 16/16 | — |

SGS 分项：

| 系数 | 修复前 | 修复后 | 最大绝对差 |
|---|---:|---:|---:|
| C_s | 通过 | 通过 | 0.0e+00 |
| C_w | 通过 | 通过 | 0.0e+00 |
| C_v | 通过 | 通过 | 0.0e+00 |

### 3.3 pytest

| 命令 | rc | passed | failed | skipped |
|---|---:|---:|---:|---:|
| `PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_2119_85_roll_step_parity.py` | 0 | 48 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_0850_71_roll_step.py` | 0 | 32 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_1711_05_roll_mask_contract.py` | 0 | 15 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_1729_18_mask_layout_contract.py` | 0 | 27 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_gemm_step.py` | 0 | 37 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_suboff_ad.py` | 0 | 8 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_2056_93_forced_step.py` | 0 | 54 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_ad_mrt_cumulant_gemm_m35967.py` | 0 | 4 | 0 | 0 |
| `PYTHONPATH=src pytest -q tests/test_theme-adapp-1230-1950-17_cumulant_sgs_gemm.py` | 0 | 34 | 0 | 0 |
| **合计** | — | **259** | **0** | **0** |

## 4. 结果图说明

本单是 AD 内核输入合同与梯度一致性修复，不产生新的物理场云图或实验对比曲线。按后端任务报告规范，以逐位字段哈希、最大绝对差和拒绝矩阵作为结果证据；未生成 PNG 图。

## 5. 注意点

- 快速路径复用了参考实现的私有 SGS 校验器，后续参考合同演进时仍需同步本包装层。
- HVP 只对 population `f` 方向求导；VJP 覆盖 `f`、`tau`、合法权重与 SGS 系数。
- 证据覆盖 FP32/FP64 微型算例；未声称 GPU、bf16、完整 SUBOFF 阻力精度或性能提升。
- 非法 soft geometry 测试使用故意不按请求 dtype 转换的夹具，以验证返回后的 fail-closed 校验。
- 工程可用性不由执行者自批，待独立复核。

## 6. 误差判定

- 合法权重与 SGS 的 67 个比较字段最大绝对差为 **0.0e+00**，即相对参考误差为 0；对“数值一致性是否 <3%”的回答为**是**。
- 非法权重修复后 reference/roll 均 **4/4** 受控拒绝；非法 SGS **16/16** 异常类型与消息一致。
- 本单没有实验阻力基准，因此不对 SUBOFF 物理阻力误差作 `<3%` 判断；这里证明的是 AD 快速路径合同一致性，而不是工程精度验收。

## 7. 复现

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_2119_85_roll_step_parity.py --output /tmp/roll_step_results.json
PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_2119_85_roll_step_parity.py
```

原始证据：`baseline.json`、`results.json`、`pytest_summary.json`、各 `pytest_*.txt` 与 `site_gate_final.json`。
