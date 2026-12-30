# DONE — SUBOFF AD rejects 50/50 invalid geometry multiplier cases; valid AD/FD error 1.34e-11

## 选定的具体任务（CLAIMS 登记行原文）

```json
{"task_key": "theme-adapp-1230-1750-32", "theme": "AD_APP", "topic": "T04/T09 residual validation", "title": "加固 SUBOFF AD 几何乘子合同：复现未知键、非正/非有限值与非法艇体布局被接受并污染权重/梯度，改为配置构造期与几何构造期 fail-closed", "accept": "预声明 ≥24 类非法 mults（未知键、bool/复/非标量、零/负/NaN/Inf、塌缩分段、舵离甲板）在 SuboffAdConfig 与 SuboffAdGeometry 均以 ValueError 拒绝；合法 FP64 微型前向逐位不变；合法张量 l_over_d_mult 全链 AD/FD 相对误差≤1e-6；pytest≥20 passed；0 远端作业；新增文件 site_gate=[]", "repo": "TensorLBM", "mission": "m36922", "ts": "2026-12-30T17:53:09.468024+00:00", "scenario": "suboff", "serves": "pending-card: SUBOFF 主锚 C_T 相对实验偏差——防止非法几何参数污染可微阻力与梯度"}
```

- 实现提交：`f34bd70d12c7301da59724b8c23bfdafd69a2cc7`
- 旧行为复现提交：`13787396ffd645cfd90d0fb932f4801c7a842750`（同时记录在 `theme-adapp-1230-1750-32_legacy_observations.json`）

## ① 案例介绍

本单针对 SUBOFF 裸艇体可微阻力链的几何乘子入口。物理链为：

`DiffParams(7 个零维张量) → 艇体 SDF → sigmoid(SDF/epsilon) → 可微 LBM rollout → 窗口力 → Cd`。

几何乘子包括 `r_over_l`、`sail_scale`、`fin_scale`、`l_over_d_mult`、`nose_len_mult`、`stern_len_mult`、`sail_x_mult`。旧实现只检查 `mults` 是否为 dict，未知键被静默忽略，非正/非有限值和 CAD 层已禁止的分段塌缩、舵离甲板组合可进入 AD 链。

微型验证算例参数（全部来自结果 JSON）：

| 参数 | 值 |
|---|---:|
| L | 4.0 |
| 网格 (nx, ny, nz) | (24, 8, 8) |
| 步数 | 2 |
| Re | 100 |
| u_in | 0.06 |
| rho0 | 1.0 |
| epsilon | 0.5 |
| dtype | float64 |
| 合法 mults | `{"l_over_d_mult": 1.05, "nose_len_mult": 1.1, "r_over_l": 0.06}` |

这是输入合同与梯度正确性微型算例，不是生产尺度 C_T 精度验证。

## ② 方法

1. 预声明 50 类非法 `mults`：7 个轴分别覆盖零、负、NaN、+Inf、-Inf、bool；另覆盖复数和字符串、None、向量/矩阵张量、未知键、分段塌缩、舵离甲板。
2. 分别从 `SuboffAdConfig` 与 `SuboffAdGeometry` 两个公共入口构造，要求均在分配网格/构建 SDF 前以 `ValueError` 拒绝。
3. 在 AD 入口复用 CAD 层 `SuboffConfig` 的物理域检查，并显式检查 `r_over_l` 正性；返回校验后的 dict 副本，避免调用方事后修改绕过校验，同时保留合法张量对象与 autograd 图。
4. 用修复前提交生成合法 FP64 微型算例的权重、状态、探针 SHA-256 与 Cd 基线；修复后要求逐值/逐位一致。
5. 对合法张量 `l_over_d_mult=1.05` 跑完整 2 步阻力链，AD 梯度对中心差分（h=1e-5），预声明相对误差 ≤1e-6。

## ③ 计算结果

### 非法输入合同

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 非法用例数 | 50 | 50 |
| Config 构造接受数 | 50 | 0 |
| Geometry 构造接受数 | 48 | 0 |
| Config `ValueError` 拒绝数 | 0 | 50 |
| Geometry `ValueError` 拒绝数 | 0 | 50 |

旧行为代表性原始记录（来自 legacy JSON）：

| 案例 | 旧构造器 | 旧权重/梯度观察 |
|---|---|---|
| `unknown_key` | Config/Geometry 均接受 | 请求 `l_over_d_mul=1.05`，实际 `l_over_d_mult=1.0`，键被静默忽略 |
| `l_over_d_mult=-1` | Config/Geometry 均接受 | 权重有限但 `min=0.982014`、`sum=1535.395034`，近乎全流体，物理域错误 |
| `r_over_l=NaN` | Config/Geometry 均接受 | 权重非有限；rollout 延迟报 `ValueError: fluid weight must contain only finite values` |
| `l_over_d_mult=0` | Config/Geometry 均接受 | 权重非有限；rollout 延迟报 `ValueError: fluid weight must contain only finite values` |
| 分段塌缩 / 舵离甲板 | Config/Geometry 均接受 | 已进入几何构造，未在入口拒绝 |

### 合法前向中立性

| 量 | 值 |
|---|---:|
| Cd | 97.243308007223277 |
| 权重+状态+探针 SHA-256 | `d04ed94840a669c33107e82e99d96f8078af6048bb14437c2bdc2b8408c671fa` |
| 全有限 | `True` |
| 与修复前基线逐值一致 | `True` |

### 合法张量全链 AD/FD

| 量 | 值 |
|---|---:|
| 参数 | `l_over_d_mult=1.05` |
| AD 梯度 | -50.69320031200126 |
| 中心 FD 梯度 | -50.693200312679203 |
| FD 步长 | 1.0e-05 |
| 相对误差 | 1.337345e-11 |
| 预声明门 | 1.0e-06 |
| 通过 | `True` |

## ④ 结果图

本单是后端输入合同与可微梯度正确性任务，非法输入没有有意义的物理场云图；合法算例仅用于证明前向中立性与 AD/FD 一致性。因此不生成场量云图或 C_T 曲线，改用原始 JSON、SHA-256 绑定、梯度数值表与可复跑探针作为证据。生产尺度 C_T 云图/曲线不属于本单验收范围。

## ⑤ 注意点与局限

- 修复只前移到 SUBOFF AD 的 `SuboffAdConfig` / `SuboffAdGeometry` 入口；低层 `DiffParams.from_values` 和快速路径 `fluid_weight_slab` 的独立合同不在本单范围内。
- 为与 CAD 物理域一致，裸艇体路径现在也会拒绝 `sail_x_mult` 离甲板组合；该轴虽不影响裸艇体 SDF，但属于七轴公共几何合同。
- 未跑全量测试、GPU、远端超算、生产 L=60 长 rollout 或独立异模型复核。
- 执行者同时编写了实现与测试，存在独立性限制；本报告不构成工程验收或自我批准。

## ⑥ 误差判定

| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---:|---|
| 合法 FP64 前向（Cd + 权重/状态/探针哈希） | 修复前同算例 | 0（逐值一致） | 是 |
| `l_over_d_mult` 全链 AD 梯度 | 中心 FD | 1.337345e-11 | 是 |
| 非法输入拒绝率 | 预声明 50/50 | 0 漏拒 | 是（合同指标） |
| SUBOFF C_T 相对实验偏差 | 无本单实验基准 | 未评估 | 不适用 |

明确结论：本单证明的是输入合同与微型 AD/FD 正确性，不证明生产尺度 C_T 精度或工程可用性。

## 实际命令与退出码

```text
PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1230_1750_32_geometry_multiplier_contract.py
# exit 0: 108 passed, 1 warning

PYTHONPATH=src:. pytest -q tests/test_suboff_ad.py tests/test_theme_adapp_1229_2051_88_suboff_ad_config_contract.py tests/test_theme_adapp_1230_1002_82_full_geometry_ad.py tests/test_suboff_ad_fp32_gradient.py
# exit 0: 120 passed, 1 warning

PYTHONPATH=src:. pytest -q tests/test_diff_voxelize.py tests/test_suboff_shape_opt.py
# exit 0: 29 passed, 3 skipped, 1 warning

PYTHONPATH=src:. python3 tools/theme_adapp_1230_1750_32_geometry_multiplier_probe.py --check --baseline docs/theme-adapp-1230-1750-32/theme-adapp-1230-1750-32_baseline.json --output docs/theme-adapp-1230-1750-32/theme-adapp-1230-1750-32_results.json
# exit 0: passed=true, baseline_match=True
```

修复前反证：同一新测试在旧实现上 `--maxfail=3` 得到 `3 failed`，首批失败均为 `r_over_l` 零/负/NaN 未被拒绝。

## 去重说明

- 检查 `CLAIMS.jsonl`：既有 `theme-adapp-1229-2051-88` 已覆盖 `SuboffAdConfig` 的 L/Re/u_in/rho0/epsilon/步数/dtype/壁面等 50 个非法用例，但只覆盖 `mults_non_mapping`，未覆盖乘子键、值、组合布局和舵位置。
- 检查仓内提交与 open PR：未见 AD 几何乘子合同修复；本单增量是复用 CAD 物理域、拒绝未知键、保留张量梯度并证明合法前向逐位不变。
- 相关既有 CAD 测试 `tests/test_suboff_cad_hullform.py` 已覆盖非正乘子、塌缩分段和舵离甲板；本单把同一合同前移到 AD 入口。

## 资源消耗

- 实测 pytest 墙钟：5.41 s + 80.33 s + 58.43 s = 144.17 s；编辑与探针时间未单独计量。
- 工具调用：约 40 次（人工计数）。
- 远端作业：0；核数/waited_s/wall_s/rc 均不适用；0 节点·小时。
- GPU：0 作业。

## 未完成项与独立性

- 未跑全量仓库测试、GPU、远端超算和生产尺度 C_T 验证。
- 未做异模型独立复核；执行者不得自批。
- 严重度排序：修复前高严重度为负乘子产生有限但非物理权重、未知键静默忽略；中严重度为非法布局/舵位置进入构造器、NaN/零值延迟失败。修复后 50/50 均在入口拒绝。
- 处置：提交独立复核；技术实现无已知阻塞项，但不宣布工程验收通过。
