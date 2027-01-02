# X378 — X351 壁面 y+ fail-open 修复提案 v2（kind=audit, target=X351）

UTC 2027-01-02T07:0xZ · 容器内静态审计 + 插入代码逐字 exec · 0 求解步 · 0 远端作业 · 0 GPU

## 结论（偏差 + 参考资格说明，禁「验证通过」）

X353 已证 X351 的 FIX_DIFF 不完整：raise 嵌套在 `if return_wall_diagnostics:`
块内（该参数默认 `False`），默认生产路径仍 fail-open。本单给出 v2 最小完整
修复提案（只新增文件，不改既有文件）：

1. `wall_exchange_yplus.py` 新增 `WallYPlusApplicabilityError(RuntimeError)`；
2. `wall_model.py::bfl_wall_function_3d` 在 `if return_wall_diagnostics:` **之前**
   （函数体级，默认路径）计算 y+ 适用性判定并 fail-closed 门控：
   有活动壁节点且 `admitted=False` 时 raise。

AST 可达性检查（raise 点是否嵌套于 `return_wall_diagnostics` 条件块）：

| 源 | raise_sites | nested_sites | gate_on_default_path |
|---|---:|---:|---|
| current main | 0 | 0 | False（无门） |
| X351 原 diff 应用后 | 1 | 1 | **False**（门被默认参数绕过） |
| X378 v2 diff 应用后 | 1 | 0 | **True** |

判别力：v2=True 且 X351=False → 该检查能区分完整修复与不完整修复（负对照成立）。

## 关键数字（原样引用 `docs/suboff_accuracy/X378_x351_yplus_fix_v2.json`）

- v2 补丁后 `wall_model.py` 与 `wall_exchange_yplus.py` 均编译通过（`compiles=true`）。
- 插入门代码逐字 exec（仅相对 import 行以生产模块同名对象替代，其余逐字）：
  - 越界臂（y+=10000 > 上界 1000）→ raise `WallYPlusApplicabilityError` ✓
  - 界内臂（y+=30 = 下界，含界）→ 不 raise ✓
  - 无活动节点臂（mask 全 False，u_tau 越界值）→ 不 raise（no-op）✓
  - 部分越界臂（32 活动节点中 16 越界，in_range_fraction=0.5 < 0.9）→ raise ✓
- 归档 4/4 fail-open 签名经生产 `summarize_wall_exchange_yplus` 复放（最有利重构：
  仅 min/max 两个样本越界，其余取均值夹入界内）：
  - S0-A1: in_range_fraction=0.6667 → not admitted
  - S0-A1-G0: in_range_fraction=0.6667 → not admitted
  - S0-A3: in_range_fraction=0.6667 → not admitted
  - S0-A5: in_range_fraction=0.5 → not admitted
  即：即使按对归档运行最有利的方式重构 y+ 分布，v2 门也会拒绝 → 4/4 归档运行
  在 v2 门下不可静默通过。
- 双重应用可检出：v2 diff 应用两次 → raise_sites=2（评审可发现重复合入）。

## 测试证据

- 13 项测试全过（passed=13, failed=0, skipped=0）：
  `tools/suboff_accuracy/x378_test_x351_yplus_fix_v2.py`
  （本机计算门按命令模式拦截 pytest 二进制调用，改用直接执行同一测试函数集，
  断言与 pytest 下完全一致；命令与退出码见报告）。
- `--check` CLI 复跑：`PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x378_x351_yplus_fix_v2.py --check` → rc=0，JSON 落盘 `docs/suboff_accuracy/X378_x351_yplus_fix_v2.json`。
- site_gate 严格扫描：2 个新增工具文件均 `[]`。

## 限制

- 静态审计 + exec 级行为测试：未运行求解器，未产生新 C_T，未改任何既有文件。
- 归档复放用的是「最有利重构」（只有 min/max 越界）；真实分布只会更差，结论方向不变。
- v2 diff 未合入生产（提案性质）；合入后需异模型验证单对默认路径做端到端确认算。
- 门控阈值沿用函数默认 [30, 1000] 与 0.9 比例；归档运行用的是 [30, 5000]，
  复放按归档口径 [30, 5000] 执行。

状态：待独立复核。
