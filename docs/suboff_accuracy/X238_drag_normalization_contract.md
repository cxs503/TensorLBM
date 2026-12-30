# X238 — SUBOFF 快速路径阻力系数归一化合同（fail-closed）

车道：X238（Q6 缺陷修复类，scenario=suboff）。
对象：`src/tensorlbm/suboff_fast_cpu.py` 的 `drag_coefficient()` 与 `run_suboff_fast()` 的权重
sidecar `r_over_l` 解析（被单节点 `suboff_fast_cpu` 与分布式 `suboff_fast_dist` 共用；
`suboff_fast_dist` 直接 import 该系数函数，并经由 `_validate_fast_config` 继承同一配置合同）。

## 1. 发现的缺陷（修复前）

`drag_coefficient(fx, r_over_l, L, u_in, rho0)` 是生产快速路径把探针力 `fx` 换算为
`Cd/C_T` 的唯一入口（`S_wetted = pi * 2 r_over_l L * L`）。修复前对全部参数零校验，16 类预声明
非法输入的结果：

| 类别 | 例子 | 修复前行为 |
|---|---|---|
| 非有限力 | `fx = nan / +inf / -inf` | 静默返回 `nan` / `±inf` |
| 非数值对象 | `fx = "1.0"`、`fx = True` | `True` 静默返回有限值 `79.93`（按 1.0 算）；字符串抛 `TypeError` |
| 比率缺失/非有限 | `r_over_l = nan` / `inf` | 返回 `nan` / **有限 `0.0`**（inf 被静默吞成 0） |
| 比率零/负 | `r_over_l = 0.0` / `-0.0583` | `ZeroDivisionError` / 有限反号值 `-79.9288` |
| 比率类型错误 | `r_over_l = True` / `"0.0583"` | 有限值 `4.66` / `TypeError` |
| 长度/速度退化 | `L = 0 / -4.356 / nan`、`u_in = 0 / -0.06` | `L=0`/`u_in=0` → `ZeroDivisionError`；`L=-4.356`、`u_in=-0.06` 都给出**有限 `+79.93`**（量级正常、符号相反/反转） |

权重 sidecar 解析（修复前为 `float(json.load(open(meta)).get("r_over_l", "nan"))`）对 10 类
畸形文档中 5 类静默接受（缺键 → `nan`、`"nan"` 字符串 → `nan`、`true` → `1.0`、`0` → `0.0`、
`-0.0583` → `-0.0583`），另 5 类非契约崩溃（`null` → `TypeError`、列表/字符串根 →
`AttributeError`、坏 JSON → `JSONDecodeError`、不存在文件 → `FileNotFoundError`），且 SRES 记录只写
`r_over_l`，下游无法判断该归一化参数的来源；`--wfile` 无 sidecar 的受支持路径会静默给出
`r_over_l = nan`，随后 `drag_coefficient` 静默返回 `nan` 的 Cd。

## 2. 修复（最小、局部）

* 新增 `_require_finite_real`、`_require_optional_positive_real`；`drag_coefficient` 改为
  fail-closed：`fx` 必须有限实数（允许负号），`r_over_l`、`L`、`u_in`、`rho0` 必须有限正实数，
  布尔/字符串/张量/复数一律 `ValueError`；合法路径的浮点运算次序与修复前逐字相同。
* `_validate_fast_config` 增加 `r_over_l` 检查：`nan` 保留为「未提供」哨兵（兼容 X51 的
  无 sidecar 空算例），其余值必须有限正实数（`suboff_fast_dist` 经此同样受约束）。
* 新增 `_load_weight_sidecar()`：sidecar 必须是 JSON 对象且携带有限正实数 `r_over_l`
  （`"nan"`/`null`/`true`/零/负/列表根/坏 JSON/不存在文件全部 `ValueError`）。
* SRES 记录新增 `r_over_l_source`（`sidecar` / `cfg` / `none`）与 `drag_normalization_ready`
  布尔；`r_over_l` 字段本身不变。

## 3. 证据（零手抄，源 `docs/suboff_accuracy/X238_drag_normalization_contract.json`）

```
python3 tools/suboff_accuracy/x238_drag_normalization_contract.py --check --cli-smoke \
    --out docs/suboff_accuracy/X238_drag_normalization_contract.json
```

* 非法拖动归一化输入：16 类，修复前 11 类静默返回（有限或非有限）+ 5 类非契约崩溃，
  修复后 16/16 `ValueError`。
* 合法控件：12/12 修复前后逐位相等，且 12/12 逐位等于公式。
* 畸形 sidecar：10 类，修复前 5 类静默接受 + 5 类非契约崩溃，修复后 10/10 `ValueError`。
* 合法 sidecar：2/2 解析结果与修复前相等（`0.0583`）。
* 端到端 CLI 冒烟（体素全流体 `w = 1`、`L = 12`、1 步）：
  - 有合法 sidecar：`rc=0`，`r_over_l=0.0583`，`r_over_l_source=sidecar`，
    `drag_normalization_ready=true`，`finite=true`；
  - 无 sidecar：`rc=0`，`r_over_l=nan`，`r_over_l_source=none`，
    `drag_normalization_ready=false`；
  - 坏 sidecar（`{"r_over_l": "nan"}`）：`rc=1`，未产出 SRES，错误指向 sidecar。

## 4. 验证命令与结果

| 命令 | 结果 |
|---|---|
| `PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x238_test_drag_normalization_contract.py` | 86 passed（7.95 s） |
| `... -m pytest -q tests/test_suboff_fast_cpu.py tests/test_suboff_fast_cpu_node_smoke.py` | 11 passed（54.8 s） |
| `... -m pytest -q tests/test_suboff_fast_dist.py` | 6 passed（91.8 s） |
| `... -m pytest -q tests/test_theme_suboff_1229_1641_98_x51_fast_path_reference.py` | 8 passed（21.4 s） |
| `... -m pytest -q tests/test_theme-siteadapt-1229-1609-71-soft-hard.py` | 6 passed（22.1 s） |
| `... -m pytest -q tests/test_theme-siteadapt-1229-1754-52-soft-hard-audit.py tests/test_theme-siteadapt-1230-0727-15_suboff_thread_budget.py` | 46 passed（25.4 s） |
| 一键 `x238_drag_normalization_contract.py --check --cli-smoke` | rc=0，`contract_ok=true`、`cli_ok=true` |

远端作业 0，GPU 作业 0；全部为容器内微型冒烟（`L ≤ 12`、1 步）。

## 5. 注意点与局限

* `nan` 作为「未提供」哨兵被保留，是因为既有 X51 无 sidecar 空算例（体素 `w = 1`）依赖它；
  该路径不再静默：SRES 显式标注 `r_over_l_source=none`、`drag_normalization_ready=false`，
  下游门可据此拒却。若要让「缺少 sidecar」本身硬失败，需要同时修改既有 X51 对照，另立单。
* 本单只改快速路径的系数换算与 sidecar 解析；`suboff_ad.SuboffAdConfig.drag_coefficient`
  （张量路径）仍为零校验，未在本单范围。
* 归一化口径仍是 `S = pi D L`（`drag_coefficient` 既有的 `πDL` 口径），本单不改变任何口径选择。
* 结论只报偏差与合同行为，不声称工程达标；待独立复核。
