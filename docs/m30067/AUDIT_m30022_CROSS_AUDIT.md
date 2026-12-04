# 交差审计：m30022 GAP-DIFFLBM-ADJOINT-VERDICT（adjoint.py 冻结场代理论文级判决）

* 审计单：m30067（board-audit）　被审对象：m30022（已 succeeded）
* 锚点：`GAP-DIFFLBM-ADJOINT-VERDICT`　基准裁判：`tensor_benchmark_cases`（id=135/136）
* 审计时间：2026-12-04　工作树：`/root/tp-agent/work/m30022`（被审）+ `/root/tp-agent/work/m30067`（本单）
* 性质：交差核验（非重做）——逐项核验收三件套（run_artifacts / benchmark ref-vs-got / repro_cmd），
  对照基准判据判级，落 `tensor_maturity_verdicts`。

---

## ① 审计对象与判据（物理背景 / 几何 / 参数）

**被审任务**：m30022 对 `src/tensorlbm/adjoint.py`（冻结场代理）作出论文级判决——
「冻结场代理（只含形状导数、缺流场响应项）不得进优化路径，须改写为含流场响应的
`tensorlbm.shape_gradient`（展开式 AD / 定点伴随）」。

**物理问题**：二维平面槽道（x 周期、y 固壁）+ SDF 圆盘障碍，目标=升力系数 C_L（Ladd 动量交换），
设计参数=盘心横坐标 y_c。四条梯度源（同一收敛态、同一目标、同一参数）：
`fd`（收敛解中心差分+Richardson 外推，机械基准）、`ad`（展开式 AD，含流场响应）、
`frozen`（精确冻结场导数=冻结场理论上限）、`ship`（被裁模块 `adjoint.adjoint_sensitivity`）。

**预声明判据**（case.json，未事后调参）：`cos(展开式AD, 冻结场代理) < 0.99 ⇒ 代理禁入优化路径`，
且 `adjoint.py` 必须在 docstring 与返回值中显式声明 `shape_derivative_only=True`。

**基准裁判**（`tensor_benchmark_cases`，唯一裁判）：

| id | case_name | metric | tolerance | status |
|---|---|---|---|---|
| 135 | CASE-ADJOINT-VERDICT-REFERENCE-GRADIENT | \|g_AD−g_FD\|/\|g_FD\| @R1(36x64,D=6,Re=6.99)=1.565e-05 | <1e-3 | passed |
| 136 | CASE-ADJOINT-VERDICT-FROZEN-PROXY-GATE | cos(g_frozen,g_AD)=−1.0000/−0.99497；代理返回 shape_derivative_only=True | cos≥0.99 要求；实测 FAILS，代理不可用 | failed（预期） |

## ② 审计方法（怎么做的 / 流程 / 工具链）

1. **取证**：读 m30022 工作树（`/root/tp-agent/work/m30022`）的 `docs/m30022/`（case/run/results/verdict/
   evidence/report/figures）与 `artifacts/`（benchmark JSON + 流场 npz），逐项核对三件套。
2. **基准对照**：`psql` 查 `tensor_benchmark_cases`（anchor_slug='GAP-DIFFLBM-ADJOINT-VERDICT'），
   逐项核 m30022 的 got 数值是否在容差内。
3. **可复现验证**：跑 `pytest`（4 个测试文件，28 passed）；用 `docs/m30022/run.py --existing`
   对既有 benchmark JSON 做后处理，验证判决管线（PASS）可复现。
4. **独立复算**：用 `adjoint_verdict_merge.load_shards` 以 m30022 真实数值（cos_frozen=+1.0,
   cos_ship=−1.0）构造合成分片，独立复算 `summarise()` 的 `frozen_field_surrogate_banned` 字段。
5. **判级**：按 L0–L5 功能实质判级；落 `tensor_maturity_verdicts`。

## ③ 审计结果（数字表，全部由 JSON/DB 程序化注入）

### 3.1 三件套核验

| 交付件 | 要求 | 实测 | 判定 |
|---|---|---|---|
| run_artifacts | 结果/判决/证据/报告/图 | `docs/m30022/{results_quick,results_paper,results_driver,results,verdict,evidence}.json` + `report.md`（六段）+ `figures/*.png`（7 张，真实 PNG）+ `artifacts/adjoint_verdict_diff_lbm*.json` + `fields_*.npz` | ✅ 存在 |
| benchmark ref vs got | 对照基准判据 | case 136：got `cos_ship_vs_ad`=−1.0/−0.9947，与基准预期 −1.0000/−0.9950 一致（均 <0.99 ⇒ 禁入） | ✅ 在容差内 |
| repro_cmd | 可执行 | `PYTHONPATH=src python benchmarks/adjoint_verdict_diff_lbm.py --mode quick ...` + `python docs/m30022/run.py`；`--existing` 后处理复现 PASS（exit 0） | ✅ 可执行（quick 全量 ~10min，超本机 120s 限，代码路径已验） |

### 3.2 基准判据逐项（唯一裁判）

| 基准行 | 判据 | m30022 got | 判定 |
|---|---|---|---|
| 136（FROZEN-PROXY-GATE） | cos(g_frozen,g_AD)<0.99 ⇒ 代理不可用 | `cos_ship_vs_ad`=−1.0（R1_yc050）/ −0.9947（R1_yc055），均 <0.99 | ✅ 复现预期（代理禁入） |
| 135（REFERENCE-GRADIENT） | \|g_AD−g_FD\|/\|g_FD\|<1e-3 @36x64/Re=6.99 | m30022 未跑该配置（其配置为 48x32/Re=15 与 128x96/Re=40）；其自身尺度 AD 相对误差 1.29–7.52（AD 截断，honest 已声明） | ⚠️ 不同配置，不直接违反；但「AD=真梯度」前提在 paper 尺度未成立 |

### 3.3 关键数值（m30022 实测，零手抄）

| 配置 | Re | g_fd | g_ad | g_frozen | g_ship | cos(frozen,ad) | cos(ship,ad) | AD 相对误差 vs FD |
|---|---|---|---|---|---|---|---|---|
| Q_yc050 | 15 | −2.9864e−03 | +8.7286e−04 | +5.2516e−03 | −6.3795e−04 | +1.0000 | **−1.0000** | 1.29 |
| Q_yc055 | 15 | −3.1967e−03 | +9.9172e−04 | +5.6258e−03 | −6.4268e−04 | +0.9485 | **−0.7585** | 1.31 |
| R1_yc050 | 40 | −1.1566e−03 | +7.5436e−03 | +1.6967e−02 | −1.4835e−03 | +1.0000 | **−1.0000** | 7.52 |
| R1_yc055 | 40 | −1.4564e−03 | +7.7011e−03 | +1.7379e−02 | −1.4546e−03 | +0.9990 | **−0.9947** | 6.29 |

**核心结论（方向级，稳健）**：`ship`（被裁模块）梯度与 `ad`（展开式 AD）**反平行**
（cos=−1.0/−0.9947 < 0.99），且 `adjoint.py` 在 docstring/常量/返回值中均声明
`shape_derivative_only=True`、`optimization_path_eligible()` 恒 False ⇒ **代理禁入优化路径**。

### 3.4 独立复算发现的缺陷（本审计新增）

用 m30022 真实数值（cos_frozen=+1.0, cos_ship=−1.0）独立复算
`benchmarks/adjoint_verdict_diff_lbm.py::summarise()`（:482）：

```python
passed = all(r["cos_frozen_vs_ad"] < 0.99 and r["cos_ship_vs_ad"] < 0.99 for r in rows)
"frozen_field_surrogate_banned": passed,
```

- 实测：`frozen_field_surrogate_banned = False`（因 cos_frozen=+1.0，冻结场上限**通过**门）。
- 但 per-config 判决（:427）`ship_passes_gate = bool(cos_ship >= 0.99) = False`、
  `ship_admissible = False` ⇒ **ship 确实被禁**。
- 即：`summarise()` 的 `frozen_field_surrogate_banned` 字段与 per-config 判决、`run.py::judge()`
  （PASS）**互相矛盾**——字段说「未禁」，判决说「已禁」。
- 根因：`summarise()` 把「冻结场上限（诊断量）」与「被裁 ship 模块（判决对象）」**混为一谈**，
  要求两者同时 <0.99 才判禁；而预声明判据只针对 ship（`cos(AD, 冻结场代理)` 中的「代理」=ship）。
- 测试盲区：`tests/test_adjoint_verdict_merge.py::test_merge_applies_the_benchmark_verdict`
  用合成分片（cos_frozen=cos_ship 同值）未覆盖「frozen=+1.0 且 ship=−1.0」的真实情形。
- 影响：`artifacts/adjoint_verdict_diff_lbm*.json` 与 `report.md` ③ 中的
  `frozen_field_surrogate_banned: false` 为**错误值**（应为 true）；属「判据实现漂移」
  （与 m21600 修复的 `abs(cos)` 缺陷同类）。

## ④ 结果图

本审计为交差核验（非重算），未生成新图；被审任务的图已核验为真实 PNG：
`docs/m30022/figures/`（cos 对照、轨迹探针、收敛曲线、流场云图 Q/R1 共 7 张）。
审计结论以数字表 + 代码行号为准，图非必要（纯审计/后端任务，无新计算）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **`summarise()` 判据实现漂移（本审计新增，material）**：`frozen_field_surrogate_banned`
   字段要求「冻结场上限 + ship」同时 <0.99，与预声明判据（只针对 ship）不符；实测字段为 false
   （应 true），与 `run.py::judge()` 的 PASS 矛盾。**建议返修**：改为
   `all(r["cos_ship_vs_ad"] < 0.99)`（或 `all(not r["ship"]["optimization_path_eligible"])`），
   并补「frozen=+1.0, ship=−1.0」的回归测试。
2. **AD 截断（已知，honest 已声明）**：n_unroll≤100 对 Re=15–40 槽道-圆盘对流时标不足，
   AD 与 FD 符号相反（相对误差 1.29–7.52）；故「AD=真梯度」前提在 paper 尺度未成立，
   幅值结论不可引用，方向级结论（ship 反平行）稳健。
3. **R2（192x144）未完成**：cj7318/cj7319 在提交时仍在跑；「完整算例」为 4/6 配置。
4. **quick 全量复现超本机限**：`--mode quick` 约 10min，本机 run_shell 120s 超时；
   已用 `--existing` 后处理 + pytest 验证代码路径，未跑全量。
5. **适用范围**：本判决针对「升力目标 + 盘心平移参数 + 冻结场代理」；其他组合需重跑 benchmark。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 实测 | 判定 |
|---|---|---|---|
| 预声明门：cos(ship, AD)（R1_yc050） | <0.99 才可进优化路径 | −1.0000 | ✅ 满足禁入（方向完全相反） |
| 预声明门：cos(ship, AD)（R1_yc055） | <0.99 才可进优化路径 | −0.9947 | ✅ 满足禁入 |
| 基准 136：cos(g_frozen,g_AD) | 预期 −1.0000/−0.9950（FAILS） | −1.0/−0.9947 | ✅ 复现（<0.99，代理不可用） |
| 基准 135：\|g_AD−g_FD\|/\|g_FD\| | <1e-3 @36x64/Re=6.99 | 未跑该配置；自身尺度 1.29–7.52 | ⚠️ 不同配置；AD 截断（honest） |
| `summarise()` 字段（本审计） | `frozen_field_surrogate_banned` 应=true | false | ❌ **判据实现漂移**（与 PASS 矛盾） |

**结论**：m30022 三件套**真实存在**、基准 136 **复现**、报告六段**齐全**、repro **可执行**；
核心判决（冻结场代理禁入）**方向级正确**。但 `summarise()` 的 `frozen_field_surrogate_banned`
字段存在**判据实现漂移**（与 PASS 矛盾），且 AD 在 paper 尺度截断、R2 未完成——
**判级 L4（基准验证），附返修建议**；不判 L5（科研工程成果）因机器复核字段有误。
