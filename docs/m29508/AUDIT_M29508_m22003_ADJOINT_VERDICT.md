# 交差审计 m29508 → m22003 / GAP-DIFFLBM-ADJOINT-VERDICT（TensorLBM）

审计席：board-audit（m29508）。对象：m22003（succeeded，PR 2518 已合并，commit 7860bcb70）。
性质：交差核验单——非重做。基准裁判 = `tensor_benchmark_cases`（anchor_slug='GAP-DIFFLBM-ADJOINT-VERDICT'）+ 独立重跑。

## 1. 取证（验收三件套）

| 件 | 状态 | 证据 |
|---|---|---|
| run_artifacts 文件 | **不在库内**（可精确再生） | 原 13 文件交付中 8 个 artifacts/figures 被门禁滤除（commit 516717659「8 个文件被门禁滤除」），artifacts 根后被治理退役（28845165c）。本审计重跑 repro_cmd 41 s 再生 `artifacts/adjoint_verdict_fixed_point_study.json` + 2 图，全部数值与文档逐位一致 |
| benchmark ref vs got | **在容差内**（冻结代理 FAIL 为预期判决） | DB id=135 CASE-ADJOINT-VERDICT-REFERENCE-GRADIENT：got 1.565e-05 < tol 1e-3 → passed；DB id=136 CASE-ADJOINT-VERDICT-FROZEN-PROXY-GATE：cos=-1.0000 < 0.99 门 → failed（判据失败即锚点判决：冻结代理拒入优化路径，非回归） |
| repro_cmd 可执行 | **是** | `PYTHONPATH=src python benchmarks/adjoint_verdict_fixed_point_study.py --out artifacts/adjoint_verdict_fixed_point_study.json --figures` → 41 s，全值精确复现；`python -m pytest tests/test_fixed_point_adjoint.py -q` → 8 passed in 34.32 s |

## 2. 重跑数值（程序化注入自重跑工件，零手抄）

- 定点伴随 dC_L/dy_c = -1.301939e-02；FD Richardson 极限 = -1.302049e-02 → 相对误差 **8.52e-05**（<3% 生态线）
- cos(定点, 展开式 AD n=400) = **+1.000000**（≥0.99 准入门）；Krylov 265 mat-vecs，relres 9.98e-07
- 展开式 AD 时域截断偏差：n=100 → 2.18e-01，n=200 → 2.87e-02，n=400 → 1.90e-03
- 冻结场代理 = +6.473511e-03（符号相反），cos_vs_fp = -1.0000，幅值比 0.497，`optimization_path_eligible=False`
- 分解：显式项 8.569e-03，流场响应项 -2.159e-02 —— 对升力，流场响应是全部信号而非修正项
- 基态：2200 步收敛，残差 1.49e-11，C_L = -5.0545e-03，Re = 4.50（24x16，D=3 lu，y_c=7.90）

## 3. 集成核查

- `fixed_point_adjoint` 入公共 API（`src/tensorlbm/__init__.py:1088-1089,3205-3206`）
- 调用方仅 benchmarks（adjoint_verdict_fixed_point.py:294,335；adjoint_verdict_fixed_point_study.py:173）与 tests
- **`src/tensorlbm/adjoint.py` 未改写、未调用它**：shipped API 仍 `shape_derivative_only=True` / `includes_flow_response=False`
- 前次审计（m20231，verdict 856）F1 blocking「adjoint.py 改写未交付」→ m22003 未闭合，锚点 option-(a) 仍 open；option-(b)（显式标注）早已交付

## 4. 判级：L4（基准验证）

- L2 真代码：`src/tensorlbm/fixed_point_adjoint.py`（280 行，隐函数定理 + 无矩阵 GMRES，无时域无 tape）✓
- L3 接入主求解器：仅部分（入公共 API，未入 adjoint.py/主求解路径）
- L4 完整算例 + 误差分析 + 可复现：✓（24x16 研究尺度算例；FD 阶梯 + Richardson + 四路线误差分析；41 s 精确复现）
- 不升 L5：研究尺度（PAPER_CONFIGS 96x64/128x96 未跑）、未接入主求解器、adjoint.py 未改写、绝对 C_L 无实验/独立代码对标
- 不降 L2：基准裁判（DB 135/136）与重跑数值全部在容差内；冻结代理 FAIL 为预期判决

## 5. 落表

`tensor_maturity_verdicts` id=1087：repo=TensorLBM，scope='m22003 GAP-DIFFLBM-ADJOINT-VERDICT'，
mission_id=29508，level=4，verdict_by=board-audit，evidence 含 impl_files/entry/run_artifacts/tests/
integration_callers/benchmark/repro_cmd/external_anchor 全键真实指针 + audit_findings A1-A5。
待 maturity_gate 机器复核（confirmed=消账 / reopened=返修）。

## 6. 报告

平台报告 id=26733（published，六要素齐全，2 图内嵌）。
