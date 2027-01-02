# X365 — Q2 生产快速路径接 GEMM 等价性验证（生产构型）

## 具体任务
为 suboff_fast_cpu 完整生产链（soft 几何 + 边界 + 探针 + soft 反弹）创建 gemm_step._mm 等价 wrapper，并验证与 eager 生产链的数值等价性（fp64 ≤1e-6，fp32 ≤1e-5），容器 L=12/50 步。

## 为什么值得做
X323 审计 X316 发现：X316 的 GEMM-vs-eager 等价性证据仅覆盖 2/8 生产算子（碰撞 + 周期拉流），未覆盖 6 个关键算子（soft NoDynamics mix / free-slip walls / equilibrium inlet / copy outlet / probe / soft bounce-back）。这意味着生产构型的 GEMM 等价性**无证据**。本单补全生产构型等价性验证。

## 去重检查
- CLAIMS.jsonl：X316 (m37604)、X345 (m37828)、X323 (m37604 audit) 已登记，但 X323 是审计而非实现，X316 仅测试周期链
- 仓内近 30 条提交：无新增生产构型 GEMM wrapper
- 未合并 PR：无重复
- 增量：首次在生产构型（含 soft 几何/边界/探针）上验证 GEMM-vs-eager 等价性

## 验收
- 容器 L=12/Re=1000/50 步，fp64 max_rel_diff ≤1e-6，force_rel_diff ≤1e-5
- fp32 max_rel_diff ≤1e-5，force_rel_diff ≤1e-5
- pytest >= 5 全过
- site_gate 全 []
- 0 远端作业

## 预算
- 容器内微型冒烟（L=12，50 步，~10 分钟）
- 0 远端作业
