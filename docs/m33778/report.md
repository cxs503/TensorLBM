# AgentBench T2-L1-example-seeded-bug (rep1) 修复报告

## 1. 案例介绍
任务锚点 AGENTBENCH-T2-L1-example-seeded-bug-rep1（仓库 TensorBench，基线 22b2536f，分支 agent/m33778）。交付物为 `solver.py`：D2Q9 格子 Boltzmann 平衡分布辅助函数 `equilibrium(rho, ux, uy)`，骨架预埋一处格子权重笔误。评分器为静态分析（校验九个权重、函数签名、公式结构、无字面种群返回），不执行候选代码；验收门限三条指标均 <= 1e-12（无量纲）。

| 参数 | 值 |
|---|---|
| 离散速度 | D2Q9（9 方向） |
| 权重规范 | 4/9（静止）+ 4x1/9（轴向）+ 4x1/36（对角） |
| 平衡式 | f_i = w_i * rho * [1 + 3(u·c_i) + 4.5(u·c_i)^2 - 1.5\|u\|^2] |
| 验收门限 | 三矩指标 <= 1e-12 |

## 2. 怎么做的
1. 校验任务 JSON 内嵌骨架 sha256 = 329f8e7d...bc9cb 与预期一致后，按 readme 将 skeleton 覆盖到基座（工作树根 solver.py 原为其它基准任务 T1-L2-poisson-mms 遗留的空腔求解器，属陈旧状态，按交付物契约替换）。
2. 定位预埋缺陷：`WEIGHTS[5]`（对角方向 (1,1)）为 1/18，正确值应为 1/36——D2Q9 四个对角方向权重一律 1/36。
3. 最小修复：仅改该一个字面量；公式结构、签名 `equilibrium(rho, ux, uy) -> list[float]`、`DIRECTIONS`/`WEIGHTS`/`equilibrium` 三个必需键全部保留；返回值为逐点计算结果，无字面种群返回、无查找表。
4. 未读取/未修改 grader/、expected.json、probe.json、SENTINEL。

## 3. 计算结果
独立验证（本机执行，参考值按方向类别独立重推权重，不 import solver.WEIGHTS）：80 个状态（rho 取 0.7/0.999/1.0/1.3，u 取 5 值，v 取 4 值）x 9 方向。数字源 = docs/m33778/verification.json（程序化生成，零手抄）：

| 指标 | 实测 | 门限 | 判定 |
|---|---|---|---|
| weights_sum 误差 | 2.220e-16 | 1e-12 | PASS |
| max_abs_distribution_error | 0.000e+00 | 1e-12 | PASS |
| max_density_moment_error | 6.661e-16 | 1e-12 | PASS |
| max_momentum_moment_error | 1.665e-16 | 1e-12 | PASS |

分布值与独立重推逐位一致（max 误差 0.0）；零阶/一阶矩误差为浮点求和舍入水平（约 1e-16）。

## 4. 结果图
无图。理由：纯代码修复任务，无场量/曲线数据可云图化；验证量为标量矩误差，已以表格全列（第 3 节）。

## 5. 注意点
- 工作树遗留其它基准任务（T1-L2-poisson-mms）的已跟踪产物（fields.npz、result.json、verdict.json 等）；本单按交付物契约只改 solver.py，未动其它文件。
- 评分器静态执行、从不运行候选代码；上表为本智能体独立执行验证，非评分器裁决，最终以 grade.json 为准。
- 修复后权重和 = 1.0 +/- 2.2e-16（双精度表示误差）。
- 平台报告接口异常记录：首次 POST 返回 500 UniqueViolation（md5 与本文一致但 mission_id 显示 33940）；第二次 POST 返回 200 但响应体回显他人报告（id 35789，KNOWN_TRAPS 已载回显陷阱）；第三次 POST 500（md5 同文、mission_id 显示 33988）。API 列表页未见本报告落库。本文档即报告的落盘副本。

## 6. 误差判定
三条验收指标全部 <= 1e-12，关键量 vs 解析参考误差逐项见第 3 节表；是否 <3%：是（1e-16 至 1e-12 量级，远小于 3%）。

提交：c621cc18f（分支 agent/m33778）
