# 交差审计 m29165：XVAL-LBM-DIFFUSE-INTERFACE-WETTING-VIA-WALL-ORDER 判级 L3（L4 基准门未过）

审计单 m29291（board-audit）。对象：m29165（succeeded，PR 3149 merged，commit d5c47778d）。
基准裁判：`tensor_benchmark_cases` 锚点行（tolerance = 每点 <15%，predeclared accept_pct=15.0）。
**结论：判级 L3。L4 判据未过（port 臂 7/10 点超差、交付工件为未收敛 --quick 运行、外部 OSS 锚 WITHHELD）；mission headline 自称 "L4 benchmark" 属虚标，差异见 §5/§6。**

## 1. 案例介绍（物理背景 / 几何 / 参数表）

扩散界面（diffuse-interface）润湿模型不直接给定接触角，而是通过壁面阶参数 `psi_w`（ghost layer 边界值）
进入化学势，使平衡接触角成为自由能 `a(psi^2-1)^2/4` 的涌现量，解析律 `cos(theta) = (3 psi_w - psi_w^3)/2`。
对标对象：OSS `ebinan92/Fingering_dynamics` 的 wall-order-parameter 做法（其参考值未产出数字，NaN，WITHHELD）。

几何：二维 D2Q9 格子，上下壁面 + ghost 行，x 周期；初始为贴壁液滴（半径 16，面积守恒）。
参数：sigma=0.05；xi ∈ (2, 3, 4)；psi_w ∈ (-0.5, -0.35, 0, 0.35, 0.5, 0.7)；域 56x80（psi_w=+0.70 用 100x160）。
双臂设计：port 臂 = 忠实移植的 Allen-Cahn 松弛（基准裁判对象）；CAC 臂 = 生产求解器 `CAC2D(wall_phi_policy="wall_order")`（独立对照臂，非基准对象）。

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

审计流程（本单 m29291，独立复算，不采信自述）：
1. 取证：读 m29165 的 result（tensor_dev_missions）、工作树 `/root/tp-agent/work/m29165`、`predeclared.json`、`summary.json`、`runs/*/result.json`（13 个目录：10 port + 3 cac）。
2. 基准裁判：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-DIFFUSE-INTERFACE-WETTING-VIA-WALL-ORDER'`，逐点核 got vs ref 是否在 15% 容差内。
3. 复现核验：备份 runs/ 后重跑 `run_xval.py sweep --quick && summarize`（exit 0），逐字段 diff 新旧 result.json。
4. 测试核验：`pytest tests/test_wall_order_parameter_wetting.py tests/test_xval_wall_order_wetting.py -q` → **31 passed, 1 xfailed**（103 s）。
5. 集成核验：grep 生产求解器 `cac_lbm2d.py` 的 wall_order 策略与 `ladder.contact_wall_order` 调用链。
6. 落表：`tensor_maturity_verdicts` id=1045（level=3, verdict_by=board-audit, gate_state=pending 待 maturity_gate 机器复核）。

工具链：torch 2.7.1 CPU float64（port）/ float32（cac）；matplotlib 出图；所有数字由脚本从 result.json 程序化注入（零手抄）。

## 3. 计算结果（数字表，程序化注入）

**Port 臂（基准裁判对象，tolerance <15%/点）**：3/10 过门；窗口内（|psi_w|<=0.5）median |err| = 22.08%，max |err| = 84.65%；**10/10 行 converged=false（4000/30000 迭代，--quick 截断）**。

| psi_w | xi | theta_got [deg] | theta_ref [deg] | err | <15% | converged | iters |
|---|---|---|---|---|---|---|---|
| -0.50 | 3 | 144.66 | 133.43 | +8.42% | PASS | no | 4000 |
| -0.35 | 3 | 134.06 | 120.24 | +11.49% | PASS | no | 4000 |
| +0.00 | 2 | 128.12 | 90.00 | +42.36% | FAIL | no | 4000 |
| +0.00 | 3 | 109.87 | 90.00 | +22.08% | FAIL | no | 4000 |
| +0.00 | 4 | 97.81 | 90.00 | +8.67% | PASS | no | 4000 |
| +0.35 | 2 | 110.36 | 59.76 | +84.65% | FAIL | no | 4000 |
| +0.35 | 3 | 85.42 | 59.76 | +42.92% | FAIL | no | 4000 |
| +0.35 | 4 | 70.89 | 59.76 | +18.62% | FAIL | no | 4000 |
| +0.50 | 3 | 74.91 | 46.57 | +60.86% | FAIL | no | 4000 |
| +0.70 | 3 | 39.10 | 28.54 | +37.00% | FAIL | no | 4000 |

**CAC 臂（独立对照，非基准对象）**：3/3 过门，max |err| = 1.27%。

| psi_w | theta_got [deg] | theta_ref [deg] | err | <15% |
|---|---|---|---|---|
| +0.00 | 89.09 | 90.00 | -1.01% | PASS |
| +0.35 | 59.18 | 59.76 | -0.98% | PASS |
| +0.50 | 45.98 | 46.57 | -1.27% | PASS |

复现核验：重跑后 13 个 result.json 与交付版逐字段一致（唯一差异为 wall_seconds 墙钟时间）→ **repro_cmd 可执行且确定性成立**（--quick 配置下）。

## 4. 结果图

- 图 1（fig1_port_gate.png）：port 臂逐点 |err| 对 15% 预声明门与 3% 参考线——7/10 超门，红柱为 FAIL 点。
- 图 2（fig2_psi_field_and_angles.png）：左=失败案例 psi_w=+0.35, xi=3 的 psi 场云图（psi=0 等值线为界面）；右=theta(psi_w) 曲线：CAC 臂贴解析 Young 律（<1.3%），port 臂在 psi_w=+0.35 处偏离 42.9%。

## 5. 注意点（踩坑 / 局限 / 适用范围）

1. **交付工件与预声明停止规则冲突**：predeclared.json 规定 "fixed iteration cap 30000 for every port run"，但交付的 10 个 port 工件全部是 `sweep --quick`（4000 迭代，converged=false）。官方 repro_cmd（不带 --quick）跑 30000 迭代，**不能**复现交付的 4000 迭代工件——工件与文档化复现命令不对应。
2. **报告与工件不一致**：docs 报告写 "最大迭代步数：30,000 (Port)"，工件实为 4000；mission result 文本写 "2/10 pass"，数据实为 3/10 pass（psi+0.00_xi4.0 的 8.67% 被漏计）。
3. **工件未入库**：`runs/` 被 .gitignore:110 忽略，PR 3149 只含 docs md + summary.json，但 commit message 声称 "Artifacts: summary.json, runs/*.json, psi.npz"——runs/*.json 与 psi.npz 不在提交里，run_artifacts 仅存在于工作树磁盘。
4. **平台报告缺失**：tensor_reports 无 m29165 行（report_id=NULL，report_owed=false 为陈旧标志）；六段报告仅存在于工作树 docs md。
5. **外部锚 WITHHELD**：OSS 参考未产出数字（NaN，cj1656 排队中）；解析 Young 律与模型共享自由能，属一致性锚而非独立实验。
6. 失败机理：psi_w>0 时壁面吸附层容量增大（layer_fraction 0.18–0.51），液滴形态畸变使球冠反演失效；但 --quick 未收敛是本次超差的主导因素（上一轮全量 30000 迭代审计 m17853 记录 median |err| 1.60%、9/10 过门，仅 psi_w=+0.70 以 29.52% FAIL）。

## 6. 误差判定（关键量 vs 基准，逐项）

基准裁判 = tensor_benchmark_cases 锚点行（<15%/点）：

| 关键量 | ref | got | 误差 | 判定 |
|---|---|---|---|---|
| port 臂 10 点（基准对象） | 解析 Young 律逐点 | 见 §3 表 | 3/10 在 15% 内（8.42/11.49/8.67%），7/10 超差（18.62–84.65%） | **FAIL（门未过）** |
| CAC 臂 3 点（独立对照） | 解析 Young 律逐点 | 见 §3 表 | max 1.27% | PASS |
| 是否 <3%？ | — | — | CAC 臂 3/3 点 <3%（是）；port 臂 0/10 点 <3%（否） | **port 臂否，CAC 臂是** |

**判级 L3 依据**：L2 成立（真实实现：wall_order_parameter_2d.py 700 行非占位，输入→计算→输出经复跑验证）；L3 成立（集成进生产求解器 CAC2D 的 wall_order 策略，ladder.contact_wall_order 真调用，5 个测试文件 31 passed）；**L4 不成立**（基准门 7/10 超差 + 工件未收敛违反预声明停止规则 + 外部锚 WITHHELD）。与上一轮同锚审计（m17896 判 L3）一致。
