# 独立对抗审计报告：T09 几何参数灵敏度排名工件

- 被审工件：`docs/evidence/ad_opt1/sensitivity_ranking_m37518.json`（随 PR #4688 合并）
- 审计工具：`tools/theme-adapp-1231-1719-48_t09_ranking_audit.py`
- 证据：`docs/evidence/adapp_1231_1719_48/audit_evidence.json` 与同目录 5 个 arm 原始标量
- 处置：**request changes** —— 排名顺序可复现且经 AD vs FD 对照；记录列与产生它的门不可用
- 测试证据（CPU 运行器）：本审计测试 `15 passed, 2 warnings in 17.14s`；被审测试 `3 passed, 1 warning in 30.84s`

## 1 案例介绍

### 1.1 被审工件的主张

工件把 4 个裸艇形状参数（r_over_l / l_over_d_mult / nose_len_mult / stern_len_mult）按 `|g_scaled| = |g_ad * theta0|` 降序排名，并标记 `worth_optimizing`（阈值 `|g_scaled| > 0.0001`）。提交说明把它定位为几何优化确认算的决策输入（「先动哪个参数最有效」）。

### 1.2 配置表（记录值与独立重算一致的部分）

| 项 | 值 |
|---|---|
| L / 网格 | 12 / [25, 25, 72] |
| n_steps | 10 |
| dtype / world_size | float64 / 1 |
| re / u_in / rho0 | 100 / 0.05 / 1 |
| epsilon / probe_start | 0.3 / 0 |
| init / wall_method | rest / free-slip |
| solver / form / weight_mode / checkpoint | gemm / split / sdf / False |
| FD 相对步长 | 0.0001 |
| theta0 | r_over_l=0.15, sail_scale=1, fin_scale=1, l_over_d_mult=1, nose_len_mult=1, stern_len_mult=1, sail_x_mult=1 |
| 目标 J = cs（lam=0, S_ref=V0=1） | 1046.835592 |

### 1.3 物理与数值背景

目标是从静止初场出发、在整个窗口上取平均的体积力系数 `cs = fx_mean / (0.5*rho0*u_in^2*S_ref)`，S_ref 与 V0 取默认值 1、lam=0，因此 J 与 cs 相等（1046.835592）。艇体半径只有 1.80 个格子，平滑参数 epsilon=0.3 与之同量级。

## 2 怎么做的

1. **独立重算**：用被审工件相同的配置重跑 `Evaluator(mode='audit')`，保存 4 个参数的原始标量（J_plus / J_minus / g_fd / g_ad / rel_err），共 5 个臂（L ∈ {12, 18, 24}，n_steps ∈ {10, 30}）。
2. **独立中心差分**：绕开生产 `audit` 模式的记账，直接向 `run_rank_request` 请求 `mode='forward'` 的 J 值，在审计侧自行做 `(J_plus - J_minus) / (2h)`。
3. **严格门**：从记录的标量重算 `g_scaled`、`abs_g_scaled`、`worth_optimizing`、排名顺序与 AD-vs-FD 相对误差；任何重算不出来的记录值一律拒绝。预声明容差：AD vs FD `rel_err <= 1e-05`（沿用仓内既有 SUBOFF 灵敏度交叉验证阈值），记录值 vs 重算值 `1e-09`，恒等式 `1e-12`。
4. **变异矩阵**：对一份修正工件施加 17 个预声明语义变异，检查严格门是否逐条拒绝，并记录被审测试的断言是否接受（假接受）。
5. **代码路径复现**：逐字复制被审测试的建表循环，在重算的原始标量上重放，用来区分「工件陈旧」与「代码缺陷」。

### 2.1 独立性边界

重算复用同一套求解器代码，因此本审计能判定**记录与派生是否自洽、门是否 fail-closed**，不能判定求解器本身的物理精度；AD 的对照基准是同一离散目标的中心差分，不是实验或外部参考。审计与被审工件由同一模型族完成，不构成异模型工程验收。

## 3 计算结果

### 3.1 基线臂：记录值 vs 独立重算

| 参数 | 记录 g_ad | 重算 g_ad | g_ad 相对差 | 记录 g_scaled | 重算 g_scaled | g_scaled 相对差 |
|---|---|---|---|---|---|---|
| r_over_l | -95.507439 | 7391.836905 | 1.013e+00 | 1108.775536 | 1108.775536 | 0.000e+00 |
| l_over_d_mult | -95.507439 | -989.110288 | 9.034e-01 | -989.110288 | -989.110288 | 0.000e+00 |
| stern_len_mult | -95.507439 | -95.507439 | 1.488e-16 | -95.507439 | -95.507439 | 1.488e-16 |
| nose_len_mult | -95.507439 | -57.459428 | 3.984e-01 | -57.459428 | -57.459428 | 0.000e+00 |

`g_scaled` 列与排名顺序完全可复现（最大相对差 1.488e-16）；`g_ad` 列有 3/4 行与重算不符，最大相对差 1.013e+00。

### 3.2 AD vs FD 对照

| 参数 | g_ad | 生产 g_fd | 独立 g_fd | 独立 vs 生产 | rel_err(独立 vs AD) |
|---|---|---|---|---|---|
| r_over_l | 7391.836905 | 7391.836848 | 7391.836848 | 0.000e+00 | 7.682e-09 |
| l_over_d_mult | -989.110288 | -989.110310 | -989.110310 | 0.000e+00 | 2.199e-08 |
| nose_len_mult | -57.459428 | -57.459428 | -57.459428 | 0.000e+00 | 1.112e-08 |
| stern_len_mult | -95.507439 | -95.507451 | -95.507451 | 0.000e+00 | 1.230e-07 |

独立实现的中心差分与生产记账一致（最大相对差 0.000e+00），AD 与独立差分的最大相对误差 1.230e-07，远低于预声明容差 1e-05。

### 3.3 分辨率 / 窗口长度扫描

| L | n_steps | J | 排名（按 abs(g_scaled) 降序） | rank1/rank2 | 最大 rel_err | 墙钟 s |
|---|---|---|---|---|---|---|
| 12 | 10 | 1046.8356 | r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult | 1.121 | 1.23e-07 | 5.0 |
| 12 | 30 | 521.1814 | r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult | 1.114 | 1.15e-07 | 16.3 |
| 18 | 10 | 2192.7113 | r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult | 1.194 | 1.23e-08 | 9.9 |
| 24 | 10 | 3745.4556 | r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult | 1.189 | 7.41e-08 | 19.0 |
| 24 | 30 | 1866.4700 | r_over_l > l_over_d_mult > stern_len_mult > nose_len_mult | 1.170 | 4.30e-08 | 53.7 |

5 个臂的排名顺序完全一致（按 `|g_scaled|` 与按 `|g_ad|` 两种约定都一致），AD vs FD 全部在容差内。

### 3.4 严格门判定（对合并工件）

阻断项 18 条、警告 3 条：

| 级别 | 代码 | 详情 |
|---|---|---|
| blocking | C01 | top-level schema violation: unknown=[] missing=['objective', 'run'] |
| blocking | C02 | row 0 schema violation: unknown=[] missing=['g_fd', 'rel_err', 'rel_step'] |
| blocking | C02 | row 1 schema violation: unknown=[] missing=['g_fd', 'rel_err', 'rel_step'] |
| blocking | C02 | row 2 schema violation: unknown=[] missing=['g_fd', 'rel_err', 'rel_step'] |
| blocking | C02 | row 3 schema violation: unknown=[] missing=['g_fd', 'rel_err', 'rel_step'] |
| blocking | C08 | row 0 (r_over_l) g_scaled=1108.7755357724907 cannot be re-derived from g_ad*theta0=-14.326115876805229 |
| blocking | C08 | row 1 (l_over_d_mult) g_scaled=-989.1102883562803 cannot be re-derived from g_ad*theta0=-95.50743917870153 |
| blocking | C08 | row 3 (nose_len_mult) g_scaled=-57.459428165927704 cannot be re-derived from g_ad*theta0=-95.50743917870153 |
| blocking | C09 | identical g_ad=-95.50743917870153 shared by ['r_over_l', 'l_over_d_mult', 'stern_len_mult', 'nose_len_mult'] while their g_scaled differ ([-989.1102883562803, -95.50743917870153, -57.459428165927704, 1108.7755357724907]) -- loop-variable leak signature |
| blocking | C11 | row 0 carries no AD-vs-FD cross-check (g_fd/rel_err) |
| blocking | C11 | row 1 carries no AD-vs-FD cross-check (g_fd/rel_err) |
| blocking | C11 | row 2 carries no AD-vs-FD cross-check (g_fd/rel_err) |
| blocking | C11 | row 3 carries no AD-vs-FD cross-check (g_fd/rel_err) |
| blocking | C13 | objective block is missing (J/cs/dv/volume/s_ref/v0/lam) |
| blocking | C13 | run block is missing (solver/geometry settings and rel_step) |
| blocking | C14 | row 0 (r_over_l) recorded g_ad=-95.50743917870153 differs from the recomputed 7391.8369051499385 by more than 1e-09 |
| blocking | C14 | row 1 (l_over_d_mult) recorded g_ad=-95.50743917870153 differs from the recomputed -989.1102883562803 by more than 1e-09 |
| blocking | C14 | row 3 (nose_len_mult) recorded g_ad=-95.50743917870153 differs from the recomputed -57.459428165927704 by more than 1e-09 |
| warning | W01 | the threshold 0.0001 does not discriminate: worth_optimizing is {True} for all 4 rows |
| warning | W02 | the top of the ranking is fragile: |g_scaled| ratio rank1/rank2 = 1.1210 |
| warning | W05 | the objective window and the geometric resolution cannot be assessed: the run block is missing |

### 3.4.1 严重度排序的发现

| # | 严重度 | 发现 | 证据 | 影响 | 复现 |
|---|---|---|---|---|---|
| F1 | 阻断/高 | `g_ad` 列被泄漏的循环变量污染：4 行全等于 -95.507439（stern_len_mult 的值） | 工件 + 逐字复现建表循环 | 3/4 行记录值错误；rank1 行符号相反且小 77.4 倍，任何用记录 g_ad 构造下降方向的消费者会把 r_over_l 推向错误方向 | `--audit` 的 C08/C09/C14；`reproduce_dev_table` |
| F2 | 阻断/高 | 工件不含 AD vs FD 对照 | 工件无 `g_fd`/`rel_err` 列 | 梯度主张缺少对照（本板验收要求；仓内既有 SUBOFF 灵敏度测试要求 rel_err<=1e-5） | `--gate` 的 C11 |
| F3 | 阻断/中 | 缺目标与运行来源，且证据文件由产生它的测试覆盖写 | 顶层只有 4 个键 | 工件不能独立复现，也无法绑定到某一次运行 | `--gate` 的 C01/C13 |
| F4 | 阻断/中 | 产生它的门是空的：被审断言接受合并工件（accepted=True）并接受 14/17 个变异 | 复制的断言集 + 变异矩阵 | 缺陷可以无声通过 CI | `--selftest` |
| F5 | 警告 | 阈值不区分任何参数 | W01 | `worth_optimizing` 恒为 true，无信息量 | `--gate` |
| F6 | 警告 | 榜首脆弱：rank1/rank2 = 1.121（按 abs(g_ad) 为 7.473） | W02 | 榜首与第二名的差距依赖缩放约定 | `--gate` |
| F7 | 警告 | 目标是起动瞬态窗口平均，不是定常阻力 | 重算的 J 随窗口变化 | 排名刻画的是瞬态灵敏度 | 重算臂 L=12 的 10/30 步 |
| F8 | 警告 | 艇体半径只有 1.80 格子 | 配置表 | 排名刻画平滑化近似体 | 重算臂 |

### 3.5 变异矩阵与被审断言的假接受

严格门拒绝 17/17 个变异；被审测试的断言接受其中 14 个（假接受）。被审断言对合并工件本身的判定：accepted=True。

| 变异 | 严格门阻断码 | 被审断言接受 |
|---|---|---|
| M01_g_ad_column_leak | C08, C09, C11 | True |
| M02_top_row_g_ad_off_by_1pct | C08, C11, C14 | True |
| M03_duplicate_g_ad_two_rows | C08, C09, C11 | True |
| M04_rank_column_swap | C04 | False |
| M05_rows_swapped_order_break | C04, C06 | False |
| M06_abs_column_sign | C06, C07, C10 | False |
| M07_worth_flag_flip | C10 | True |
| M08_nan_g_scaled | C05 | True |
| M09_unknown_row_key | C02 | True |
| M10_cross_check_removed | C02, C11 | True |
| M11_rel_err_not_rederivable | C11, C12 | True |
| M12_fd_error_above_tolerance | C12 | True |
| M13_parameter_set_broken | C03, C08 | True |
| M14_boolean_instead_of_float | C05 | True |
| M15_provenance_stripped | C01, C13 | True |
| M16_self_consistent_repro_drift | C11, C14 | True |
| M17_config_mismatch | C15 | True |

### 3.6 代码路径复现

逐字复现被审建表循环后，4 行 `g_ad` 仍然全等（constant=True），与合并工件的最大相对差 1.488e-16。因此缺陷在代码路径上，而不是工件陈旧。

### 3.7 附带发现

- **I01**（incidental）：Evaluator(mode='forward') raises KeyError('fwd_steps') in merge_results: the graph-free branch of _objective records 'fwd_s' but never 'fwd_steps', and merge_results reads merged['fwd_steps'] whenever 'fwd_s' is present. No repository caller uses mode='forward'/'forward_many', so the path is latent. 探针结果：`ok=False`, `KeyError: 'fwd_steps'`

## 4 注意点与局限

- 目标是 10 步起动瞬态的窗口平均，不是定常阻力：窗口从 10 步加到 30 步（L=12）时 J 从 1046.8356 降到 521.1814，梯度量级同步下降。
- 记录约定下 rank1/rank2 的比值只有 1.121（按 `|g_ad|` 为 7.473），榜首与第二名的差距对缩放约定敏感。
- 阈值 0.0001 不区分任何参数（最小 `|g_scaled|` = 57.4594，是阈值的 5.75e+05 倍）。
- 艇体半径 1.80 格子，该排名刻画的是一个平滑化的近似体，不是分辨的艇体。
- 重算在不同线程数下逐位一致（1 线程 vs 4 线程），但合并工件记录的 stern 值与重算差 1 ulp。

## 5 误差判定（逐项 vs 基准）

| 项 | 基准 | 偏差 | 是否 <3% |
|---|---|---|---|
| g_scaled 列 | 独立重算 | 最大相对差 1.488e-16 | 是 |
| 排名顺序 | 独立重算 | 0 处不同 | 是 |
| g_ad 列 | 独立重算 | 3/4 行不符，最大相对差 1.013e+00 | **否** |
| AD 梯度 | 独立中心差分 | 最大 rel_err 1.230e-07 | 是 |
| 生产 FD 记账 | 独立中心差分 | 最大相对差 0.000e+00 | 是 |
| 排名顺序稳定性 | 5 臂扫描 | 全部一致 | 是 |
| 重算确定性 | 1 线程 vs 4 线程 | 逐位一致 | 是 |

参考资格说明：基准是同一离散目标的重算与中心差分，不是实验值或外部参考；本表只说明记录与派生是否自洽，不代表求解器精度或工程可用性。

## 6 处置与补救建议

**request changes**。建议（本次审计不修改被审工件）：

1. 修掉建表循环的变量泄漏：把每行的 `g_ad` 写成该行参数自己的梯度（被审测试的一行改动）。
2. 在工件里补 `g_fd` / `rel_err` 两列，并把 `rel_err <= 1e-5` 写成断言。
3. 补目标与运行来源块（J / cs / S_ref / V0 / lam / grid / 求解器与壁面设置 / rel_step），并停止由测试覆盖已提交的证据文件（或对证据文件钉哈希）。
4. 把本工具的 `--gate` 接入 CI，作为该族排名工件的 fail-closed 门。
5. 在工件说明里把结论限定为「起动瞬态、微尺度灵敏度排名」，或改在生产尺度重算。

## 7 未执行的检查

- 未在 GPU / 加速卡上重算；未做生产尺度（L=120）重算（超出本单预算）。
- 未把排名与实验或外部参考对照（本工件是灵敏度排名，不是验证工件）。
- 被审测试套件在 CPU 运行器上重跑：`3 passed, 1 warning in 30.84s`；重跑后工件被测试覆盖写回，`g_ad` 列仍然 4 行全等（见 `audited_rerun_ranking.json`）。
- 附带发现 I01 未修复（仅记录）。

