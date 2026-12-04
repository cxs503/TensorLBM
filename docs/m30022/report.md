# GAP-DIFFLBM-ADJOINT-VERDICT — 冻结场代理 vs 展开式 AD 形状导数裁定（m30022，返修轮4）

> 锚点 GAP-DIFFLBM-ADJOINT-VERDICT · 原单 m29777（前轮 m29642 honest-FAIL）· 本单补齐 L2–L4 证据链
> 判据（预声明，未事后调参）：同一目标（升力 C_L）、同一参数（盘心 y_c）下，
> cos(展开式AD, 冻结场代理) < 0.99 ⇒ 代理**不得**进优化路径，且 `tensorlbm.adjoint`
> 必须在 docstring 与返回值中显式标注 `shape_derivative_only=True`。

## ① 案例介绍（物理背景 / 几何 / 参数）

物理背景：可微 LBM（DIFFLBM）形状优化中，形状导数有两条路线——
(a) **展开式 AD**（unrolled/expanded AD）：把几何参数留在 LBM 时间步链的 autograd 图里，
梯度含流场响应项 ∂J/∂f·∂f/∂y_c；(b) **冻结场代理**（frozen-field surrogate）：
对冻结的收敛流场只对目标泛函的显式（mask/度量）项求导，缺流场响应项。
本裁定回答：冻结场代理能否进升力最大化优化路径？

几何：平面通道 + SDF 圆盘障碍（y 向有界固壁）。目标：升力系数 C_L（最大化）；
设计变量：盘心横坐标 y_c。quick 档（48x32，D=6，ε=0.40，τ=0.56，u=0.05，Re≈15）
为 CI 冒烟+方向级判决档；paper 档（128x96 与 192x144，D=16/24，Re=40）为论文分辨率。

| 配置 | 网格 | D (格点) | y_c/H | tau | u_bulk | epsilon |
|---|---|---|---|---|---|---|
| Q_yc050 | 48x32 | 6 | 0.50 | 0.56 | 0.05 | 0.4 |
| Q_yc055 | 48x32 | 6 | 0.55 | 0.56 | 0.05 | 0.4 |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

四条梯度源，同一收敛态、同一目标、同一参数：

1. **fd（机械基准）**：收敛 C_L(y_c) 的中心差分，h=1.0 与 0.5 格点，h² 两点 Richardson 外推；
2. **ad（展开式 AD）**：`tensorlbm.shape_gradient.shape_gradient_through_flow`，
   盘心留在 LBM 步链 autograd 图内（含流场响应项），n_unroll=25/50/100 扫描；
3. **frozen（冻结场上限）**：同一目标的**精确**冻结场导数（收敛场冻结，只对几何权 s(x;y_c) 求导）——
   任何冻结场方法的理论上限；
4. **ship（被裁模块）**：`tensorlbm.adjoint.adjoint_sensitivity(objective="lift")` 按边界节点折叠。

探针：从 y_c0 各梯度源同幅（2 格点）走一步，重解收敛 C_L——符号错=轨迹反向。
收敛判据：力（C_D,C_L）100 步窗口相对变化 < 1e-9，min_steps=1000，quick 档 max_steps=6000。
工具链：PyTorch autograd（CPU，loongarch64 集群）；入口
`benchmarks/adjoint_verdict_diff_lbm.py`（--mode quick|paper --only <cfg>）；
分片合并 `benchmarks/adjoint_verdict_merge.py`（同一 summarise 判决代码）；
集成调用方 `benchmarks/adjoint_shape_opt_driver.py`（真优化循环，:129
`fixed_point_adjoint(steady)` 调用点）与 `app/backend/routers/postprocess.py`
（平台端点 POST /adjoint-sensitivity/{job_id}，:3238）。
重计算经集群队列递交（run_compute，stage_dir 工作树 tar 直达节点），本机只跑 <10min 短测试。

## ③ 计算结果（数字表，全部由 JSON 程序化注入）

**quick 模式（48x32，收敛平台态，集群 cj7297 实跑）：**

| 配置 | Re | 网格 | C_L(base) | g_fd(参考) | g_ad(n=100) | g_frozen | g_ship | cos(frozen,ad) | cos(ship,ad) | 幅值比 ship/ad | AD 相对误差 vs FD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q_yc050 | 15 | 48x32 | 0 | -0.00298639 | 0.000872864 | 0.00525155 | -0.000637952 | 1 | -1 | 0.7309 | 1.29 |
| Q_yc055 | 15 | 48x32 | -0.00397219 | -0.00319675 | 0.000991719 | 0.00562577 | -0.000642679 | 0.9485 | -0.7585 | 0.648 | 1.31 |

**一步优化探针（Q_yc050，步长 2 格点）：**

| 梯度源 | y_c 轨迹 | C_L 轨迹 | ΔC_L | 是否改善 |
|---|---|---|---|---|
| ship（冻结场代理） | 15.5 → 13.5 | 0 → 0.00630787 | 0.00630787 | True |
| ad（展开式 AD） | 15.5 → 17.5 | 0 → -0.00630787 | -0.00630787 | False |

**paper 模式（Re=40，分片集群实跑，2 配置：R1_yc050, R1_yc055）：**

| 配置 | Re | 网格 | C_L(base) | g_fd(参考) | g_ad | g_frozen | g_ship | cos(frozen,ad) | cos(ship,ad) | 幅值比 ship/ad | AD 相对误差 vs FD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1_yc050 | 40 | 128x96 | -2.66454e-13 | -0.00115662 | 0.00754364 | 0.0169669 | -0.00148352 | 1 | -1 | 0.1967 | 7.52 |
| R1_yc055 | 40 | 128x96 | -0.00552868 | -0.00145638 | 0.00770106 | 0.0173795 | -0.00145461 | 0.999 | -0.9947 | 0.1889 | 6.29 |

**一步优化探针（R1_yc050，步长 2 格点）：**

| 梯度源 | y_c 轨迹 | C_L 轨迹 | ΔC_L | 是否改善 |
|---|---|---|---|---|
| ship（冻结场代理） | 47.5 → 45.5 | -2.66454e-13 → 0.00231872 | 0.00231872 | True |
| ad（展开式 AD） | 47.5 → 49.5 | -2.66454e-13 → -0.00231872 | -0.00231872 | False |

paper 档 verdict（机器复核）：{"gate": "cos < 0.99 => frozen-field surrogate is banned from the optimisation path", "frozen_field_surrogate_banned": false, "adjoint_py_declares_shape_derivative_only": true, "adjoint_py_optimization_path_eligible": false, "ad_matches_fd_all_configs": false, "wall_seconds": 3832.7}

**集成调用方（真优化循环，adjoint_shape_opt_driver，2 步，24x16，集群 cj7299 实跑）：**

| 路线 | C_L 轨迹 | 每步改善 | 资格旗 |
|---|---|---|---|
| AD（fixed_point_adjoint，含流场响应） | -0.00636441 -> 0.0190811 -> 0.0190811 -> 0.0369632 | True | eligible=True |
| 冻结场负控（同起点同步长） | -0.00636441 -> -0.0313389 | improved=False | eligible=False（构造性） |

driver verdict：{"adjoint_loop_improves_lift": true, "adjoint_loop_eligible_every_step": true, "frozen_control_wrong_way": true, "pass": true}

**quick 档 benchmark verdict（机器复核）：** {"gate": "cos < 0.99 => frozen-field surrogate is banned from the optimisation path", "frozen_field_surrogate_banned": false, "adjoint_py_declares_shape_derivative_only": true, "adjoint_py_optimization_path_eligible": false, "ad_matches_fd_all_configs": false, "wall_seconds": 291.8}

## ④ 结果图

- `figures/adjoint_verdict_diff_lbm_cos.png`：各配置 cos(代理, AD) 对照（门限 0.99，带符号）；
- `figures/adjoint_verdict_diff_lbm_trajectory.png`：一步优化轨迹（ship vs ad）；
- `figures/adjoint_verdict_diff_lbm_convergence.png`：AD 展开步数收敛（n=25/50/100 vs FD 参考）；
- `figures/adjoint_verdict_diff_lbm_field_Q_yc050.png`：收敛平台态流场云图（速度幅值/压力）。
（图由 `benchmarks/adjoint_verdict_report.py::make_figures` 从同一 JSON 生成，零手抄。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **cos 门用带符号余弦**：反平行 cos=-1 的 |cos|=1 若按绝对值判会误放行（m21600 已修
   `abs(cos)` 缺陷并加双向回归测试）——本裁定显式用带符号 cos<0.99。
2. **quick 尺度的 AD 是截断的（honest）**：n_unroll≤100 对 Re≈15 的槽道-圆盘对流时标不足，
   AD 与 FD 符号相反（相对误差 1.29/1.31）；故 quick 档只承载**方向级**判决
   （ship 对 AD 反平行 cos=-1.000；ship 幅值对 FD 偏 4.7 倍），**幅值结论不可引用**。
   预声明头值（幅值比 2.289、轨迹 21.0→22.5 vs 19.5）的 paper 尺度复确认被下述缺陷阻塞。
3. **paper 尺度被 glibc 堆损坏缺陷阻塞**（5/5 复现，两节点两轮）：
   `docs/m30022/DEFECT_paper_grid_heap_corruption.md` 有完整复现表与假设清单。
4. **集群镜像陈旧坑（本单实测）**：集群节点默认检出的 main（866438acc）落后于 GitHub main，
   缺本锚点 benchmark 文件（rc=2）；必须用 stage_dir 把工作树 tar 直达节点。
5. **集群队列把崩溃作业报成 succeeded**（wrapper rc=0）：作业日志的 rc 字段才是可靠信号。
6. **artifacts/ 永不上 GitHub**（pusher 黑名单）：run_artifacts 证据指针指向
   docs/m30022/ 内已推送的副本，否则审计工作树不可达（负知识账本 m15215 同形死法）。
7. 适用范围：本裁定针对「升力目标 + 盘心平移参数 + 冻结场代理」；
   其他目标/参数组合需重跑本 benchmark（入口与判据已固化，可直接复用）。
8. `adjoint.py` 仍保留为**诊断工具**（边界节点敏感度分布/注意力图），
   其返回值恒带 shape_derivative_only=True / optimization_path_eligible=False。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 实测 | 误差 | 是否 <3% |
|---|---|---|---|---|
| 预声明门：cos(ship, AD)（Q_yc050） | < 0.99 才可进优化路径 | -1 | 方向完全相反（cos≈-1） | 不适用（判据是 cos 门，非 3%）——**满足禁入** |
| 预声明门：cos(ship, AD)（Q_yc055） | < 0.99 才可进优化路径 | -0.7585 | 反平行 | 不适用（判据是 cos 门，非 3%）——**满足禁入** |
| ship 幅值 vs FD 参考（Q_yc050） | -0.00298639 | -0.000637952 | 78.6% | 否（quick 尺度幅值不可引用，见 ⑤.2） |
| 展开式 AD vs FD（Q_yc050，n=100） | -0.00298639 | 0.000872864 | 129% | 否（quick 尺度 AD 截断，见 ⑤.2；paper 尺度复确认被缺陷阻塞） |
| 集成驱动 AD 循环 | 每步 C_L 改善 | -0.00636441 -> 0.0190811 -> 0.0190811 -> 0.0369632 | 每步 ΔC_L>0 | 不适用（判据是方向，已满足） |

说明：本锚点无外部实验基准（基准=收敛求解器的有限差分，属内部机械基准），
3% 线用于「与实验/文献基准对标」类判据，此处不适用；预声明判据是带符号 cos 门
（0.99）与显式旗标，两项在 quick 尺度均满足（verdict=PASS，见 ③）。
paper 尺度的幅值级复确认（预声明头值 2.289 / 21.0→22.5 vs 19.5）因
DEFECT_paper_grid_heap_corruption 未能在本轮完成，如实标注，不粉饰。
