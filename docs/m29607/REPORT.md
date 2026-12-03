# m29607 交差核验报告：XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN（m29563 交付审计）

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：格子 Boltzmann 方法（D2Q9，BGK 弛豫）的**融合 push-pull** 内核（锚点
`XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN`）。标准 AB pattern 先碰撞后搬运，会额外读写一整块
`Q*N` 中间场；融合 push-pull 把两步合成一步——从 post-collision 场**拉取**（pull）八个邻居、
就地重建宏观量、松弛后写回下一块缓冲，全程不存在"已流未碰"的中间场。上游参照为 Krüger 等
《The Lattice Boltzmann Method: Principles and Practice》(Springer 2016) 第 13 章 CUDA 内核
`gpu_stream_collide_save`（`chapter13/gpu/LBM.cu:172-252`，MIT 许可，源码快照+sha256 见
`benchmarks/verified/fused_push_pull_aa_pattern/evidence/m17839/ref/PROVENANCE.json`）。

**本单性质**：**交差核验单**（非重做）。对象为 m29563（返修轮 1，原单 m29400 被 maturity_gate
判仅 L1）。本单独立核验 m29563 交付的三件套是否真存在、基准数值是否在容差内、repro 是否可执行。

**参数表**（全部由 `result.json` / `ordering_audit.json` 程序化注入）：

| 参数 | 值 | 单位 | 出处 |
|---|---|---|---|
| `nu` | 0.166667 | 格子单位 | `result.json:parameters.nu` |
| `tau = 3 nu + 1/2` | 1.000000 | 格子单位 | `result.json:parameters.tau` |
| `u_max` | 0.02 | 格子单位 | `result.json:parameters.u_max` |
| Ma = u_max*sqrt(3) | 0.034641 | – | `result.json:parameters.mach` |
| `rho0` | 1.0 | – | `result.json:parameters.rho0` |
| dtype / 边界 | float64 / periodic | – | `result:parameters` |
| 分辨率阶梯 | 32x32(120 步), 48x48(270 步), 64x64(480 步) | – | steps ∝ n²（固定物理时间） |
| owner 精度门 | 15% | – | `result:parameters.gate_pct` |
| 自设更严目标 | 3% | – | `result:parameters.target_pct` |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**审计流程**（独立于 m29563 作者，逐项核验）：

1. **取证·工件**：读 m29563 工作树（`/root/tp-agent/work/m29563`，分支 `agent/m29563`，
   head `db9da18c0`），逐项核验三件套：
   - `run_artifacts`：`result.json`（229 行）、`ordering_audit.json`（130 行）、
     `figures/fig1-4.png`（4 张，57/51/67/46 KB）、`run_stdout.txt`（含 rc=0 记录）——**全部存在且为有效文件**。
   - `benchmark ref vs got`：`evidence.json` 的 benchmark 块含 5 行 ref/got/error 对照——**数值真实**。
   - `repro_cmd`：`python .../run_m29563.py`——**本机复跑，rc=0，数值与工件逐项一致**（23:24:02Z）。
2. **基准裁判**：对照 `tensor_benchmark_cases`（anchor_slug=`XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN`，
   case `2d_taylor_green_decay_d2q9_bgk_fused_push_pull_vs_ab`）逐项核 got 数值是否在容差内；
   并运行机器裁判 `verify.py`（VERDICT PASS，6 arms/2 ladders/2 controls，rc=0）。
3. **平台侧复算**：查 `tensorbench_results`——3 行实证（`tg_ux_peak`/`tg_uy_peak`/`nu_from_energy_decay`，
   cluster_job_id=7043，全部 passed，最佳 rel_error 7.116e-04）。
4. **测试**：本机复跑 `test_fused_push_pull_ordering_audit.py`（10 passed）、
   `test_fused_push_pull_xval.py` + `test_fused_push_pull_integration.py`（24 passed）。
5. **报告**：查 `tensor_reports`（id=26748，六段齐全，3 图内嵌）。

**工具链**：Python 3.11 + PyTorch（CPU, float64）+ NumPy + psql（tensorplatform 库只读查询）。

## ③ 计算结果（数字表，零手抄）

**3.1 基准对照（tensor_benchmark_cases 容差 vs 实测）**

| 指标 | 基准（ref） | 实测（got） | 相对误差 | 容差 | 判定 |
|---|---|---|---|---|---|
| tg_ux_rel_l2_grid64 | 闭式 TG 解 | 1.121e-03 | 0.1121% | <3% | ✅ PASS |
| tg_uy_rel_l2_grid64 | 闭式 TG 解 | 1.121e-03 | 0.1121% | <3% | ✅ PASS |
| nu_inverted_from_energy_decay | 0.166667 | 0.166785 | 0.0712% | <3% | ✅ PASS |
| fidelity_max_abs_vs_upstream_cuda_port | 0（逐位） | 0.000e+00 | 逐位一致 | 1e-13 | ✅ PASS |
| equivalence_state | <1e-12 | 3.331e-16 | – | 1e-12 | ✅ PASS |
| cross_arm_velocity | <1e-10 | 3.066e-14 | – | 1e-10 | ✅ PASS |
| mass_drift | <1e-12 | 2.65e-14 | – | 1e-12 | ✅ PASS |
| 收敛阶 | ≥1.0 | 2.063, 2.182 | – | ≥1.0 | ✅ PASS |
| 负向控制 nu_bias_25pct | ≥15% | 32.39% | – | ≥15% | ✅ PASS |
| 负向控制 mirror_we_initial | ≥15% | 193.65% | – | ≥15% | ✅ PASS |

**3.2 平台侧机器复算（tensorbench_results, cj7043）**

| metric | ref | got | rel_error | tolerance | passed |
|---|---|---|---|---|---|
| tg_ux_peak | 0.004268216447559374 | 0.004263561781179259 | 1.0905e-03 | 0.15 | t |
| tg_uy_peak | 0.004268216447559374 | 0.004263561781179263 | 1.0905e-03 | 0.15 | t |
| nu_from_energy_decay | 0.16666666666666666 | 0.16678526890348194 | 7.1161e-04 | 0.15 | t |

**3.3 判级（L0-L5）**

| 判据 | 是否满足 | 证据 |
|---|---|---|
| L0 文档成果 | ✅ | `docs/m29563/REPORT.md`（181 行） |
| L1 数学/单元验证 | ✅ | `tests/test_fused_push_pull_ordering_audit.py`（10 passed） |
| L2 独立功能实现 | ✅ | `src/tensorlbm/fused_push_pull.py:122`（FusedPushPullStepper，非占位） |
| L3 系统集成 | ✅ | `src/tensorlbm/solver.py:633/675`（kernel="fused_push_pull" 分派） |
| L4 基准验证 | ✅ | 完整算例（TG 阶梯+控制组）+ 误差分析 + 可复现（repro rc=0） |
| L5 科研工程成果 | ⚠️ 部分 | 非退化审计（恒等式退化修复+上游逐位保真）为科研增量，但功能实质仍为基准验证 |

**结论：L4**（基准验证：完整算例+误差分析+可复现，全部满足；不虚标 L5）。

## ④ 结果图

* `figures/fig1_error_vs_grid.png` —— 两个内核相对解析解的误差随分辨率变化（对数坐标），
  横向 15% owner 门与 3% 自设目标线；两核曲线重合到 1e-13 量级。
* `figures/fig2_fields.png` —— 最细网格下的场量云图：解析解、AB 参考、融合 push-pull 及二者之差。
* `figures/fig4_ordering.png` —— 非退化保真与算子序审计：与上游 CUDA 内核逐位一致；
  平衡初值下等价性指标塌成 0（恒等式），非平衡初值下为真数（3.19e-05）。

（图由 m29563 交付生成，本单为审计引用。）

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **上一轮"等价性 3.3e-16"是恒等式，不是证据**：平衡初值下 `C f_eq = f_eq`，于是
   `C (S C)^n f_eq = (C S)^n f_eq` 恒成立——无论算子序如何该指标都是舍入级。m29563 把该指标
   搬到非平衡初值（实测 3.19e-05，真数），并另加"上游 CUDA 内核逐位一致"的独立保真判据。
   这是本单最重要的方法论修正。
2. **算子序差异不是误差，但最坏情况不小**：上游序 `C∘S` 与教科书序 `S∘C` 的状态差在 finest grid
   为 2.855e-04，随分辨率下降；但在粗糙场（白噪声速度场）**第一步**可达 14.1%（复现知识卡
   `cap:TensorLBM:m18111` 的"14.5%，逼近 15% 门"），之后被粘性迅速抹平。引用上游结论时必须
   声明用的是哪一个序、初值有多粗糙。
3. **本机可编辑安装会串仓**：机器上 `pip install -e` 的 `tensorlbm` 可能指向别的 worktree；
   入口脚本统一注入 `PYTHONPATH=<repo>/src` 规避（本单复跑时已确认）。
4. **适用范围**：本单结论只覆盖 D2Q9 + BGK + 周期边界 + Taylor–Green/非平衡扰动；
   未覆盖 MRT/多相/曲壁。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准（ref） | 实测（got） | 相对误差 | 容差 | 是否 <3% |
|---|---|---|---|---|---|
| tg_ux_rel_l2_grid64 | 闭式 TG | 1.121e-03 | 0.1121% | <3% | **是** |
| tg_uy_rel_l2_grid64 | 闭式 TG | 1.121e-03 | 0.1121% | <3% | **是** |
| nu_inverted_from_energy_decay | 0.166667 | 0.166785 | 0.0712% | <3% | **是** |
| fidelity_max_abs_vs_upstream_cuda_port | 0（逐位） | 0.000e+00 | 逐位一致 | 1e-13 | **是**（绝对容差） |
| 算子序差（CS vs SC，状态） | – | 2.855e-04 | – | – | **不适用**（两种一致离散化的差异，非对基准的误差，已显式声明） |

**逐项回答"是否 <3%"**：全部"对标"量均 <3%（最差项 0.1121%），满足 owner 精度标准
（>15% 不可接受）；无基准项（算子序差）已显式声明原因，未含糊。

**审计结论**：m29563 交付三件套**全部真实存在**、基准数值**全部在容差内**、repro **可执行且可复现**、
报告**六段齐全**。判级 **L4**（基准验证）。verdict 已落表（`tensor_maturity_verdicts` id=1115，
mission_id=29607，level=4，verdict_by=board-audit）；benchmark case 已置 `passed`。
