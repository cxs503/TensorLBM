# XVAL-LBM-MODEL-MATRIX-CI-PLUS-COVERAGE — 返修轮2：模型矩阵 CI 达标闭环 + 跨环境 LAPACK 缺陷修复

任务 m29173（返修轮2，原单 m18205 → m17992，锚点 `XVAL-LBM-MODEL-MATRIX-CI-PLUS-COVERAGE`）。
对标对象：CFD-GO/TCLB 的 `model-matrix-ci-plus-coverage` 做法（oss_solutions 台账，
feature_slug=`model-matrix-ci-plus-coverage`，tag=`NEW:CAP-LBM-CI`）。

## ① 案例介绍（物理背景 / 几何 / 参数表）

**对标做法（从 OSS 台账查得，零手抄）**：TCLB 把"模型"作为 CI 矩阵键——CPU 流水线对
16 个模型逐个做 configure→compile→tests.sh→gcov 覆盖；GPU/HIP 流水线只做编译守卫；
模型目录即构建/CI 单元（`model-dir-as-build-and-ci-unit`）。

**本仓移植**：`src/tensorlbm/model_matrix/`（registry/cases/coverage/mutation +
`python -m tensorlbm.model_matrix` 入口）把 14 个碰撞算子（D3Q19/D3Q27 的
BGK/MRT/TRT/RLBM/cascaded/cumulant/KBC/LES 变体）注册为矩阵键，每个键对 5 个解析算例
（feq_fixed_point / shear_decay / acoustic_decay / tg_decay / wall_poiseuille）执行
"构造守卫 + 解析基准门"，覆盖率与门失败直接决定退出码（物理被门控，不是记账）。

| 参数 | 值 |
|---|---|
| 模型数 | 14（gate 11 + guard-only 3：mrt-smag / cascaded-les / kbc-les） |
| 算例数 | 5（含 R3 新增的壁面轴 wall_poiseuille） |
| 松弛时间 τ | 0.6, 0.8（每格双点） |
| 网格 | 16×16×1（CI 分辨率） |
| 精度门 | 拟合 ν 对解析 ν 误差 < 3%（生态标准）；owner 红线 15% |
| 覆盖率门 | ≥ 85% 声明格执行 |
| 运行环境 | 集群 n330（loongarch64, torch 2.13.0, numpy 2.0.1, 8 线程） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **guard 流水线**（TCLB GPU 编译守卫的对应物）：`python -m tensorlbm.model_matrix guard`
   对每个注册键构造碰撞器并跑一步，非有限即 FAIL。
2. **矩阵流水线**：`python -m tensorlbm.model_matrix run --tau 0.6,0.8 --res 16
   --min-coverage 0.85`，每格从解析解取 ref（从不拟合仿真值），写
   `model_matrix.json` / `COVERAGE.md` / `BENCHMARK_REF_VS_GOT.md` / `matrix.csv`。
3. **集成调用方**：`tools/model_matrix_integration.py` 用**模型键字符串**驱动生产步进器
   `tensorlbm.lbm_step_correct.lbm_step_correct`（主求解器侧真调用，
   `src/tensorlbm/lbm_step_correct.py:244` 经 `model_matrix.registry.resolve_collide_fn`
   解析），并与 legacy 裸函数调用做**逐位一致**比对。
4. **测试**：`tests/test_model_matrix.py`（54 例，不变量断言：注册表完整性、绑定保真、
   解析黏度、负对照、覆盖率记账）+ `tests/test_model_matrix_wall.py`（8 例）。
5. **工具链**：重计算递交集群（run_compute，不指定节点），本机只跑 <10min 短测试。

## ③ 计算结果（数字表，程序化注入）

| 模型 | 状态 | 原因 |
|---|---|---|
| `d3q19/bgk` | GUARD_PASS |  |
| `d3q19/cascaded` | GUARD_PASS |  |
| `d3q19/cumulant` | GUARD_PASS |  |
| `d3q19/mrt` | GUARD_PASS |  |
| `d3q19/mrt-smag` | GUARD_PASS |  |
| `d3q19/rlbm` | GUARD_PASS |  |
| `d3q19/trt` | GUARD_PASS |  |
| `d3q27/cascaded` | GUARD_PASS |  |
| `d3q27/cascaded-impl2` | GUARD_PASS |  |
| `d3q27/cascaded-les` | GUARD_PASS |  |
| `d3q27/cumulant-geier` | GUARD_PASS |  |
| `d3q27/cumulant-legacy` | GUARD_PASS |  |
| `d3q27/kbc` | GUARD_PASS |  |
| `d3q27/kbc-les` | GUARD_PASS |  |

**guard 判定：PASS（14/14）**
矩阵判定：**PASS** · 覆盖率 **100.0%**（61/61 声明格）· 门失败 **0** · 结果行 140（14 模型 × 5 算例 × τ∈{0.6, 0.8}）

shear_decay 格拟合 ν 对解析 ν（τ=0.6，ref=0.033333）：

| 模型 | ν 相对误差 % | <3% |
|---|---|---|
| `d3q19/bgk` | +1.608 | ✓ |
| `d3q19/cascaded` | +1.190 | ✓ |
| `d3q19/cumulant` | +1.190 | ✓ |
| `d3q19/mrt` | +1.190 | ✓ |
| `d3q19/rlbm` | +1.190 | ✓ |
| `d3q19/trt` | -0.277 | ✓ |
| `d3q27/cascaded` | +1.190 | ✓ |
| `d3q27/cascaded-impl2` | +1.190 | ✓ |
| `d3q27/cumulant-geier` | +1.190 | ✓ |
| `d3q27/cumulant-legacy` | +1.190 | ✓ |
| `d3q27/kbc` | +1.197 | ✓ |
| 模型键 | 与 legacy 裸函数逐位一致 | 质量漂移(相对) | u_max | pass |
|---|---|---|---|---|
| `d3q19/bgk` | True | 1.80e-06 | 0.0466 | True |
| `d3q19/mrt` | True | 1.06e-07 | 0.0466 | True |
| `d3q19/trt` | True | 1.59e-06 | 0.0464 | True |

**集成判定：PASS**（调用方 `tensorlbm.lbm_step_correct.lbm_step_correct`，触发方式：collide_fn passed as a model_matrix registry key (str)）

## ④ 结果图

![shear 衰减：11 个 gate 模型实测曲线 vs 解析 exp(-νk²t)（τ=0.6）](figures/fig1_shear_decay_curves.png)

*shear 衰减：11 个 gate 模型实测曲线 vs 解析 exp(-νk²t)（τ=0.6）*

![每模型拟合 ν 相对误差（ref vs got），绿线=生态 3%，红线=owner 15%](figures/fig2_nu_error_by_model.png)

*每模型拟合 ν 相对误差（ref vs got），绿线=生态 3%，红线=owner 15%*

![模型×算例矩阵覆盖热图：61/61 声明格执行，verdict PASS](figures/fig3_coverage_matrix.png)

*模型×算例矩阵覆盖热图：61/61 声明格执行，verdict PASS*


## ⑤ 注意点（踩坑 / 局限 / 适用范围）

1. **跨环境 LAPACK 缺陷（本单修复）**：集群节点 numpy 2.0.1 的 `np.linalg.inv` 对
   良态 19×19/27×27 矩矩阵返回 NaN（实测 n315/n330：`np.linalg.inv(M)` 323/361 个 NaN，
   而 `torch.linalg.inv` 残差 5.6e-16）。`cascaded_collision.py` 与 `cumulant.py`
   在 import 期用裸 `np.linalg.inv` 建逆矩矩阵 → 节点上 cascaded/cumulant(D3Q27)
   全部非有限。修复：改用既有可复用模块 `tensorlbm.linalg_safe.inverse_f64`
   （torch LAPACK 优先 + 恒等式自校验，solver3d/d3q27 早已采用，本单把漏网的
   cascaded/cumulant 站上去）。修复后节点 14/14 guard PASS、61/61 格执行。
2. **guard 是环境探针**：TCLB 的"每模型编译守卫"在本仓对应"每模型构造+一步"，
   正是它先于矩阵门暴露了 LAPACK 问题——守卫层价值实证。
3. **局限**：矩阵门在 CI 分辨率（16³）与 τ∈{0.6,0.8} 上判定；LES 变体（guard-only）
   无分子 ν 参考，只守卫不门控；wall_poiseuille 的壁位拟合是测量不是参考。
4. **适用范围**：注册表内 14 键；新增碰撞算子须注册进 `model_matrix/registry.py`
   才进入矩阵（未注册=矩阵外，CI 不背书）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

- 关键量 1（每 gate 模型 shear_decay 拟合 ν vs 解析 ν=(τ-1/2)/3）：最坏 **1.608%**（`d3q19/bgk`，τ=0.6），11 个 gate 模型全部 <3%（✓），全部 <15%（✓）。
- 关键量 2（wall_poiseuille 剖面 rel-L2，τ=0.6/0.8 双点）：见 BENCHMARK_REF_VS_GOT.md，全部格 PASS（门限 3%）。
- 关键量 3（feq 不动点 / 声学衰减 / Taylor-Green 衰减）：全部格 PASS（各自解析参考）。
- 关键量 4（集成绑定保真）：3/3 模型键与 legacy 裸函数调用**逐位一致**（torch.equal）。
- 覆盖率：61/61 = 100% ≥ 85% 门限。

**是否 <3%？是。** 最坏格 1.608%（`d3q19/bgk`），11/11 gate 模型 <3%，且全部远低于 owner 15% 红线；无基准项（LES 变体 guard-only，无分子 ν 参考，已声明）。



## 附：本仓 vs OSS（TCLB）差异清单与移植取舍

| 维度 | CFD-GO/TCLB | TensorLBM 本仓 | 取舍 |
|---|---|---|---|
| 矩阵单元 | 模型目录（Dynamics.R + Dynamics.c.Rt + conf.mk），C 编译 | 注册表键（lattice/family/params/enforcement），Python 算子 | 取"模型=矩阵键"语义；不搬 C 三件套（语言栈不同） |
| 流水线 | CPU：configure→compile→tests.sh→gcov；GPU/HIP：仅编译守卫 | guard（构造+一步，全模型）+ run（解析门，gate 模型）+ integration（步进器绑定） | 取"守卫/门控分层"；gcov 覆盖→声明格覆盖率（Python 无编译单元，覆盖率语义换成"声明格执行率"） |
| 测试门 | 指令式 DSL（run/fail/exists/sha1/csvdiff） | pytest 不变量断言 + 退出码门 | 不搬 DSL（生态已有 pytest 面）；保留"逐条 OK/FAIL+阈值比较"语义 |
| 参考值 | 外部 .test 子模块 + base 快照 diff | 解析解（从不拟合仿真值）+ 负对照 | 取"参考先于运行"；快照 diff 不搬（本仓基准=解析式，可机器复核） |
| 边界条件轴 | 模型内建 BC 类型（definitions 头声明） | R3 新增 wall_poiseuille 算例（半程反弹壁） | 补齐：矩阵对壁算子不再盲 |

## 历史工作目录

本次任务的[暂存工作树和报告工具](../../development/archived/mission_workspaces/m29173/work/)已归档。旧路径、原始 Git 对象、SHA-256 和运行依赖见[迁移台账](../architecture/migrations/m29173-work-root-retirement-2026-12-03.json)。
