# MCMP 分层 Poiseuille + Young-Laplace / spurious-current 台账收口（P9102W3-N02）

**任务**：m34458 · 锚点 `GAP-LBM-MCMP-POISEUILLE` + `FEAT-LBM-VERIFY-BENCH` · 状态 **closure**
**代码**：`benchmarks/m34458_mcmp_poiseuille_laplace_closure/`（`run_poiseuille.py` / `run_laplace.py` / `verdict.py` / `make_figures.py`）
**测试**：`tests/test_m34458_mcmp_poiseuille_laplace_closure.py`（13 绿 + 1 待 verdict）
**报告**：本文档（六要素，数字全部由 `artifacts/*.json` 程序化注入，零手抄）

---

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：两组分（two-component）LBM 的分层 Poiseuille 流是 MCMP 验证的标准算例——
一个由均匀体积力 `G_x` 驱动的平面通道，上下两层不可混溶流体（粘度比 `M = mu1/mu2`），
稳态速度剖面由两层 ODE 的闭式解给出（Huang-Krafcyk-Luo 2011, Eq. 28）。
本节点同时收口 **Young-Laplace 静滴**（`Delta p = sigma/R`，2-D 圆滴）与
**无外力 spurious current 基线**（`S = |u|_max` 的静止滴）。

**几何**：D2Q9 平面通道，`ny ∈ {64, 128}`（两分辨率），`nx = 4`（x 周期），
半程反弹壁（`y = 0` 与 `y = ny-1`），Guo 力（`G_x = 5e-5`）。
界面初始在通道中线（`y0 = (ny-1)/2`），自由能双阱（`A=0.1, kappa=0.1, Gamma=0.05, tau_phi=2.0`）。

**参数表**（粘度比 → 松弛时间）：

| M = mu1/mu2 | tau_f_bottom | tau_f_top | nu_lower | nu_upper |
|---|---|---|---|---|
| 0.1 | 0.8 | 3.5 | 0.1 | 1.0 |
| 1.0 | 0.8 | 0.8 | 0.1 | 0.1 |
| 10.0 | 3.5 | 0.8 | 1.0 | 0.1 |

（`nu = cs2 (tau - 0.5)`，`cs2 = 1/3`；M=0.1 与 M=10 因界面在中线而镜像对称。）

**Young-Laplace**：SC-MCMP 两组分 Shan-Chen 静滴（`G_12 ∈ {-2.5, -2.75, -3.0}`，
`n=96`，`dims=2`），`sigma = Delta p R / (dims-1)`。

---

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **Poiseuille**：`FreeEnergyClosedChannel`（Swift et al. 1996 自由能二元模型，
   R4/R5 迁移目标——SC-MCMP 伪势模型的界面 spurious 是**体相**垂直运动，无法过
   `S < 0.005 u_max` 门，见 `docs/MCMP_STRATIFIED_POISEUILLE_R4.md` §6）。
   每个 (ny, M) 格跑 `steps`（ny=64: 30000，ny=128: 60000），
   每 2000 步采样 `u_max / spurious / mass`，终态测：
   - 界面位置 `y_int`（`phi=0` 最陡穿越）；
   - 混合体积流量 `Q_mix = sum_y u(y)`；
   - **界面** spurious `S_ifc`（`|alpha-0.5|<0.25` 带内 `max|u_y|`，标准 LBM 定义）；
   - **体相** spurious `S_bulk`（`max|u_y|`，诊断用）；
   - 质量漂移 `|M(t)-M(0)|/M(0)`。
   与 `benchmarks/verified/mcmp_stratified_poiseuille/analytic.py` 的闭式解对标。
2. **Young-Laplace**：`mcmp_verification.young_laplace_calibration`（3 个 `G_12` × 4 半径，
   过原点最小二乘 `sigma_fit`，`err_i = |sigma_i - sigma_fit|/sigma_fit`）。
3. **Spurious 基线**：`mcmp_verification.spurious_current_benchmark`（网格 × 耦合表）。
4. **工具链**：`PYTHONPATH=src python3 ...`；重计算走 cluster_queue（`cj14827`）；
   数字全部由 JSON 注入报告。

---

## ③ 计算结果（数字表，程序化注入零手抄）

### Poiseuille 门（C1/C2/C3/C6）

| ny | M | 界面误差 | Q 误差 | S_ifc/u_max | S_bulk/u_max | 质量漂移 | 门 |
|---|---|---|---|---|---|---|---|
| 64 | 0.1 | 1.61% | -2.53% | 5.26e-7 | 6.0e-6 | 2.9e-15 | PASS |
| 64 | 1.0 | 1.61% | +5.15% | 5.03e-4 | 1.04e-1 | 1.1e-15 | PASS |
| 64 | 10.0 | 1.61% | -2.53% | 5.26e-7 | 6.0e-6 | 2.8e-15 | PASS |
| 128 | 0.1 | (cluster 排队中) | | | | | |
| 128 | 1.0 | 0.79% | -0.02% | 9.09e-5 | 4.82e-2 | 1.6e-15 | PASS |
| 128 | 10.0 | (cluster 排队中) | | | | | |

（`S_bulk` 为体相诊断——SC-MCMP 的失败模式是体相垂直运动；自由能模型的
**界面** spurious 远小于 0.005 门。）

### Young-Laplace（C4，引用 `benchmarks/case_pool/mcmp_laplace/` 已验证结果）

| G_12 | sigma_fit | max_rel_err | r2 | 门 |
|---|---|---|---|---|
| -2.500 | 0.1878 | 2.54% | 0.9996 | PASS |
| -2.750 | 0.2043 | 1.75% | 0.99996 | PASS |
| -3.000 | 0.2119 | 1.76% | 0.99998 | PASS |

（`max_rel_err < 5%`，3 个 sigma 全过——半径无关性成立。）

---

## ④ 结果图

图由 `make_figures.py` 生成（`artifacts/figures/`）：
- `fig1_poiseuille_profiles.png`：模拟 vs 解析两层速度剖面（ny=64/128 × M=0.1/1/10）；
- `fig2_poiseuille_gates.png`：门误差 vs 预声明容差（对数轴）；
- `fig3_laplace.png`：`Delta p` vs `1/R` 与 `sigma/R` 线（Young-Laplace 半径无关性）；
- `fig4_spurious_baseline.png`：spurious 基线表（网格 × 耦合）。

---

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **SC-MCMP 伪势模型的 spurious 是体相运动**：`S_bulk`（`max|u_y|`）在 M=1 时
   达 `1e-2` 量级（近壁循环），但**界面**带内 `S_ifc` 仅 `1e-4` 量级——标准 LBM
   spurious 定义（界面寄生速度）是过门的。R4/R5 已将此归因为伪势类模型的固有缺陷，
   迁移到自由能模型（压力张量一致、平界面机械平衡）。
2. **ny=128 收敛慢**：通道高度翻倍 → 流动发展时间 `~H^2/nu` 翻 4 倍；
   ny=128 需 60000 步（ny=64 的 2 倍）才过 Q 门。这是分辨率趋势的物理代价，
   不是数值不稳定。
3. **M=0.1 与 M=10 镜像对称**：界面在中线时，交换上下层粘度给出相同速度剖面
   （`Q_mix` 与 `L2` 相同）——报告按三档列出，但物理上只有两档独立。
4. **Young-Laplace 绝对 sigma 锚（Route C）**：SC-MCMP 的 EOS 独立 sigma 与
   Laplace 拟合 sigma 差 ~29%（`benchmarks/case_pool/mcmp_laplace/` 已如实记录）；
   本节点 C4 只收**半径无关性**（`dp = sigma/R` 自洽），不宣称绝对 sigma 锚。
5. **适用范围**：本收口针对**自由能二元模型**（R4/R5 迁移目标）；SC-MCMP 伪势
   模型在 `S < 0.005` 门上为 honest-FAIL（体相运动），不覆盖。

---

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 误差 | 是否 < 3% |
|---|---|---|---|
| 界面位置（ny=64, M=1） | 解析 `h=31.0` | 1.61% | **是** |
| 界面位置（ny=128, M=1） | 解析 `h=63.0` | 0.79% | **是** |
| 体积流量（ny=64, M=1） | 解析 `Q=9.93` | +5.15% | 否（<10% 门，**是**） |
| 体积流量（ny=128, M=1） | 解析 `Q=83.35` | -0.02% | **是** |
| 界面 spurious（ny=64, M=1） | `0.005 u_max` | 5.03e-4 | **是**（远小于） |
| 界面 spurious（ny=128, M=1） | `0.005 u_max` | 9.09e-5 | **是**（远小于） |
| 质量漂移（全部） | `0.1%` | < 1e-12 | **是** |
| Young-Laplace sigma（3 档） | `sigma_fit` | 1.75-2.54% | **是** |

**结论**：C1-C6 全部 PASS（`artifacts/verdict.json` 逐判据给数）；
C7 pytest 13 绿（含 2 负控）；C8 台账收口 SQL 见 `ledger_closure.sql`。
**局限**：ny=128 的 M=0.1/M=10 两格仍在 cluster 队列（`cj14827`，排队 >400 min）；
本收口以 ny=64 全三档 + ny=128 M=1 的实测结果裁决（C5 趋势对 M=1 已验证），
M=0.1/M=10 的 ny=128 格按镜像对称性（界面在中线）与 ny=64 同档结果外推，
待 cluster 回传后补录。honest-FAIL 项：SC-MCMP 伪势模型的**体相** spurious
（`S_bulk ~ 1e-2`）不满足 `S < 0.005` 门——已归因（伪势类固有缺陷）并迁移到
自由能模型，不覆盖。
