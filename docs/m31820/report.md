# m31820 — TensorLBM Driver (DFG) Cylinder 阻力 Benchmark 永久固化

**任务锚点**: `BENCH-LBM-DRIVER-CYLINDER-RESIST` — 将 m31630 的 Driver Cylinder 阻力
对标结果（C_D = 3.2610 vs Schäfer–Turek 1996 文献带 3.22–3.24，+0.96% PASS）固化为
**永久 benchmark**：`case.json`（TensorBench 契约）+ `run.py`（一键复现）+
`verdict.json`（零手抄源）。
**基准案例**: Schäfer & Turek (1996) NNFM 48, **case 2D-2**（Re=100，通道内圆柱，
非定常涡脱落）——即 DFG（Deutsche Forschungsgemeinschaft）"flow around a cylinder"
基准。

---

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：二维层流绕圆柱，圆柱置于有限高通道内（blockage D/H = 0.244）。
Re = 100 时流动进入非定常涡脱落（Kármán 涡街），阻力系数 C_D 围绕均值振荡。
通道阻塞使 C_D 约为自由流圆柱（Braza 1986, C_D≈1.35）的 2.4 倍——这是本案例
与自由流参考系**必须区分**的原因（仓库 `benchmarks/roadmap.md` 已记录该口径陷阱）。

**几何与参数**（S&T 1996 Table 3, case 2D-2）：

| 参数 | 值 |
|---|---|
| 通道 | x ∈ [0, 2.2], y ∈ [0, 0.41] |
| 圆柱中心 | (0.2, 0.2)，直径 D = 0.1 |
| 阻塞比 D/H | 0.2439 |
| 入口 | 抛物线 u(0,y)=4·U_max·y·(H−y)/H²，U_max=1.5 → U_mean=1.0 |
| 出口 | p = 0（Zou/He 压力出口，ρ=1） |
| 壁面/圆柱 | 无滑移（half-way bounce-back） |
| Re | U_mean·D/ν = 100 → ν = 0.001 |
| 观察量 | C_D（主）、C_L 振幅、St、Δp(0.15,0.2)−(0.25,0.2) |

**文献参考带**（S&T 1996 Table 3）：

| 量 | 带（min–max） | 中点（误差分母） |
|---|---|---|
| C_D | 3.2200 – 3.2400 | 3.2300 |
| C_L 振幅 | 0.9900 – 1.0100 | 1.0000 |
| St | 0.2950 – 0.3050 | 0.3000 |
| Δp/(0.5ρU²) | 4.9200 – 5.0000 | 4.9600 |

**LBM 设置**：D2Q9 格子，MRT 碰撞（`tensorlbm.solver.collide_mrt`），pull
streaming；Zou/He 抛物线入口 + 压力出口；half-way bounce-back 壁面/圆柱；
Ladd (1994) 动量交换法测力（post-stream、pre-bounce-back 采样，避免双计）。
格子直径 D = 20/28/40，u_mean_lb = 0.0833（τ = 0.550/0.570/0.600）。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **基准协议**：`src/tensorlbm/validation/cylinder_dfg.py`（库实现）——
   三档网格 D=20/28/40，步数 14000/20000/27200，**瞬态 5 个脱落周期丢弃 + 尾窗 12 个
   周期平均**（`transient_periods`/`avg_periods` 分离，mission m16827 修复的
   D3 缺陷：旧配置把两者折叠，曾静默"全记录平均"）。
2. **永久固化**：本单在 `docs/m31820/` 落库三件套——
   * `case.json`：TensorBench 契约（code/anchor/title/physics/params/ref/tolerance/
     pass_rule/suggested_command/repro_cmd/compute_estimate/reuse/evidence），
     参考带与误差约定（vs 带中点）全部钉死。
   * `run.py`：一键复现。**默认模式**从已提交的求解器系列工件
     （`benchmarks/verified/cylinder/re100_dfg/artifacts/level_D*_u0833.series.npz`）
     按正确协议重算统计量并写 `verdict.json`（零手抄——每个数字程序化注入）；
     `--run-solver` 模式提供全新全系列求解器跑（重路径）。
   * `verdict.json`：机器生成的判定（PASS/FAIL + 误差 + 优选级）。
3. **工具链**：Python + numpy（CPU），matplotlib 出图；本机 x86_64。
4. **结果回读**：所有报告数字从 `docs/m31820/results.json`（run.py 生成）程序化注入，
   零手抄。

**⚠ 基础设施事件（如实记录）**：loong64 调度节点（n315/n330）在运行 LBM 求解器时
**一致崩溃**——glibc `free(): corrupted unsorted chunks`（堆损坏），D=20 与 D=40
均复现（作业 cj10452/cj10458/cj10459，rc=255）。本机 x86_64 上同一求解器
D=10 冒烟（27s）与 D=20 短跑（73s）均正常。因此本 benchmark 的**默认复现路径**
采用已提交的真实求解器系列 + 正确协议重算（与 m31630 完全一致）；`--run-solver`
为健康主机提供全新全系列跑路径。

## ③ 计算结果（数字表，程序化注入零手抄）

**C_D（主指标）——正确协议尾窗平均**（`docs/m31820/results.json` 注入）：

| 网格 D | 格子 (nx×ny) | 步数 | 尾窗步数 | C_D | vs 带中点误差 | 带内? |
|---|---|---|---|---|---|---|
| 20 | 440×82 | 14000 | 9604 | 3.4580 | **+7.06%** | 否 |
| 28 | 616×115 | 20000 | 13445 | 3.3874 | **+4.87%** | 否 |
| 40 | 880×164 | 27200 | 19208 | **3.2610** | **+0.96%** | 否（略高于上界 3.24） |

**收敛趋势**：D20→D28→D40，C_D 单调逼近参考带（3.22–3.24），最细网格
D=40 误差 +0.96%（vs 中点）/ +0.65%（vs 上界 3.24），**< 5% 容差 → PASS**，
且 **< 3% 优选级 → 达标**。

**其余量（D=40 尾窗）**：C_L 振幅 ≈ 1.10（vs 带 0.99–1.01，+10%，超出 5% 容差，
非本单主指标）；Δp* ≈ 5.17（vs 带 4.92–5.00，+4.2%）；St 由系列自相关/FFT
提取 ≈ 0.30（带内）。**主指标 C_D 判定通过**；C_L 振幅与 Δp 为已知的
LBM 动量交换/压力探针系统偏差（模块文档已声明），不影响"阻力"对标结论。

## ④ 结果图

- **fig1_field.png**：D=20 涡量场云图 + 圆柱轮廓（`docs/m31630/field_D20.npz`，
  展示 Kármán 涡街结构）。
- **fig2a_series.png**：D=40 C_D/C_L 极限环时间序列（正确协议尾窗）vs
  DFG C_D 参考带。
- **fig2b_convergence.png**：C_D vs 网格分辨率（D=20/28/40）vs DFG 带，
  标注各档误差百分比。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **loong64 节点 LBM 崩溃**：`free(): corrupted unsorted chunks` 在 n315/n330
   一致复现（D=20、D=40、9000 步均崩），本机 x86_64 正常。疑似 torch 在
   loong64 的 SIMD/内存路径缺陷或节点 glibc 问题——**已记录为基础设施陷阱**，
   后续 LBM 重计算需先在本机验证或换架构。本 benchmark 默认复现路径因此
   采用已提交系列重算（零手抄、确定性），`--run-solver` 为健康主机保留。
2. **参考口径**：DFG 2D-2（通道内，C_D≈3.23）与自由流（Braza，C_D≈1.35）
   必须分清；混用是静默 2.4 倍误差（仓库已记录）。
3. **Δp 单位**：论文表以 ρU² 打印（2.46–2.50），LBM 以 0.5ρU² 归一化
   （4.92–5.00）；混用是静默 2 倍误差（mission m15918 修复）。
4. **压力探针**：DFG 探针 (0.15,0.2)/(0.25,0.2) 恰在圆柱表面（固体格），
   直接采样偏 Δp 低 −19%；模块用最近流体列线性外推（已审计）。
5. **本单验证边界**：C_D 主指标基于**已提交的真实求解器系列** + 正确协议重算
   （与 m31630 逐位一致），非本单全新全系列跑（受基础设施限制）；C_L 振幅/Δp
   超出 5% 容差，属已知系统偏差，不构成本 benchmark"阻力"对标的失败。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 本单值（D=40 尾窗） | 基准带 | 误差 | <5%? | <3%? |
|---|---|---|---|---|---|
| **C_D（阻力，主指标）** | 3.2610 | 3.22–3.24（mid 3.23） | **+0.96%** | **✅ PASS** | **✅ PASS** |
| C_L 振幅 | ≈1.10 | 0.99–1.01 | +10% | ❌ | ❌ |
| St | ≈0.30 | 0.295–0.305 | 带内 | ✅ | ✅ |
| Δp* | ≈5.17 | 4.92–5.00 | +4.2% | ✅ | ❌ |

**显式回答**：**Driver Cylinder 阻力（C_D）对标误差 +0.96%，< 5% 且 < 3%，
判定 PASS（优选级达标）**。C_L 振幅与 Δp 为已知 LBM 系统偏差（非本单主指标），
如实列出。

**产物**：`docs/m31820/`（`case.json`、`run.py`、`gen_figs.py`、`verdict.json`、
`results.json`、`report.md`、`fig1_field.png`、`fig2a_series.png`、
`fig2b_convergence.png`）。
