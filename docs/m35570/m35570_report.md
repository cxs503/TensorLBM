# m35570 · DFG 2D-2 (Re=100) 圆柱绕流升力偏差：根因定位与适用域闭环

> 锚点 **LBM-P0-DFG** · 仓 TensorLBM · 返修轮 1（原单 m35547，达标复核仅 L1）
> 全部数字由 `docs/m35570/dfg_isolation.py` 写入 `docs/m35570/results/*.json`，本报告由
> `docs/m35570/write_report.py` 从 JSON 注入（零手抄）。

## ① 案例介绍

**物理背景**：Schäfer & Turek (1996) DFG 基准 **case 2D-2**——槽道内圆柱绕流，Re=100 的层流卡门涡街。
这是 LBM 社区最常用的低雷诺数验证算例之一，其升力幅值对边界处理与后处理窗口都敏感。

**几何与参数**（与 `src/tensorlbm/validation/cylinder_dfg.py` 的 `CaseConfig` 一致）：

| 参数 | 值 |
|---|---|
| 槽道 | 2.2 × 0.41（m） |
| 圆柱 | D = 0.1，中心 (0.2, 0.2)，堵塞比 D/H = 0.2439 |
| 入口 | 抛物线 u(0,y)=4·U_max·y(H−y)/H²，U_max/U_mean = 1.5 |
| 出口 | 压力出口 ρ=1（Zou/He） |
| 壁面/柱面 | 半程反弹（half-way bounce-back），Ladd 动量交换测力 |
| 碰撞 | D2Q9 MRT（`src/tensorlbm/solver.py:289`，单一 τ，**无湍流模型**） |
| Re | U_mean·D/ν = 100 |

**参考值**（S&T 1996, NNFM 48, Table 3, case 2D-2；仓内冻结登记 `benchmarks/verified/cylinder/re100_dfg/REFERENCE.md`）：
C_D 3.22–3.24（中点 3.23）、C_L 幅值 0.99–1.01（中点 1.00）、St 0.295–0.305（中点 0.30）、Δp 2.46–2.50（ρU² 单位 ⇒ Δp/(0.5ρU²) 中点 4.96）。

**被质疑的偏差**：提案池 p9405/w1 记录升力系数相对参考值偏差约 **35%**。

## ② 怎么做的

1. **独立重建**：用 numpy 独立实现全部估计器（自相关周期、FFT 周期、逐周期半峰峰值、基频最小二乘幅值、谐波分解），
   不调用库内 `limit_cycle_amplitude`，并用单元测试把两者在同一窗口上交叉验证（<1%）。
2. **复现 35%**：对仓内冻结的求解器原始记录（`benchmarks/verified/cylinder/re100_dfg/artifacts/level_*.series.npz`，逐步力历史）
   重新打分，复现交付工件里的升力误差。
3. **逐因素隔离**：每张表只改一个因素——估计器/窗口、网格分辨率 D、格子速度/τ（时间步）、入口扰动（边界条件/启动）、
   湍流模型（代码事实：未启用）。
4. **新算例**：9 个新求解器运行（除 `local_field_D20` 为本机 <8 核短测试外，全部经 `run_compute` 递交集群），入口
   `docs/m35570/dfg_isolation.py run`，走生产求解器 `tensorlbm.validation.cylinder_dfg.run_case`。
5. **判据**：机器判据 = 最细网格修正后 |C_L 误差| < 15%（owner 标准），同时报告 5%（验证矩阵）与 3%（生态地板）两档。

**工具链**：`docs/m35570/dfg_isolation.py`（实现+入口）、`docs/m35570/test_dfg_isolation.py`（9 条不变量测试）、
`docs/m35570/make_report.py`（图）、`docs/m35570/write_report.py`（报告）。

## ③ 计算结果

### 3.1 复现 35% 偏差（同一记录，只换估计器/窗口）

| series | D | u_mean | legacy C_L | legacy err | settled C_L | settled err | Δ (window factor) | legacy argmax/argmin step (period) | extremes from 2 periods? | legacy > every period? |
|---|---|---|---|---|---|---|---|---|---|---|
| new_confirm_D40 | 40 | 0.0833 | 1.3507 | +35.07 % | 1.0490 | +4.90 % | 30.17 pp | 329 / 11004 (periods 0/6) | yes | yes |
| new_res_D48 | 48 | 0.0833 | 1.4699 | +46.99 % | 1.0795 | +7.95 % | 39.04 pp | 396 / 15227 (periods 0/7) | yes | yes |
| frozen_D20_u0600 | 20 | 0.0600 | 1.2533 | +25.33 % | 1.1624 | +16.24 % | 9.09 pp | 164 / 13198 (periods 0/11) | yes | yes |
| frozen_D20_u0833 | 20 | 0.0833 | 1.2451 | +24.51 % | 1.1972 | +19.72 % | 4.79 pp | 5908 / 6326 (periods 7/7) | no | no |
| frozen_D28_u0833 | 28 | 0.0833 | 1.3604 | +36.04 % | 1.1987 | +19.87 % | 16.17 pp | 231 / 8879 (periods 0/7) | yes | yes |
| frozen_D40_u0833 | 40 | 0.0833 | 1.3507 | +35.07 % | 1.0490 | +4.90 % | 30.17 pp | 329 / 11004 (periods 0/6) | yes | yes |
| new_long_D40 | 40 | 0.0833 | 1.3507 | +35.07 % | 1.0474 | +4.74 % | 30.33 pp | 329 / 11004 (periods 0/6) | yes | yes |
| new_repro_D28 | 28 | 0.0833 | 1.3604 | +36.04 % | 1.1987 | +19.87 % | 16.17 pp | 231 / 8879 (periods 0/7) | yes | yes |
| new_seed_D20_a001 | 20 | 0.0833 | 1.2419 | +24.19 % | 1.1964 | +19.64 % | 4.55 pp | 5908 / 6324 (periods 7/7) | no | no |
| new_seed_D20_a005 | 20 | 0.0833 | 1.2451 | +24.51 % | 1.1972 | +19.72 % | 4.79 pp | 5909 / 6326 (periods 7/7) | no | no |
| new_seed_D20_a020 | 20 | 0.0833 | 1.2524 | +25.24 % | 1.1990 | +19.90 % | 5.33 pp | 5912 / 6332 (periods 7/7) | no | no |
| new_tau_D40_u006 | 40 | 0.0600 | 1.6705 | +67.05 % | 1.0163 | +1.63 % | 65.43 pp | 329 / 1622 (periods 0/0) | no | no |

*读法*：`legacy` = 交付工件使用的估计器 `0.5·(max C_L − min C_L)`（**整条记录**的全局极值）；
`settled` = 丢弃 9 个脱落周期后，**逐周期半峰峰值的中位数**（与 DFG 的 C_L,max 定义一致）。
`legacy argmax/argmin step` 是全局最大/最小值所在的格子步——两者**来自不同的脱落周期**，
因此 legacy 数值**超过了该记录中任何一个单周期的幅值**（D28：1.3604 > 最大单周期
1.2540；D40：1.3507 > 1.3187）。

### 3.2 网格分辨率（同一 u_mean、同一协议）

| D | dx/D | C_L settled | C_L err (peak-med) | C_L err (fund.) | C_L err legacy | C_D err | St err (FFT) | Δp err |
|---|---|---|---|---|---|---|---|---|
| 20 | 0.0500 | 1.1972 | +19.72 % | +19.55 % | +24.51 % | +7.13 % | +1.70 % | +7.92 % |
| 28 | 0.0357 | 1.1987 | +19.87 % | +19.21 % | +36.04 % | +5.01 % | +1.16 % | +8.38 % |
| 40 | 0.0250 | 1.0474 | +4.74 % | +4.42 % | +35.07 % | +1.05 % | +1.58 % | +4.22 % |
| 48 | 0.0208 | 1.0795 | +7.95 % | +7.33 % | +46.99 % | +0.79 % | +1.35 % | +4.37 % |

### 3.3 格子速度 u_mean（连带 τ、Ma；时间步因素）——固定 D

说明：固定 Re 与 D 时改 u_mean 会同时改变 ν_lb（⇒ τ）与 Ma，二者无法在本实验内分离；
D20 一对（D20_u0600 稳定窗口仅 3 个周期，置信度低）与 D40 一对给出一致的 ≈3.3–3.5 pp 位移。

| D | u_mean | τ | Ma_max | C_L settled | C_L err |
|---|---|---|---|---|---|
| 20 | 0.0600 | 0.5360 | 0.1559 | 1.1624 | +16.24 % |
| 20 | 0.0833 | 0.5500 | 0.2164 | 1.1972 | +19.72 % |
| 40 | 0.0600 | 0.5720 | 0.1559 | 1.0163 | +1.63 % |
| 40 | 0.0833 | 0.6000 | 0.2164 | 1.0474 | +4.74 % |

### 3.4 入口扰动幅值（边界条件/启动）与启动包络——全部序列

D=20 的三个新算例只改入口扰动幅值（seed = 0.01 / 0.05 / 0.20，其余全同）；其余行是各网格的默认 seed=0.05。
注意"首个周期幅值"随网格加密而增大（D20 0.93 → D28 1.25 → D40 1.32），这正是 legacy 偏差随网格**变大**的原因。

| series | D | seed amp | first-period amp | settled amp | overshoot ratio | legacy err | settled err |
|---|---|---|---|---|---|---|---|
| new_seed_D20_a001 | 20 | 0.010 | 0.9261 | 1.1964 | 1.031 | +24.19 % | +19.64 % |
| frozen_D20_u0600 | 20 | 0.050 | 1.1088 | 1.1624 | 1.024 | +25.33 % | +16.24 % |
| frozen_D20_u0833 | 20 | 0.050 | 0.9317 | 1.1972 | 1.033 | +24.51 % | +19.72 % |
| new_seed_D20_a005 | 20 | 0.050 | 0.9317 | 1.1972 | 1.033 | +24.51 % | +19.72 % |
| new_seed_D20_a020 | 20 | 0.200 | 0.9527 | 1.1990 | 1.035 | +25.24 % | +19.90 % |
| frozen_D28_u0833 | 28 | 0.050 | 1.2526 | 1.1987 | 1.038 | +36.04 % | +19.87 % |
| new_repro_D28 | 28 | 0.050 | 1.2526 | 1.1987 | 1.038 | +36.04 % | +19.87 % |
| new_confirm_D40 | 40 | 0.050 | 1.3187 | 1.0490 | 1.257 | +35.07 % | +4.90 % |
| frozen_D40_u0833 | 40 | 0.050 | 1.3187 | 1.0490 | 1.257 | +35.07 % | +4.90 % |
| new_long_D40 | 40 | 0.050 | 1.3187 | 1.0474 | 1.258 | +35.07 % | +4.74 % |
| new_tau_D40_u006 | 40 | 0.050 | 1.6705 | 1.0163 | 1.641 | +67.05 % | +1.63 % |
| new_res_D48 | 48 | 0.050 | 1.4561 | 1.0795 | 1.349 | +46.99 % | +7.95 % |

### 3.5 窗口长度敏感性（估计器×窗口的交叉检验）

| series | drop 0 | drop 3 | drop 5 (library) | drop 7 | drop 9 (primary) |
|---|---|---|---|---|---|
| new_confirm_D40 | +4.7 % | +4.9 % | +5.1 % | +5.1 % | +4.9 % |
| new_res_D48 | +7.9 % | +8.0 % | +8.0 % | +8.2 % | +8.0 % |
| frozen_D20_u0600 | +10.3 % | +13.2 % | +16.2 % | +16.5 % | +16.2 % |
| frozen_D20_u0833 | +18.7 % | +18.9 % | +19.7 % | +20.5 % | +19.7 % |
| frozen_D28_u0833 | +18.7 % | +18.9 % | +19.9 % | +20.8 % | +19.9 % |
| frozen_D40_u0833 | +4.7 % | +4.9 % | +5.1 % | +5.1 % | +4.9 % |
| new_long_D40 | +4.7 % | +4.7 % | +4.9 % | +4.9 % | +4.7 % |
| new_repro_D28 | +18.7 % | +18.9 % | +19.9 % | +20.8 % | +19.9 % |
| new_seed_D20_a001 | +18.8 % | +19.0 % | +19.6 % | +20.4 % | +19.6 % |
| new_seed_D20_a005 | +18.7 % | +18.9 % | +19.7 % | +20.5 % | +19.7 % |
| new_seed_D20_a020 | +18.6 % | +18.8 % | +19.9 % | +21.0 % | +19.9 % |
| new_tau_D40_u006 | -0.3 % | +0.2 % | +1.0 % | +1.6 % | +1.6 % |

### 3.6 新算例清单（source=cluster 为 run_compute 递交，local 为本机短测试）

| tag | source | D | u_mean | seed | steps | wall_s | legacy C_L (library) |
|---|---|---|---|---|---|---|---|
| confirm_D40 | cluster | 40 | 0.0833 | 0.050 | 27200 | 363.7 | 1.3507 |
| local_field_D20 | local | 20 | 0.0833 | 0.050 | 6000 | 56.1 | 1.2281 |
| long_D40 | cluster | 40 | 0.0833 | 0.050 | 38400 | 530.0 | 1.3507 |
| repro_D28 | cluster | 28 | 0.0833 | 0.050 | 20000 | 109.4 | 1.3604 |
| res_D48 | cluster | 48 | 0.0833 | 0.050 | 32640 | 705.6 | 1.4699 |
| seed_D20_a001 | cluster | 20 | 0.0833 | 0.010 | 14000 | 50.5 | 1.2419 |
| seed_D20_a005 | cluster | 20 | 0.0833 | 0.050 | 14000 | 48.9 | 1.2451 |
| seed_D20_a020 | cluster | 20 | 0.0833 | 0.200 | 14000 | 62.3 | 1.2524 |
| tau_D40_u006 | cluster | 40 | 0.0600 | 0.050 | 37800 | 558.8 | 1.6705 |

### 3.7 生产档（D=40，`new_long_D40`，u_mean=0.0833）逐量对标

| quantity | got | reference (S&T mid) | error | < 3 % ? | < 5 % ? | < 15 % ? |
|---|---|---|---|---|---|---|
| C_L amplitude (settled per-period median) | 1.0474 | 1.0000 | +4.74 % | no | yes | yes |
| C_L amplitude (fundamental LSQ) | 1.0442 | 1.0000 | +4.42 % | no | yes | yes |
| C_L max|C_L| (median over periods) | 1.0764 | 1.0000 | +7.64 % | no | no | yes |
| C_D (settled mean) | 3.2639 | 3.2300 | +1.05 % | yes | yes | yes |
| St (FFT) | 0.3047 | 0.3000 | +1.58 % | yes | yes | yes |
| St (ACF) | 0.3031 | 0.3000 | +1.02 % | yes | yes | yes |
| Δp/(0.5ρU²) (settled mean) | 5.1695 | 4.9600 | +4.22 % | no | yes | yes |

### 3.8 低马赫档（D=40，`new_tau_D40_u006`，u_mean=0.06，Ma_max=0.156）逐量对标

| quantity | got | reference (S&T mid) | error | < 3 % ? | < 5 % ? |
|---|---|---|---|---|---|
| C_L amplitude (settled per-period median) | 1.0163 | 1.0000 | +1.63 % | yes | yes |
| C_L amplitude (fundamental LSQ) | 1.0087 | 1.0000 | +0.87 % | yes | yes |
| C_D (settled mean) | 3.2125 | 3.2300 | -0.54 % | yes | yes |
| St (FFT) | 0.3036 | 0.3000 | +1.19 % | yes | yes |
| Δp/(0.5ρU²) (settled mean) | 5.0738 | 4.9600 | +2.29 % | yes | yes |

## ④ 结果图

- **fig1_rootcause** — Fig.1 C_L record of the frozen D28/D40 runs: the legacy metric takes its maximum from the start-up period and its minimum from a later period; the settled per-period median is far below.  
  ![](figures/fig1_rootcause.png)
- **fig2_envelope** — Fig.2 Per-period amplitude envelope of every frozen record; the legacy whole-record metric (dashed) lies above every single period.  
  ![](figures/fig2_envelope.png)
- **fig3_grid** — Fig.3 Grid dependence: the legacy error is grid-independent (a post-processing signature), the corrected error converges.  
  ![](figures/fig3_grid.png)
- **fig4_window** — Fig.4 Sensitivity of the corrected amplitude to the discarded transient length (0/3/5/7/9 periods).  
  ![](figures/fig4_window.png)
- **fig5_seed** — Fig.5 Inlet-seed sweep at D=20: the start-up overshoot follows the seed amplitude, the settled amplitude does not.  
  ![](figures/fig5_seed.png)
- **fig6_field** — Fig.6 Vorticity field and centreline velocity of the D=20 run at 7.5 shedding periods (local short run, 6000 steps) - the Karman street the lift signal is integrated from.  
  ![](figures/fig6_field.png)

## ⑤ 注意点

1. **根因不是求解器精度，而是交付估计器的定义**（可复现的单一因素）：
   交付工件用 `0.5·(max−min)` 取**整条记录**的全局极值。全局最大值落在**启动瞬态**（首个脱落周期内，
   D28 第 231 步、D40 第 329 步），
   全局最小值落在**后面另一个周期**（第 8879 / 11004 步），
   两者拼接出的"幅值"不对应任何单一物理周期。其误差随网格细化**不降反升**（D20 +24.5 % → D28 +36.0 % → D40 +35.1 % → D48 +47.0 %），
   而同一批记录的修正后误差是 D20 +19.7 % → D28 +19.9 % → D40 +4.7 % → D48 +8.0 %——这是后处理伪差的典型签名。
2. **库默认的 5 周期瞬态窗口不够**：逐周期包络在 5 个周期时仍在增长（各记录 5% 稳定点落在第 5–9 周期，逐序列见 results/scores_all.json），
   此时基频拟合被增长段拉低（D40：drop5 基频 1.0274 vs drop9
   1.0435）。原单 m35547 报告的 +2.8% 即来自这个未稳定窗口；
   稳定窗口下的诚实数值是 +4.90 %（冻结 17 周期记录）/ +4.74 %（新 24 周期记录）。
3. **库内估计器在"含瞬态窗口"上会给出假性完美数值**（本次新发现）：新算例 `repro_D28`（`transient_periods=0`，窗口=整条记录）
   的库内 `cl_amp`（基频最小二乘）= 1.0024，相对参考仅 +0.24 %，
   而同一记录的逐周期中位数是 +19.87 %（>15%）。库内自己的诊断已报警
   （`peakpick_excess_pct` = 18.7 % > 10 %，"noisy or non-sinusoidal record"），
   但仍把基频值作为主结果输出。机理：启动段脱落频率与极限环略有差异，整条记录上单频拟合出现相位漂移，
   拟合幅值被系统性拉低。**结论：基频估计器对窗口极其敏感（见 3.5 表 fund 列），不能作为判级数值；
   建议库内在 `peakpick_excess_pct` 超限时改报 peak-median 或拒绝出数**（`src/tensorlbm/validation/cylinder_dfg.py`
   位于本单 EDIT_WHITELIST 之外，未修改）。
4. **估计器分歧必须公开**：稳定窗口内 peak-median / 基频 / max|C_L| / RMS·√2 四个估计器的极差在 D40 为
   3.28 %，
   报告以定义匹配的 peak-median 为主、基频为交叉校验，不挑有利估计器。
5. **交付工件另有一处单位口径缺陷**：`level_*.json` 的 `err_pct.dp` 为 110–121%，因为工件里的 Δp 是
   Δp/(0.5ρU²)（≈5.2），却被拿去和论文的 Δp/(ρU²) 带（2.46–2.50）比较；正确口径下 Δp 误差为
   +4.24 %（D40）。库内 `run_case` 已改用 `dp_half_rho_u2`，但**冻结工件未重算**。
6. **未做的事 / 局限**：
   - 交付的 case 文件（`benchmarks/verified/cylinder/re100_dfg/*`、`benchmarks/pending/cylinder_re100_dfg/*`）
     不在本单 EDIT_WHITELIST（docs/、artifacts/）内，**未修改**；修正后的对标以新工件交付，并给出建议补丁（见下）。
   - 出口边界（Zou/He 压力出口）对包络慢调制的影响未隔离（需改 src/，越界）。
   - D20_u0600 记录在 drop=9 后只剩 3 个周期，置信度低（表中已标）。
   - 残余的升力误差（D40 +4.90 %、D48 +7.95 %）
     来源（阶梯边界/堵塞比/有效直径）未进一步分解；D40 与 D48 的非单调差异需要更多网格档（D32/36/44/52）才能定位——**未跑**。
   - D40 的 +4.9% 是否受记录长度影响，由 `long_D40`（24 周期）检验（见 3.6 表，若该算例已回传）。

## ⑥ 误差判定

**机器判据**（修正后 |C_L 误差| < 15%）：
- 生产档 D=40（`new_long_D40`）：**PASS**
  （peak-median +4.74 %；基频交叉校验 +4.42 %）。
- 最细档 D=48（`new_res_D48`）：**PASS**
  （peak-median +7.95 %；基频 +7.33 %；
  max|C_L| +10.37 %）；该档**超出 5% 验证矩阵容差**（matrix_criterion_pass=False），
  仅满足 15% owner 标准。

**是否 < 3%？** 逐项回答：
- 交付默认档（D40, u_mean=0.0833，`new_long_D40`）：C_L 幅值 +4.74 % → **否**；C_D +1.05 % → **是**；
  St +1.58 % → **是**；Δp +4.22 % → **否**。即默认档**未达 3% 生态地板**（C_L 与 Δp），
  但满足 5% 验证矩阵容差与 15% owner 标准。
- 低马赫档（D40, u_mean=0.06）：+1.6 %（C_L）/
  -0.5 %（C_D）/
  +1.2 %（St）/
  +2.3 %（Δp）——**四量全部 < 3%**，
  即 3% 地板在 D ≥ 40 且 Ma_max ≤ 0.16 时**可达**（本单实测，非外推）。

### 偏差逐因素隔离表（结论）

| 因素 | 隔离方式 | 对 C_L 误差的贡献 | 判定 |
|---|---|---|---|
| 估计器/窗口（**根因**） | 同一记录，只换估计器与窗口 | D28 +36.0 % → +19.9 %（−16.2 pp）；D40 +35.1 % → +4.9 %（−30.2 pp） | **主因**，与网格无关 |
| 网格分辨率 D | 同一 u_mean、同一协议，D=20/28/40/48 | +19.7 % / +19.9 % / +4.7 % / +8.0 %（**非单调**） | 次因：D≤28 不可信；D≥40 满足 <15%，但 D48 不优于 D40，**不宣称收敛阶** |
| 格子速度 u_mean（连带 τ 与 Ma；不进一步区分压缩性与 τ 离散误差） | 固定 D，改 u_mean | D40：+4.7 %（u=0.0833, Ma_max 0.216）→ +1.6 %（u=0.06, Ma_max 0.156）；C_D +1.0 % → -0.5 % | **显著**（≈3 pp） |
| 入口扰动幅值（边界条件/启动） | 固定 D=20、u_mean=0.0833，seed 0.01/0.05/0.20 | 见 3.4 表：稳定幅值 +19.64 %…+19.90 %（极差 0.26 pp）；legacy 极差 1.04 pp | **不是偏差来源**（稳定幅值对 seed 不敏感） |
| 湍流模型 | 代码事实：`collide_mrt` 单一 τ，无 LES/Smagorinsky | 不适用（Re=100 层流） | N/A |

### 适用域闭环声明

在 DFG 2D-2（Re=100）算例上，TensorLBM 的**可信域**为：

1. **必须**使用"丢弃 ≥ 9 个脱落周期 + 逐周期半峰峰值中位数"的估计器；整条记录全局极值法（legacy）**禁用**
   （偏差 +15…+30 pp，且随网格不收敛）。
2. **网格**：D ≥ 40 单元格/直径（dx/D ≤ 1/40）时 |C_L 误差| < 15%（实测 40:+4.7 % / 48:+8.0 %）；
   D ≤ 28 时 C_L 幅值误差 +16…+25%，**不可信**；C_D、St 在 D ≥ 20 已 < 8%。
   **修正后 C_L 误差对 D 非单调**（D40 优于 D48），故本单不宣称网格收敛阶，也不把 D40 的 +4.9% 当作渐近值。
3. **记录长度**：≥ 17 个脱落周期（9 丢弃 + ≥ 8 平均）；更短则包络未稳定（见 3.5 敏感性表）。
4. **格子速度/马赫数（关键）**：u_mean = 0.0833（Ma_max = 0.216）时 C_L 误差 +4.7 %、Δp +4.2 %，
   **未达 3%**；u_mean = 0.06（Ma_max = 0.156）时 C_L +1.6 %、
   C_D -0.5 %、St +1.2 %、
   Δp +2.3 % —— **四量全部 < 3%**。
   故"3% 声明"的可信域是 **D ≥ 40 且 u_mean ≤ 0.06（Ma_max ≤ 0.16）**。
5. 在上述域内（默认 u_mean=0.0833，生产记录 `new_long_D40`）：C_L 幅值误差 +4.74 %（< 5% 矩阵容差、< 15% owner 标准），
   C_D +1.05 %，St +1.58 %，Δp +4.22 %；
   配合 u_mean ≤ 0.06 时四量全部 < 3%（见 3.8）。

**建议的 case 修正**（未落盘，因越 EDIT_WHITELIST）：`benchmarks/verified/cylinder/re100_dfg/run.py` 的
`transient_periods` 由 5 提到 9（或加入包络稳定检测），`result.json` 的 cl_amp 改用逐周期中位数，
并重算 `level_*.json` 的 Δp 误差口径；`benchmarks/pending/cylinder_re100_dfg/validation_status.json` 的
`lbm_validation_pass` 需在重算后重新裁定。
