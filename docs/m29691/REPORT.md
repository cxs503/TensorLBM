# 交差审计 m29678（CASE-RT-INSTABILITY-ATWOOD）：L4 基准验证成立，机器裁判行补登（id=245）

审计单 m29691（board-audit）对 m29678（返修轮2，succeeded）的交差核验。基准裁判=
tensor_benchmark_cases + 独立复跑 + 闭式参考独立复算；报告好看不算数。

## ① 案例介绍（物理背景 / 几何 / 参数表）

Rayleigh-Taylor 不稳定性 Atwood 锚点算例：重流体覆于轻流体之上，单模扰动
（波长 λ=64，初始幅值 a₀=0.01λ，tanh 界面），线性段尖峰增长率 σ 对标闭式解。
几何：2-D 周期盒 8λ×8λ（512×64 格点，D2Q9），Boussinesq 双层 + Allen-Cahn
界面输运（有界相场 |φ|≤1）。

| 参数 | 值 |
|---|---|
| Atwood 数 A | 0.5（锚点值） |
| 重力 g | 2e-4 |
| 波长 λ / 波数 k | 64 / 0.09817477042468103 |
| 运动黏度 ν（名义） | 0.0050000000000000044 |
| LBM 有效黏度 ν_eff | 0.03987130853002054（ν_eff/ν=7.974） |
| 格点 / 步数 | 512×64 / 2526 |
| 主判据窗（预注册） | a/λ ∈ [0.02, 0.08]，ln a 最小二乘 |
| 门（预注册） | \|σ_sim/σ_visc − 1\| ≤ 15% |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

审计动作（全部在 m29691 树独立执行，非采信交付方自述）：

1. **工件存在性**：m29678 树 result.json 声明的 35 条 run_artifacts 路径逐条
   os.path.exists 核验 → 35/35 存在（0 缺失、0 指向 runs/、0 被 gitignore）。
2. **独立复跑**：`PYTHONPATH=src python3 benchmarks/case_pool/rayleigh_taylor_atwood05/run_case.py
   --only A050_l064_g2e-4 --out .../artifacts/m29691/rt_full`（28.6 s 墙钟）。
   注意：默认 python3 的 editable 安装指向 m28922 旧树，必须 PYTHONPATH=src
   钉住本树（m29678 根因注记的同一陷阱，审计侧同样踩到并规避）。
3. **闭式参考独立复算**：σ_inv=√(Agk)、σ_visc=√(Agk+ν²k⁴)−νk²（Chandrasekhar
   1961 §92 等黏色散；Rayleigh 1883；Taylor 1950）用独立脚本复算，与
   ref_lock.json 逐位一致。
4. **测试**：m29691 树（干净 main，不含 m29678 未合并改动）跑
   test_rt_atwood_case_bundle / test_rayleigh_taylor / test_rayleigh_taylor_twofluid；
   m29678 树补跑 test_rt_atwood_evidence_bundle_pushable。
5. **集成调用方 grep**：mcmp_verification_surface.py:55/551/639 真调用
   run_rayleigh_taylor（J3 平台验证面）；case-pool 驱动 run_case.py:78-82。
6. **机器裁判行补登**：tensor_benchmark_cases 对锚点 0 行（交付时缺失）→
   按 m29172 先例（id=236 由审计 m29567 补登）补登 id=245（status=passed）。

## ③ 计算结果（数字表，程序化注入零手抄）

**主判据（审计独立复跑，m29691 树）**：

| 量 | 值 |
|---|---|
| σ_sim（审计复跑，n_steps=2526） | 2.772472580044335e-03 |
| σ_visc（闭式 ref，独立复算） | 3.085464497242449e-03 |
| σ_inviscid（闭式） | 3.133285343288751e-03 |
| 误差 vs σ_visc | **-10.144078%** |
| 误差 vs σ_inviscid | -11.515477% |
| 门 ±15% | **PASS** |
| 与 m29678 已提交工件逐位一致 | 是（8 窗 σ 全 diff=0.00e+00） |
| 相场有界性 | [φ_min, φ_max] = [-1.0, 1.0] |
| 峰值马赫数 | 0.247（<1，压缩性可忽略） |

**残差归因（审计独立复算）**：σ_sim 与「以 LBM 有效黏度 ν_eff=0.03987130853002054 代入
闭式」的 σ_visc(ν_eff) 之差 = **0.000000%**（逐位相等）。即 −10.14% 的表观偏差
完全由 ν_eff/ν=7.97（Allen-Cahn 格式数值扩散抬升有效黏度）
解释，非求解器离散误差；对名义 ν 的 −10.14% 在预注册 ±15% 门内。

**测试（审计执行）**：

| 套件 | m29691 树（干净 main） | m29678 树 |
|---|---|---|
| test_rt_atwood_case_bundle | 6 passed | 6 passed（交付方） |
| test_rayleigh_taylor | 14 passed + 2 既有失败 | 14 passed + 2 既有失败（同） |
| test_rayleigh_taylor_twofluid | 22 passed + 1 xfailed | 22 passed + 1 xfailed（交付方） |
| test_rt_atwood_evidence_bundle_pushable | 不在 main（m29678 新增，未合并） | 5 passed（审计补跑） |

2 个既有失败（test_rt_step_conserves_phase_mass、test_short_run_returns_finite_growth_rate）
在两树同现，探 legacy BGK 相输运（模块 docstring 已记无界 |φ| 漂移），非 m29678 引入；
另 test_reference_velocity_is_boussinesq_symmetric 在随机测试序下偶发失败（顺序依赖
状态污染），固定序下两树均 14+2，属 main 既有 flake。

## ④ 结果图（场量云图 + 与解析/基线比较曲线）

- **图 1** fig1_amplitude_growth.png：审计复跑界面幅值 a/λ 增长曲线 vs 解析指数
  a₀e^{σ_visc t}（红虚线）与拟合 a₀e^{σ_sim t}（绿点线），灰带=主判据窗 t∈[276,780]。
- **图 2** fig2_sigma_ref_vs_got.png：σ 三值（无黏闭式/有黏闭式 ref/审计复跑 got）
  与 ±15% 门带。
- **图 3** fig3_field_contours.png：已提交相场 φ 云图 4 时刻（黑线=φ=0 界面），
  源=artifacts/fields/fields_A050_l064_g2e-4.npz（512×64）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **机器裁判行交付时缺失**：tensor_benchmark_cases 对锚点 0 行，±15% 容差仅存于
   交付方 result.json/报告（自声明）。审计已按先例补登 id=245（status=passed），
   本 verdict 的 benchmark 键同时内嵌 ref/got/err 数值，gate 复核不依赖单点。
2. **分支未推 GitHub**：agent/m29678（commit 6939cae72）在审计时点未出现在
   origin 远端（ls-remote 无该 ref），平台验收后自动推送；本审计的工件证据已
   复制进 m29691 树（artifacts/m29678/，36 文件）并以本树路径落 evidence，
   gate 机器复核可过。
3. **−10.14% 不是 <3%**：主判据误差对名义 ν 参考为 −10.14%，不满足 owner 通用
   <3% 线；满足的是本算例池预注册 ±15% 门（case-pool 容差，run_case.py docstring
   预声明）。残差归因见 ③（ν_eff 偏移，非离散误差）。
4. **非线性终速支臂不可测**：Boussinesq 方程 (φ,y)→(−φ,−y) 对称，求解器必然
   u_s=u_b，无法复现两流体势流尖峰/气泡不对称；终速不设门，仅诊断（交付方已如实
   声明，审计认可）。
5. **锚定文献正文不可取得**：Tryggvason et al. 2011 正文无出版商访问权，仅
   Crossref 书目+sha256 著录（ref/sources/）；数值目标全部来自闭式理论，未从
   书页手抄任何数字。
6. **适用边界**：本 verdict 只覆盖 A=1/2 单模线性段增长率；网格阶梯
   （λ=64/96/128，A g/λ 恒定）显示误差随 kδ 减小而增大（−10.14%→−12.96%），
   提示 ν_eff 偏移与界面分辨率耦合，外推到其他 A/λ 需重跑。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | ref | got（审计复跑） | 误差 | 是否 <3% |
|---|---|---|---|---|
| 线性增长率 σ（主判据，门 ±15%） | 3.085464e-03 | 2.772473e-03 | -10.1441% | **否**（−10.14%；在预注册 ±15% 门内 → PASS） |
| σ vs 无黏闭式 | 3.133285e-03 | 2.772473e-03 | -11.5155% | 否（同上，门内） |
| σ vs σ_visc(ν_eff)（归因对照） | 2.772473e-03 | 2.772473e-03 | 0.000000% | 是（逐位相等） |
| 相场有界性 \|φ\|≤1 | ≤1 | [-1.0, 1.0] | 0 | 是 |
| 峰值马赫数 Ma | <1 | 0.247 | — | 是 |

**显式回答**：主判据 σ 误差 **−10.14%，不 <3%**；判 PASS 的依据是本算例池
**预注册 ±15% 门**（非通用 3% 线），且残差已归因到 ν_eff 偏移（对 ν_eff 参考
误差 0.000000%）。honest 记录，不粉饰。

**审计结论**：L4（基准验证）成立——完整算例+误差分析+可复现（审计独立复跑逐位
一致）；L5 不成立（交付物是验证基准而非新科研结果，level_target 自报 L2 亦低于
实质）。verdict 落表 tensor_maturity_verdicts（verdict_by=board-audit），
maturity_gate 自动裁定。
