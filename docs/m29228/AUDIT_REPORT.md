# 交差核验 m23049：Zou-He 通道进出口重构（有效性包围盒 + 独立第二实现）

**审计单**: m29228（board-audit） · **被审单**: m23049（succeeded，PR #2724 merged）
**锚点**: XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI（feature_ledger id=484，status=open，acceptance=<15%）
**判级**: **L3**（系统集成）· **verdict id=1013**（tensor_maturity_verdicts，gate_state=pending）

## 1. 案例介绍

m23049 对 OSS 参考实现（loliverhennigh/Lattice-Boltzmann-fluid-flow-in-Tensorflow）的
zou-he-channel-inlet-outlet-reconstruction 做"验证欠账"补齐：

- 物理：无体力直通道，L/H=8，静壁半程反弹，两端 Zou-He 压力模式（Δρ 驱动）；
- 参数：D2Q9/BGK，τ∈[0.55,1.50]，Δρ∈[4e-4,1.6e-2]（Ma 0.0012–0.047），H=16，nx=128；
- 交付物：① `independent.py` 纯 NumPy 第二代码路径（零 tensorlbm import，Zou-He 代数
  从质量+x/y 动量重推）；② 11 格 Δρ/τ 有效性包围盒扫描（`run_envelope.sh`）；
  ③ 程序化报告生成器（`make_envelope_report.py`，数字零手抄）；④ 测试
  `tests/test_zou_he_channel_envelope.py`。

## 2. 审计方法（独立复算，不采信自述）

1. **git 实物核对**：commit 720c62b67 存在；PR #2724 已并入 origin/main（merge commit
   36dec965d）；治理 PR #3058 将整树迁至 `development/legacy/TensorLBM/`，
   全部交付文件与 15 个工件（11 个 envelope JSON + indep_H16.json + 2 个 npz 场 +
   case_pp_H16.json + field_pp_H16.npz）在 origin/main 可寻址。
2. **测试复跑**（未改动交付树，`git archive origin/main` 解包）：
   `PYTHONPATH=src python3 -m pytest tests/test_zou_he_channel_envelope.py
   tests/test_zou_he_channel.py tests/test_zou_he_channel_refinement.py -q`
   → **50 passed（101.4s）**，与自述 50 passed 一致。
3. **数字独立复算**（`recompute_check.py`，只读 JSON/npz 工件，不 import tensorlbm）：
   **27/27 项断言通过**（见 §3）。
4. **复现链验证**：`make_envelope_report.py` 从 JSON 工件重新生成 ENVELOPE.md 与
   fig7–fig9，壁位律 a=+0.01555、b=−0.08297、残差 1.14e-04，与报告一致；
   `run_envelope.sh` 语法有效（bash -n OK），为 11 格扫描的可执行入口。
5. **基准台账核对**：`SELECT ... FROM tensor_benchmark_cases WHERE
   anchor_slug='XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI'` → **0 行**；
   全表 190 行中无本锚点任何变体（LIKE '%ZOU%'/'%CHANNEL%'/'%INLET%' 均无）。

## 3. 计算结果（审计复算 vs 报告自述）

| 项 | 报告自述 | 审计复算 | 判定 |
|---|---|---|---|
| 独立 vs 库 u_max 差 | 6.9e-18 | 6.94e-18 | 一致 |
| 独立 vs 库 rel_umax 差 | 8.0e-15 | 8.01e-15 | 一致 |
| 独立 vs 库 shape L2 差 | 2.9e-16 | 2.90e-16 | 一致 |
| 独立 vs 库 质量亏损差 | 5.1e-14 | 5.07e-14 | 一致 |
| 中列剖面偏差（rel u_max） | 1.95e-15 | 1.9508e-15 | 一致 |
| 11 格 rel_umax（3.452e-3 … 1.703e-2） | 报告表 | 逐格吻合（≤2e-5） | 一致 |
| 11 格质量亏损 ≤1.5e-5 | 报告 | 最大 1.535e-5 | 一致 |
| 壁位律 δ(τ)=1/64−(τ−1/2)²/12 | 残差 1.1e-4 | 1.14e-4 | 一致 |
| 测试 | 50 passed | 50 passed | 一致 |

**27/27 项全部吻合，零手抄数字被证伪。** 报告六段（案例/方法/结果/图/注意点/误差判定）齐全。

## 4. 结果图

fig7（Δρ 轴误差/守恒诊断）与 fig8（τ 轴误差 + 壁位律）由审计方用交付的
`make_envelope_report.py` 从 JSON 工件**重新生成**（非交付方原图），已内嵌于本报告。
图与 §3 数字同源（同一批 JSON），可交叉印证。

## 5. 注意点（审计发现）

1. **基准台账 0 行（L4 阻断项）**：tensor_benchmark_cases 无本锚点行，基准判据
   （唯一裁判）无法经台账裁定。仓内
   `benchmarks/cross_validation/zou_he_channel_2d/benchmark_case.json` 是治理迁移指针，
   自述 "current_acceptance: Not evaluated by relocation"，非台账行。
2. **参考解为内部解析解**（同一驱动的精确 Poiseuille 剖面），非外部实验/文献锚；
   报告对此诚实声明。最坏格 τ=1.50 的 rel_umax=1.703e-2 在锚点 15% 验收带内。
3. **fig7–9 PNG 未入库**：报告引用三图，但 origin/main 的 xval 目录无 figures/ 子目录；
   图可由 make_envelope_report.py 从工件再生（审计已验证），属可修复的入库缺口。
4. **envelope 测试随治理迁移落入 legacy 树**：当前 main 活跃测试面有 zou_he 测试族
   （test_zou_he_channel_reconstruction.py 等），但 test_zou_he_channel_envelope.py
   仅在 development/legacy/TensorLBM/tests/ 下。
5. 独立性的诚实边界（交付方自述，审计认可）：独立**实现**非独立**离散**，
   排除编码错误，不排除格式级偏差。

## 6. 误差判定（是否 <3%）

| 项 | 值 | <3%? |
|---|---|---|
| 10/11 格 rel_umax（Δρ 轴 5 格 + τ 轴 0.55–1.00 5 格） | 1.314e-3 … 4.952e-3 | **是** |
| τ=1.50 格 | 1.703e-2 | **否**（1.70%，<15% 锚点带内；交付方已标注为最差格） |
| 独立 vs 库剖面偏差 | 1.95e-15 | **是**（round-off） |
| 基准台账裁定 | 0 行，无法裁定 | **不适用**（L4 阻断项，非精度问题） |

## 7. 判级结论

**L3（系统集成）**。

- L2 成立：independent.py 为真代码（输入→计算→输出），与库路径 round-off 级对拍，
  审计独立复算确认。
- L3 成立：Zou-He 通道闭包在主库 `src/tensorlbm/boundary/boundaries.py`（18 处引用），
  验证测试在测试面，PR #2724 已并入 origin/main。
- **L4 不予**：基准台账（唯一裁判）无本锚点行，got 数值无法对照已登记容差逐项裁定；
  参考为内部解析解而非外部锚。实质内容（完整算例+误差分析+可复现）俱在且经审计验证，
  缺口在**台账登记与外部锚定**，不在计算本身——补一行 tensor_benchmark_cases
  （ref=解析 Poiseuille 剖面，tolerance 按锚点 <15% 带）即可解锁 L4 复审。

**处置**：verdict id=1013 已落表（level=3, verdict_by=board-audit, gate_state=pending，
待 maturity_gate 自动裁定）。锚点 feature_ledger id=484 维持 open 直至台账补齐并复审。
