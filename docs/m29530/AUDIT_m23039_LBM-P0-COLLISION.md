# m29530 交差审计：m23039 LBM-P0-COLLISION（TensorLBM 高阶碰撞算子适用域实证）

审计席位：board-audit（任务榜令 2026-11-11，结榜交差核验）
审计对象：mission 23039（succeeded，dev_acceptance 自动批准，PR #2722 merged，commit 05cd8bba5）
裁定：**L2**（verdict id=1085，gate_state=pending 待 maturity_gate 机器复核）

## 1. 案例介绍

m23039 目标：对 TensorLBM 已有碰撞算子（BGK/MRT/TRT/RLBM/KBC/Cumulant）在三个标准工况
（Taylor-Green 2D 衰减收敛阶、圆柱绕流、通道流）做数值实证，产出适用域矩阵。
预注册判据（PREREG.json）：收敛阶 ≥1.5、velocity_L2 ≤5%、Cd ≤5%、St ≤5% 等。

## 2. 审计方法（怎么做的）

1. **API 取证**：GET /tensor/missions/23039（result/headline/changed_files）；
   GET /tensor/reports?mission_id=23039（报告 id=20772）；
   GET /tensor/bench/l4-verdict/23039（平台 L4 裁判端点）。
2. **基准裁判（唯一裁判）**：
   - `SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='LBM-P0-COLLISION'` → **0 行**（全表 219 行，无任何 P0/COLLISION 锚点）。
   - `SELECT count(*) FROM tensorbench_results WHERE mission_id=23039` → **0 行**。
   - 平台端点返回 `status=CLAIMED_NOT_PROVEN, l4_benchmark_pass=false`，
     failed_checks=[execution_success, source_cluster_job, cluster_job_bound, ref_got_error_present, within_tolerance]。
3. **git 考古**：m23039 交付 commit 05cd8bba5（6 文件，1346 行）；交付物在 origin/main
   `development/audit/m23039/`（6 文件全在）；冻结快照 `development/legacy/TensorLBM/src/tensorlbm/{solver,d2q9}.py` 在位。
4. **代码核验**：
   - RLBM 修复：05cd8bba5 中 `f_out = f - omega*fneq_reg` → `f_out = feq + (1.0-omega)*fneq_reg`（1 行）；
     现 main `src/tensorlbm/solver.py:462` 等价式 `feq + (1.0-1.0/tau)*fneq_reg` 在位。
   - MRT MOCK 指控：在 05cd8bba5 父提交中 `collide_mrt` 确为 `return collide_bgk(f, tau)`（3D 版），
     2D 输入 (9,ny,nx) 必然形状失配——**指控属实**。（MRT 其后已被真实 D2Q9 MRT 取代，commit a4ce43304。）

## 3. 核验结果（数字表，全部 SQL/git 溯源，零手抄）

| 项 | 状态 | 证据 |
|---|---|---|
| run_artifacts 文件存在 | PASS | origin/main development/audit/m23039/ 6 文件（APPLICABILITY_MATRIX.md 106 行 / PREREG.json 89 行 / collision_matrix_results.json 63 行 / run_all.py 749 行 / run_cluster.py 342 行 / README.md 13 行） |
| 真实数值 | 部分 | 仅 TG2D N32 初值：BGK err_e=-0.0225%、TRT err_e=-0.2332%、RLBM 修复前 -40.3041%→修复后 -0.0472%（collision_matrix_results.json） |
| 圆柱/通道流结果 | **FAIL** | 两工况 results 字段均为 "pending cluster job cj4557"，集群作业从未完成（cluster_job_state="queued (full results pending)"） |
| 收敛阶（N32/64/128） | **FAIL** | 结果 JSON 无 N64/N128 数据；APPLICABILITY_MATRIX.md 表中 ~0.005%/~0.001%/~0.06%/~0.015%/~0.01%/~0.003% 六个数**不存在于任何结果文件**，属无支撑估计 |
| 基准容差核对 | **FAIL** | 锚点无注册基准行（0 行），got 数值无从对容差；平台 L4 端点判 CLAIMED_NOT_PROVEN |
| repro_cmd 可执行 | 未复跑 | 路径在位（run_all.py + 冻结快照），本审计未执行（时间盒）；标记 not_run 而非 passed |
| 报告六段 | **FAIL** | tensor_reports id=20772 markdown 仅一行"协调者代落表"，非论文级六段报告 |
| RLBM 缺陷修复 | PASS | 1 行修复已并入 main，公式核验一致 |
| MRT MOCK 指控 | PASS（历史属实） | 父提交代码核验；MRT 现已为真实实现（a4ce43304） |

## 4. 结果图

无图。理由：本单为纯文档/审计核验任务（交差审计），不产生新的场量计算；
所有结论由 SQL 行、git commit 与文件内容直接支撑，无需云图/曲线。

## 5. 注意点（坑/局限）

- 虚标差异：mission headline 称"验证 BGK/TRT/RLBM 在 TG2D/圆柱/通道流工况"，
  实际仅 TG2D N32 有数；适用域矩阵中圆柱/通道整列"待集群结果"。
- 报告（id=20772）为占位 stub，论文级报告欠账（守望线可派补报单）。
- 本审计未复跑 repro_cmd（not_run）；N32 初值数字未独立复算，采信交付 JSON 原值。
- 冻结快照 development/legacy 含修复后 RLBM，复跑只能验证"修复后"行为，
  无法复现"修复前 40%"（需再改回旧式，未做）。

## 6. 误差判定

- 关键量 vs 基准：锚点 LBM-P0-COLLISION 在 tensor_benchmark_cases 无注册行 → **无基准可对**，
  原因=交付时未注册基准行且平台 tensorbench_results 无该 mission 行（非审计遗漏，SQL 可复核）。
- 唯一可判项：RLBM 修复后 TG2D N32 err_e=-0.0472% < 3%（对解析解 E(t)=U0²/4·e^{-4νk²t}，
  交付 JSON 原值）；BGK N32 -0.0225% < 3%；TRT N32 -0.2332% < 3%。
- 显式回答「是否<3%」：TG2D N32 三算子初值 <3%（交付值，未独立复算）；
  收敛阶/圆柱/通道流**无数据，不可判**；整体 L4 基准验证 **FAIL（CLAIMED_NOT_PROVEN）**。

## 判级理由（L2）

- 达 L2：真实代码交付（RLBM 1 行缺陷修复并入 main + 749 行基准 harness），
  输入→计算→输出链路真实，TG2D N32 数值真实。
- 不达 L4：无平台基准行、无 tensorbench_results 行、2/3 工况未跑、
  收敛阶数据缺失且报告含无支撑估计值；L4 声明属自报未证。
- 不虚标 L3：无新系统集成（修复落在既有算子内部）。
