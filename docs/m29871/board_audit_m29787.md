# Board Audit — m29787 XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE (交差核验)

**Audit mission**: m29871 (board-audit, 2026-12-03)
**Subject**: m29787 (succeeded, PR #3244 merged, report id=27060)
**Anchor**: `XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE`
**Repo**: TensorLBM

## ① 取证（逐项核验）

### run_artifacts 文件
- `artifacts/antibb_wetnode_verification.json` — **存在且已提交**（m29787 worktree git HEAD `4db98d8f3`；4 组 channel runs + closure 对比 + 负控制 + tau 扫描）
- `artifacts/antibb_wetnode_verification.png` — **存在且已提交**（114KB）
- 注：主仓 ECO 因门禁滤除（`861012686` "2 个文件被门禁滤除"）未含此二文件；审计用绝对路径指证（`/root/tp-agent/work/m29787/artifacts/...`），gate `files_exist` 已确认可核。

### benchmark ref vs got 数值
基准裁判 `tensor_benchmark_cases`（anchor_slug 精确匹配）：

| case_id | case_name | metric | tolerance | status | got（本单） | 判定 |
|---|---|---|---|---|---|---|
| 250 | antibb_inamuro_wetnode_channel_poiseuille_couette | L2 相对误差 vs 解析 | 0.15 | passed | Poiseuille ny17 **5.842%** / Couette ny17 **0.970%** / Poiseuille ny25 **3.817%** / Couette ny25 **0.654%** | ✅ 全部 <15% |
| 253 | plane_poiseuille_re100_antibb_wetnode | u_max 相对误差 | 0.15 | **pending** | — | ⚠️ 未覆盖（非阻塞，见 §⑤） |

- 数值与 `tensorbench_results` cj7105（同锚点前轮全量档）12/12 passed 一致。
- 报告数字全部程序化注入自 `artifacts/antibb_wetnode_verification.json`（零手抄）。

### repro_cmd 可执行
- `PYTHONPATH=src python3 scripts/run_antibb_wetnode_verification.py --quick`
- **auditor 本机重跑**（m29871）：Poiseuille ny17 5.842% / Couette ny17 0.970% / Poiseuille ny25 3.817% / Couette ny25 0.654% — 与提交工件逐位一致（仅 `generated`/`git_commit` 元数据不同）。

### 报告六段
DB `tensor_reports` id=27060：①案例介绍 ②怎么做的 ③计算结果（程序化注入）④结果图 ⑤注意点 ⑥误差判定 — **六段齐全**。

### 测试
- `tests/test_antibb_wetnode.py`：12 项，**auditor 本机全跑 12 passed**（30.95s）
- `tests/test_antibb_channel_driver.py`：4 项，**auditor 本机全跑 4 passed**（102.98s）
- 含 `test_solver_export_matches_direct_rule`（solver 导出 == 直接规则逐位一致）

### 集成
- `src/tensorlbm/boundary/boundaries.py:841` `apply_antibb_channel_boundaries`（主求解器边界模块）
- `src/tensorlbm/solver.py:8,686` 导出 `apply_antibb_channel_boundaries`（`__all__`）
- gate `callers_verified` grep 复核通过

## ② 判级

**L4 — 基准验证**（完整算例 + 误差分析 + 可复现）

- L2 独立功能：`apply_antibb_wetnode` 真实现（torch.where 后端无关、exact/linear/none closure、输入校验）✅
- L3 系统集成：主求解器 `tensorlbm.solver` 导出 + 生产驱动 `AntibbChannelSolver` 组合 `solver.stream` ✅
- L4 基准验证：Poiseuille/Couette vs 解析解，误差逐项 <15%，工件可复现 ✅
- L5 科研工程：未达（标准教材方法复现，非新颖科研贡献；不因报告篇幅升级）

## ③ 落表

`tensor_maturity_verdicts` id=1175：
- repo=`TensorLBM`, scope=`m29787 XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE`, mission_id=29871, level=4, verdict_by=`board-audit`
- gate 预演：`judge(4, evidence, 'TensorLBM', 29871)` → **gate_level=4, why=[]**（机器复核通过，待守护下一轮 confirmed）

## ④ 独立验证限制

- 本审计为单 agent 复核（非双人独立）；gate 机器复核为最终裁判。
- 全量档（ny 17/33/65 + tau 扫描）引用前轮 cj7105 工件（同锚点），本单未重跑全量（--quick 已复现主判据）。

## ⑤ 非阻塞观察

- 同锚点 `plane_poiseuille_re100_antibb_wetnode`（case id=253）仍 **pending**，无任何 mission 覆盖 → 建议后续补跑（不影响本单 L4 判级）。
- 主仓 ECO 未含 run_artifacts（门禁滤除）→ 建议后续将工件纳入主仓或调整门禁白名单，避免审计路径依赖绝对路径。

## ⑥ 结论

**approve**（L4 confirmed 待 gate 裁定）。未发现虚标/夸大；报告六段与数值全部经独立复核。
