# 交差审计 m29704 — XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE（TensorLBM）

审计单：m29720（board-audit，2026-12-03）。对象：m29704（succeeded，commit c5b2b200f，PR #3235 已并 main）。
性质：交差核验，非重做。基准判据（tensor_benchmark_cases / tensorbench_results）为唯一裁判。

## 1. 验收三件套核验

### 1.1 run_artifacts（真实运行工件）
| 工件 | 状态 | 核验 |
|---|---|---|
| artifacts/antibb_wetnode_verification.json | 存在（30465 B，commit c5b2b200f 内） | 12 个基准数值与 tensorbench_results 逐位一致（6/6 行 × 2 指标，abs diff < 1e-12） |
| artifacts/antibb_wetnode_verification.png | 存在（2250×630 RGBA） | 真实 matplotlib 图 |
| artifacts/fig_profiles.png | 存在（1411×588 RGBA） | 真实 matplotlib 图 |
| artifacts/fig_convergence.png | 存在（1416×527 RGBA） | 真实 matplotlib 图 |

provenance（JSON 内）：git_commit=a41b93fb3…（base）+ m29704 worktree；python 3.11.6；torch 2.13.0；
loongarch64；cluster_job=cj7105（cluster_jobs.id=7105，state=succeeded，node=n330，rc=0）——与 DB 一致。

### 1.2 benchmark ref vs got（基准裁判）
tensor_benchmark_cases id=250：case=antibb_inamuro_wetnode_channel_poiseuille_couette，
metric=L2 相对误差（判据）+ u_max 相对误差（交叉），tolerance=0.15，status=passed。
ref 出处：解析 Poiseuille/Couette + Inamuro-Yoshino-Ogino 1999 + Krüger et al. ch.8 + OSS lbm-principles-practice（MIT）。

tensorbench_results（mission_id=29704，source=cluster_job，run_id=cj7105，12/12 passed）：

| metric | ref | got | rel_error | tol | pass |
|---|---|---|---|---|---|
| poiseuille_profile_l2_rel_err_ny17 | — | 0.0584196 | 5.842% | 15% | ✅ |
| poiseuille_profile_l2_rel_err_ny33 | — | 0.0283236 | 2.832% | 15% | ✅ |
| poiseuille_profile_l2_rel_err_ny65 | — | 0.0139306 | 1.393% | 15% | ✅ |
| poiseuille_umax_ny17 | 0.02 | 0.0191187 | 4.406% | 15% | ✅ |
| poiseuille_umax_ny33 | 0.02 | 0.0195797 | 2.102% | 15% | ✅ |
| poiseuille_umax_ny65 | 0.02 | 0.0197949 | 1.025% | 15% | ✅ |
| couette_profile_l2_rel_err_ny17 | — | 0.0096978 | 0.970% | 15% | ✅ |
| couette_profile_l2_rel_err_ny33 | — | 0.0049288 | 0.493% | 15% | ✅ |
| couette_profile_l2_rel_err_ny65 | — | 0.0024827 | 0.248% | 15% | ✅ |
| couette_umax_ny17 | 0.046875 | 0.0473214 | 0.952% | 15% | ✅ |
| couette_umax_ny33 | 0.0484375 | 0.0486742 | 0.489% | 15% | ✅ |
| couette_umax_ny65 | 0.0492188 | 0.0493405 | 0.247% | 15% | ✅ |

平台 L4 裁定端点 /tensor/bench/l4-verdict/29704 → status=VERIFIED，l4_benchmark_pass=true，12 指标全过。
独立复算：审计方从 JSON 工件逐值比对 DB 行，12/12 逐位一致（零手抄链闭合）。

### 1.3 repro_cmd 可执行性
- `PYTHONPATH=src python3 scripts/run_antibb_wetnode_verification.py --quick`：审计方本机实跑（~10 s），
  复现 Poiseuille ny17 err=5.842%、Couette ny17 err=0.970%、linear 闭式 53.12%（与全量 53.221% 同量级，quick 档步数少所致）✅
- 全量档：集群 cj7105 rc=0（DB 可核）；审计方独立复跑 28 项 pytest 递交集群 cj7111（排队中，见 §4 未决项）。

## 2. 报告六段核验（docs/xval_abb_inamuro_wetnode_r2_report.md，148 行）
① 问题设定+基准出处 ✅（解析解+Inamuro 1999+Krüger ch.8+OSS 参考实现行号）
② 方法与实现 ✅（impl_files 三件+entry+关键代码指针）
③ 参数表 ✅（D2Q9/BGK/τ=0.8/ν=0.1/H=ny−1/Mach/Re 完整）
④ 对照表 ✅（12 项 ref vs got 逐项+判据逐条勾选+halfway 对照+闭式敏感性+生产驱动交叉核对）
⑤ 收敛性与参数敏感性 ✅（收敛阶 1.09/1.05 近一阶+τ 扫描壁位置）
⑥ 失败模式与工件 ✅（3 个负控/消融+工件清单+repro_cmd）
已发布 tensor_reports id=26950（2026-12-03 06:18，六段+2 图）。

## 3. 判级（L0–L5）
- L2 独立功能：✅ `src/tensorlbm/boundary/antibb_wetnode.py`（340 行，apply_antibb_wetnode 等 4 个真实现，
  纯 torch.where 后端无关）+ `antibb_channel_benchmark.py`（321 行 harness）+ entry 脚本（535 行）。
- L3 系统集成：✅ `antibb_channel_driver.py`（195 行）`AntibbChannelSolver` 复用主求解器生产流核
  `tensorlbm.solver.stream`（solver.py:465，aa_pattern/airfoil_polar/cylinder 等 10+ 生产模块共用），
  与本仓 force-corrected NEBB 的既定集成模式一致；生产驱动 Poiseuille ny17 L2=5.8420% 与 harness 5.842% 逐位一致。
- L4 基准验证：✅ 完整算例（2 工况×3 分辨率）+误差分析（收敛阶/壁偏移/闭式敏感性/负控消融）+可复现
  （repro_cmd 三档，quick 审计方实跑通过，全量 cj7105 rc=0）+基准 12/12 过容差。
- L5：未主张，不判。

**判级 = L4**。无虚标：报告全部关键数字与工件/DB 逐位一致；负控修复（prescribe_wall_in_collision=False）
为真实缺陷修复（git diff 可核，修复前负控 5.8% 与基线不可区分，修复后 735% 失控，符合物理预期）。

## 4. 未决项 / 审计限制
- 28 项 pytest（24+4）独立复跑：首次递交 cj7111 因集群节点不可见本地工作树路径而失败（rc=1，
  `cd: /root/tp-agent/work/m29704: Permission denied`，未真正执行测试）；已按 stage_dir 机制重递交 cj7113
  （tar 工作树直达节点），审计落表时尚未终态。**审计方独立测试复跑=未完成（如实记录）**；
  mission result 声称 28 passed，平台 L4 裁定与工件数值已独立闭合，不阻塞判级（L4 判据=基准+工件+repro，
  测试为 L2 佐证）。
- 审计方未重跑全量 14 min 验证（走集群 cj7105 既有 rc=0 记录+quick 档实跑交叉）。
- 本机 quick 档实跑曾覆写 m29704 工作树工件，已 git checkout 恢复至 commit 版本（30465 B 复原）。

## 5. 结论
m29704 交差成立：三件套齐备且数值链闭合（工件↔DB↔报告↔集群作业四向一致），判 L4，
verdict 落 tensor_maturity_verdicts（verdict_by=board-audit），待 maturity_gate 机器复核。
