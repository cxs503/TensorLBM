# 交差审计 m23013（LBM-P0-DROPLET）— 核验报告

**审计单**: m29529（board-audit 席位）
**被审单**: m23013「液滴入水物理边界与诊断修复（GH #408）」，TensorLBM，status=succeeded，PR #2597/#2720 已合并（merge commit f6091fe4c，2026-11-16）
**审计日期**: 2026-12-02
**裁定**: **L2**（独立功能实现；L3/L4 不达，见 §5）

---

## ① 案例介绍（物理背景/几何/参数）

二维液滴在重力下落入静止液池（Worthington 溅射问题），D2Q9 Free-Energy 两相流模型。
被审交付 = GH #408 四项修复：①周期 streaming→物理水槽边界（底/侧壁 bounce-back + 顶部压力出口）②初始水面线=静态参考线 ③质心追踪改全液相质量加权语义 ④density_ratio 参数通路（cAC 衔接 LBM-P0-CAC-G）。

| 参数 | 值（PREREG 冻结） |
|---|---|
| 网格 | 240×160（标准）/ 120×90（--fast） |
| 液滴半径 / 间隙 / 水面 | R=14 / gap=8 / y=100 |
| 重力 / 步数 | g=2e-5 lu/step² / 3000（完整基准） |
| 密度比 | 10:1（ρ_h=1.0, ρ_l=0.1） |
| PREREG 验收 | 质量漂移<1%（3000步）；冲击峰力与解析量级一致；φ∈[-1.1,1.1]；壁面零通量 |

## ② 怎么做的（审计方法/流程/工具链）

1. **取证**：读 tensor_missions/23013 result、tensor_reports/20769、docs/m23013/{PREREG.json,REPORT.md,analysis_summary.json,report.json}；m23013 工作树已被剪除（/root/tp-agent/work/m23013 不存在），改以 merge commit f6091fe4c 建临时 worktree 复现。
2. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='LBM-P0-DROPLET'` → **0 行**（该锚点从未注册基准 case；全表亦无 LBM-P0-* 任何 case）。
3. **复跑**：在 f6091fe4c 上实跑三条 repro_cmd（--fast 120步 / 标准 300步 / --fast --density-ratio 5.0），与 analysis_summary.json 逐位比对（fig_reported_vs_reproduced.png，10/10 指标相对偏差 0.0%）。
4. **集群取证**：cluster_jobs id=4531（3000 步完整基准）节点日志 + 取回工件 tarball 逐层核查。
5. **判级**：按 L0-L5 定义逐项核 impl/entry/run_artifacts/tests/integration_callers/benchmark/repro_cmd/external_anchor 八键。

## ③ 计算结果（数字表，程序化注入）

**A. 短跑复现（f6091fe4c，本单实跑 vs 报告值，10/10 位级一致）**

| 指标 | 报告值 | 复跑值 | 相对偏差 |
|---|---|---|---|
| mass_drift @120 (dens5) | 0.36607082495348076 | 0.36607082495348076 | 0.0% |
| max_speed @120 (dens5) | 0.008688526228070259 | 0.008688526228070259 | 0.0% |
| phi_min @120 (dens5) | -1.0238258838653564 | -1.0238258838653564 | 0.0% |
| phi_max @120 (dens5) | 1.0032618045806885 | 1.0032618045806885 | 0.0% |
| centroid_y @120 (dens5) | 68.75269760620907 | 68.75269760620907 | 0.0% |
| mass_drift @300 (std) | 0.36451319381255687 | 0.36451319381255687 | 0.0% |
| max_speed @300 (std) | 0.0093368049710989 | 0.0093368049710989 | 0.0% |
| phi_min @300 (std) | -1.040460228919983 | -1.040460228919983 | 0.0% |
| phi_max @300 (std) | 1.0029133558273315 | 1.0029133558273315 | 0.0% |
| centroid_y @300 (std) | 123.15688205341588 | 123.15688205341588 | 0.0% |

**B. 单元测试**：`pytest tests/test_gh408_droplet_impact.py -v`（当前 main）→ **11 passed**（10 个 test 函数，1 个参数化×2），4.23 s。

**C. 完整 3000 步基准（cj4531）**：

| 证据 | 内容 |
|---|---|
| cluster_jobs 4531（DB） | state=succeeded, rc=0, note="run rc=0" |
| 节点日志 cj4531.log（原始） | `{"rc": 1, "output_tail": "bash: line 1: cd: /root/tp-agent/work/m23013: Permission denied"}` |
| 取回工件 cj4531_n330.tar.gz（467 MB） | 仅含 repo 检出（head=866438ac，2026-11-05 的 main）；**无任何 gh408_full 输出**（tar -tzf 全量 grep droplet_impact/gh408 仅 3 个源码文件） |

→ 3000 步基准**从未真正执行**：cmd 在节点上 cd 控制机路径（节点无此路径）即失败；DB 的 succeeded/rc=0 与节点日志 rc=1 矛盾（记账不一致）。报告自述「Status: 实现完成，基准运行中」「3000 步漂移率将在集群作业完成后更新」——**从未更新**。

## ④ 结果图

![reported vs reproduced](fig_reported_vs_reproduced.png)
*图 1：报告值 vs 本单在 f6091fe4c 复跑值（左：绝对值；右：相对偏差，全部 0.0%）。*

## ⑤ 注意点（踩坑/局限/适用范围）

1. **F1（阻断 L4）完整基准未执行**：cj4531 节点日志 rc=1「Permission denied」，取回 tarball 无 gh408_full 工件；DB 记账 succeeded/rc=0 与节点日志矛盾。repro_cmd 设计缺陷：集群 cmd 里 `cd /root/tp-agent/work/m23013` 是控制机路径，节点上不存在。
2. **F2（阻断 L4）基准裁判缺失**：tensor_benchmark_cases 中 anchor_slug='LBM-P0-DROPLET' 0 行——「benchmark ref vs got」三件套之一无裁判可对。
3. **F3（honest-FAIL 未如实）质量漂移**：PREREG 判据「3000 步相对漂移 <1%」；交付运行 300 步即 36.5%（本单复现，位级一致），超判据 36 倍。报告称「模型特性」——部分属实（swift 约定含额外 φ 扩散项，geq_diff 项不守恒 φ 总和），但后续 PR #2753 引入 lee_lin 约定后同参数漂移降至 ~1e-16（本单在当前 main 复跑证实），说明该漂移**可修正**而非不可约模型特性；报告 §6 误差表对质量漂移一行未回答「是否<3%」（写「模型特性」= 非答案）。
4. **F4（判据未核）冲击峰力**：PREREG 判据 impact_force_peak「与解析量级一致（F_peak~ρU²D）」——报告与工件中**无任何冲击峰力数值**，该判据未验证。
5. **F5 原始短跑工件丢失**：outputs/droplet_impact/gh408_short/*（diagnostic_curves.png、contours/）随 m23013 工作树剪除而丢失；仓内仅存 docs/m23013/comparison_curves.png（sha256=407d440c…）。数值可经 f6091fe4c 复跑重建（本单已做）。
6. **F6 报告面**：tensor_reports id=20769 正文仅 42 字符（「协调者代落表」指针），非论文级报告；实际报告=docs/m23013/REPORT.md（8 节结构齐全，但 §4 图引用已丢失的 outputs/ 路径）。
7. 代码自声明诚实：run_metadata.json status="exploratory_not_yet_reference_validated"。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准/判据 | 实测 | 是否<3% |
|---|---|---|---|
| 短跑 10 项指标复现偏差 | 报告值 | 0.0%（位级一致） | **是** |
| 质量漂移（300 步） | PREREG <1%（3000 步口径） | 36.5% | **否**（36× 超判据；完整 3000 步从未跑成） |
| 冲击峰力量级 | PREREG 与 ρU²D 量级一致 | 未报告任何数值 | **无法判定**（缺数） |
| φ 有界性 | PREREG [-1.1,1.1] | [-1.0405, 1.0029] | 满足（非误差项） |
| 壁面零通量 | PREREG 质量守恒 0.5% 内 | 单测 test_nonuniform_populations_are_conserved_without_wrap 通过；300 步漂移 36.5% 主因=swift 约定 φ 扩散（#2753 后 ~1e-16） | **否**（按交付态） |
| 外部锚点定量对标 | Worthington/Truscott/Swift/Lee&Lin | 仅文献引用，无定量比较 | **无法判定**（无注册基准） |

**显式回答**：短跑复现误差 <3%（=0.0%）；质量漂移与冲击峰力两项 PREREG 判据**不满足/无法判定**——L4 基准验证不成立。

## ⑦ 判级（L0-L5）

| 级 | 判据 | 证据 | 结论 |
|---|---|---|---|
| L1 数学/单元验证 | 测试真断言且通过 | 10 函数/11 用例全过（本单复跑）；断言含守恒/外推/密度比/质心语义不变量 | ✅ |
| L2 独立功能实现 | 真代码 输入→计算→输出 | examples/droplet_impact.py 四项修复（_apply_tank_boundaries:43 / _make_tank_wall_mask:94 / _resolve_density_params:229 / liquid_centroid:346），f6091fe4c 已合并；三条短跑命令复现位级一致 | ✅ |
| L3 系统集成 | 接入主求解器/平台决策路径 | 新函数在 src/ app/ benchmarks/ scripts/ 中 0 调用方（仅 example 自身+测试引用） | ❌ |
| L4 基准验证 | 完整算例+误差分析+可复现 | 3000 步基准未执行（F1）；无注册基准 case（F2）；PREREG 判据未达（F3/F4）；代码自声明 exploratory_not_yet_reference_validated | ❌ |
| L5 科研工程成果 | — | 以 L4 为前提 | ❌ |

**裁定 = L2**。附百页报告不改变级别；级别=功能实质。

## ⑧ 复现命令（本单审计复现用）

```bash
# 被审态 worktree
git worktree add /root/tp-agent/work/.audit_m23013 f6091fe4c
cd /root/tp-agent/work/.audit_m23013
# 三条短跑（本单实跑 rc=0，数值位级一致）
PYTHONPATH=src python examples/droplet_impact.py --fast --density-ratio 5.0 --run-name audit_dens5 --overwrite
PYTHONPATH=src python examples/droplet_impact.py --nx 240 --ny 160 --radius 14 --gap 8 --water-level 100 --g 2e-5 --n-steps 300 --output-interval 150 --run-name audit_std300 --overwrite
PYTHONPATH=src python examples/droplet_impact.py --fast --run-name audit_smoke_m23013 --overwrite
# 单测（当前 main）
python3 -m pytest tests/test_gh408_droplet_impact.py -v   # 11 passed
# 集群取证
cat /root/tp-agent/cluster/jobs/cj4531.log                 # rc=1 Permission denied
tar -tzf /root/tp-agent/cluster/fetch/cj4531_n330.tar.gz | grep -cE "gh408|droplet_impact"  # 3（仅源码）
```

## ⑨ 外部锚点

被审单引用 Worthington (1908) / Truscott et al. (2014) / Swift et al. (1996) / Lee & Lin (2005)——均为文献引用，无定量对标数值；tensor_benchmark_cases 无该锚点注册行，外部锚点不构成 L4 裁判。
