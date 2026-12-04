# m30021 交差审计（GAP-PP-4-opt-loop · tensorlbm 反问题优化基础设施）· 判级 L4 · verdict #1192

审计单 m30119（board-audit）· 被审单 m30021（succeeded，PR 3294 merged，commit 078a2ca7c）· 基准裁判 = tensor_benchmark_cases(anchor_slug='GAP-PP-4-opt-loop')

## ① 案例介绍（物理背景 / 几何 / 参数表）

被审交付：可微 LBM 步链上的 τ/Re 反演（JOUR-DIFFLBM 第 4 节反演实验所需基础设施）。
物理：Taylor–Green 涡衰减的不可压 NS 精确解 u_x = A·u0·sin(kx)cos(ky)·exp(−2νk²t)
（Taylor & Green 1937, Proc. R. Soc. A 158:499；衰减率 2νk² 见 Pope, Turbulent Flows ch.9）。
同一模态即 BGK-LBM 衰减模态 ν=(τ−1/2)/3（格距单位），故由衰减率反演 τ → Re = u0·L/ν。

| 参数 | 值 |
|---|---|
| τ_true / ν_true | 0.55 / 1/60 |
| Re_true | 48.0 (n=16) / 96.0 (n=32) |
| 受门判据（基准预声明） | 受门 5 臂 × seeds 0,1,2 每 (track,seed) abs(rel_err_pct)<3.0 且收敛；控制臂 analytic16_fixed 不入门 |
| 交付运行规模 | 15 次反演 = 12 受门（4 臂×3 种子）+ 3 控制臂 |

## ② 怎么做的（审计方法 / 流程 / 工具链）

1. **取证**：读 m30021 result（API /tensor/missions/30021）、工作树 /root/tp-agent/work/m30021（HEAD=078a2ca7c，与 result 声明一致）、报告 id=27594（六段齐全：①问题设定+基准出处 ②方法与实现 ③参数表 ④对照表 ⑤收敛性/敏感性 ⑥失败模式/工件 + ⑥′误差判定）。
2. **基准裁判**：SQL 取 tensor_benchmark_cases 该锚点行（case LBM-OPTLOOP-TAU-RE，tolerance=abs(rel_err_pct)<3.0 on every gated (track,seed) and converged，控制臂排除），逐项核 got。
3. **三件套核验**：
   - run_artifacts：docs/m30021/artifacts/opt_loop_tau_recovery.json（canonical，schema tensorlbm/opt-loop-tau-recovery/v1）+ 15 份 convergence 逐迭代 JSON + benchmarks/LBM-OPTLOOP-TAU-RE 下 results 与 verdict 两份机器打分 JSON —— 全部真实存在非空；
   - ref vs got：results.json 与 verdict.json 逐项交叉核对（15/15 项 ref_re/got_re/rel_err_pct/converged 一致，0 mismatch）；
   - repro_cmd：本审计独立复跑 `PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py --quick` → exit 0，PASS，worst=0.0000%（twin16 seed0），wall=30.0s。
4. **集成核验**：run.py:119 真调用 `run_demo`（非 docstring）；生态仓 grep 复核 tensorlbm.opt_loop_tau_recovery 被 src/tensorlbm/diff3d.py、src/tensorlbm/inverse/__init__.py、scripts 侧引用。
5. **gate 预演**：用 /root/tp-agent/maturity_gate.py 的 judge() 对本审计 evidence 逐条机器复核：declare L4 → gate_level L4（why 为空）；declare L5 → L5 亦过（但见 ⑤ 判级理由，不虚标）。

## ③ 计算结果（数字表，程序化注入自 results.json，零手抄）

基准判据：abs(rel_err_pct) < 3.0%（受门每 (track,seed) 且收敛）。worst_abs_rel_err_pct=0.498793%，all_converged=True，failing_items=[]，pass=True，gated_runs=12。

| track | ref Re | worst abs rel err (%) | 占门比例 | 判定 |
|---|---|---|---|---|
| analytic16 | 48.0 | 0.179558 | 5.99% of gate | PASS |
| analytic32 | 48.0 (n=16) / 96.0 (n=32) | — | — | **not executed** (declared in baseline, absent from delivered run) |
| twin16 | 48.0 | 1.22025e-06 | 0.00% of gate | PASS |
| twin16_noise0.2 | 48.0 | 0.100134 | 3.34% of gate | PASS |
| twin16_noise1.0 | 48.0 | 0.498793 | 16.63% of gate | PASS |
| analytic16_fixed (control) | 48.0 | 3.41627 | excluded from gate | n/a (documented bias evidence) |

## ④ 结果图

图 1：各受门臂 worst |Re 相对误差|（seeds 0-2）对 3% 门（对数轴）。灰条=基准声明但交付未执行的 analytic32 臂。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **覆盖缺口（本审计唯一实质发现）**：基准声明受门 5 臂含 analytic32（n=32, Re_true=96.0），交付运行仅 4/5 受门臂（15 次而非 18 次）；analytic32 无 got 值。被审 result 自述「受门 4 臂」——如实，非虚报；但按「基准判据是唯一裁判」，该臂无法核为容差内，故判 L4 不虚标 L5。
2. 生态仓主检出（/root/tensor-ecosystem/TensorLBM）HEAD 停在 2026-11-19，早于 PR 3294 合并（2026-12-04）：benchmarks/LBM-OPTLOOP-TAU-RE 目录仅存在于合并后检出（本审计工作树 m30119 基于含 ce0e12ae6 的 main）。evidence 相对路径由 gate 在审计工作树解析，已预演通过。
3. gate 的 callers_verified 取 integration_callers 首元素 split(':')[0] 前 60 字符做 grep -F：带注释/冒号的指针会假阴性（本审计首版 evidence 即踩中，已改为裸模块名）。
4. --quick 冒烟会覆写 results.json/verdict.json（quick 模式 gated_runs=1）；审计复跑后已 git checkout 还原，工作树干净。
5. 控制臂 analytic16_fixed worst 3.416%>3% 属预期（幅值钉死引入偏差，作为「幅值 nuisance 必需」选型反证保留，基准明示排除）。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

- analytic16：worst 0.179558% < 3% → **是**
- analytic32：**无 got 值（未执行）** → 无法判定（覆盖缺口，非数值失败）
- twin16：worst 1.22025e-06% < 3% → **是**
- twin16_noise0.2：worst 0.100134% < 3% → **是**
- twin16_noise1.0：worst 0.498793% < 3% → **是**
- 控制臂 analytic16_fixed：3.416%（基准明示排除，不计门）

**结论**：交付的 12 个受门 (track,seed) 全部收敛且 <3%（worst 0.4988%）；基准声明的 5 臂中 1 臂（analytic32）未执行。
**判级 L4**（基准验证：真代码+集成+ref vs got 机器打分+repro_cmd 独立复跑通过；L5 因覆盖缺口不虚标）。
**落表**：tensor_maturity_verdicts #1192（repo=TensorLBM, scope='m30021 GAP-PP-4-opt-loop', mission_id=30119, level=4, verdict_by=board-audit, gate_state=pending）——待 maturity_gate 下轮机器复核（预演 gate_level=L4 → confirmed 消账）。
