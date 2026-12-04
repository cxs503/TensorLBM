# m30119 · 交差审计 m30021（GAP-PP-4-opt-loop · TensorLBM 反问题优化基础设施）

owner 2026-11-11 任务榜令：结榜交差核验单（非重做）。基准裁判 = tensor_benchmark_cases(anchor_slug='GAP-PP-4-opt-loop')。

## 裁定

**判级 L4**（基准验证：真代码 + 集成 + ref vs got 机器打分 + repro_cmd 独立复跑通过）。
不虚标 L5：基准声明受门 5 臂含 analytic32（n=32, Re_true=96.0），交付运行仅 4/5 受门臂
（15 次而非 18 次），analytic32 无 got 值——覆盖缺口（被审 result 自述「受门 4 臂」，如实非虚报）。

**落表**：tensor_maturity_verdicts **#1192**（repo=TensorLBM, scope='m30021 GAP-PP-4-opt-loop',
mission_id=30119, level=4, verdict_by=board-audit, gate_state=pending）。
gate 预演（maturity_gate.judge 本机执行）：declare L4 → gate_level L4, why=[] → 预期 confirmed 消账。

## 三件套核验结果

| 项 | 核验 | 结果 |
|---|---|---|
| run_artifacts | docs/m30021/artifacts/opt_loop_tau_recovery.json（canonical, schema tensorlbm/opt-loop-tau-recovery/v1）+ 15 份 convergence 逐迭代 JSON + benchmarks/LBM-OPTLOOP-TAU-RE/{results,verdict}.json | 全部真实存在非空 |
| ref vs got | results.json 与 verdict.json 逐项交叉（15/15 项 ref_re/got_re/rel_err_pct/converged） | 0 mismatch；受门 12 项 worst 0.498793% < 3.0% 门，all_converged=true，pass=true |
| repro_cmd | 独立复跑 `PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py --quick` | exit 0，PASS，worst=0.0000%（twin16 seed0），wall=30.0s |

## 基准逐项（worst over seeds 0-2，程序化注入自 results.json）

| track | ref Re | worst abs rel err (%) | 判定 |
|---|---|---|---|
| analytic16 | 48.0 | 0.179558 | PASS |
| analytic32 | 48.0/96.0 | — | 未执行（覆盖缺口） |
| twin16 | 48.0 | 1.22025e-06 | PASS |
| twin16_noise0.2 | 48.0 | 0.100134 | PASS |
| twin16_noise1.0 | 48.0 | 0.498793 | PASS |
| analytic16_fixed（控制臂，基准排除） | 48.0 | 3.41627 | n/a |

## 集成核验

- benchmarks/LBM-OPTLOOP-TAU-RE/run.py:119 真调用 `tensorlbm.opt_loop_tau_recovery.run_demo`（非 docstring）
- 生态仓 grep 复核：src/tensorlbm/diff3d.py、src/tensorlbm/inverse/__init__.py、scripts 侧引用该模块

## 报告

论文级报告已发 id=27623（六段齐全 + 图 fig_gate_check.png）。

## 工件

- report.md — 论文级审计报告（六要素）
- fig_gate_check.png — 各受门臂 worst 误差对 3% 门（对数轴；灰条=未执行的 analytic32）
- table_rows.md — 机器注入的对照表行（零手抄源）

## 审计踩坑（供后来者）

1. gate callers_verified 取 integration_callers 首元素 split(':')[0] 前 60 字符做 grep -F：
   带注释/冒号的指针假阴性 → 首元素用裸模块名。
2. 生态仓主检出 HEAD 可能落后于已合并 PR：evidence 相对路径 gate 在审计工作树解析，
   落表前用 maturity_gate.judge 本机预演。
3. --quick 冒烟覆写 results.json/verdict.json（quick 模式 gated_runs=1）→ 复跑后 git checkout 还原。
