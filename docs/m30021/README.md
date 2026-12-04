# m30021 — GAP-PP-4-opt-loop 返修轮 2（m15399 L1 裁定 → 补齐 L2/L3/L4 证据）

原单 m15399 交付经 maturity_gate 复核仅 L1：`impl_files(占位/缺失)`、`run_artifacts(工件缺失)`、
`integration_callers(grep 无引用)`（L3/L4 同缺）。本单把原目标真正做完，判据机器复核非自声明。

## 缺口 → 补齐对照

| gate 缺口 | 补齐 | 证据 |
|---|---|---|
| impl_files（占位/缺失） | 实现本体 `src/tensorlbm/opt_loop_tau_recovery.py`（非占位：可微 LBM 步链上的 τ/Re 反演，10 个测试全过）已在 main，本分支原样携带 | `tests/test_opt_loop_tau_recovery.py` 10 passed（本 worktree 实测） |
| run_artifacts（工件缺失） | 全量 18 次反演（6 轨 × 3 种子）在集群重跑（cj7315/cj7316，`--threads 4` 防 128 核节点线程过订），canonical 收敛 JSON + 逐 (track,seed) `tensorlbm/inverse/convergence/v1` JSON 落 `artifacts/`，并**入库** `docs/m30021/artifacts/`（artifacts/ 被 gitignore，gate 在分支上看不见） | `docs/m30021/artifacts/opt_loop_tau_recovery.json`（schema `tensorlbm/opt-loop-tau-recovery/v1`）+ `docs/m30021/artifacts/convergence/*.json` |
| integration_callers（grep 无引用） | 平台侧基准 harness `benchmarks/LBM-OPTLOOP-TAU-RE/run.py` 真调用 `tensorlbm.opt_loop_tau_recovery.run_demo`，对 3% 门打分并写 `results.json`/`verdict.json`（退出码 0 ⇔ PASS） | `benchmarks/LBM-OPTLOOP-TAU-RE/{case.json,run.py,README.md,results.json,verdict.json}` |
| benchmark（ref vs got + repro_cmd） | ref=精确 NS Taylor–Green 解（Taylor & Green 1937；衰减率 2νk²，Pope ch.9）；got=反演 Re；逐 (track,seed) 对照在 `results.json`；repro_cmd 见 `case.json` 与 `benchmarks/LBM-OPTLOOP-TAU-RE/README.md` | arbiter 登记：`tensor_benchmark_cases` id=263、`tensor_case_pool` id=647（anchor=GAP-PP-4-opt-loop） |
| 选型沉淀（任务③） | 方法选型+迁移方案落 `oss_solutions`（feature_slug=GAP-PP-4-opt-loop，id=809） | psql 回执 |

## 复现（repro_cmd）

```
# 全量（HPC 分片；本机冒烟 ≈40 s）
PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py --out benchmarks/LBM-OPTLOOP-TAU-RE/results.json
PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py --quick
# 模块 CLI（分片/合并）
PYTHONPATH=$PWD/src python3 -m tensorlbm.opt_loop_tau_recovery --out artifacts/opt_loop_tau_recovery.json
# 报告表零手抄探针（docs 表 vs 运行 JSON）
python3 docs/m30021/check_report_table.py
# 测试
PYTHONPATH=$PWD/src python3 -m pytest tests/test_opt_loop_tau_recovery.py -q
```

## 判据（预声明，未中途改）

1. 端到端跑通 + 机读收敛 JSON：PASS（18 次反演，逐迭代 loss/τ/ν/Re/误差，含 L-BFGS 线搜索记录）。
2. TG 衰减 Re 恢复 <3%（受门 5 臂 × 3 种子）：见 `verdict.json`（worst 0.4988%）。
3. 3 种子可复现：种子控制初值抖动与噪声抽样；无噪臂收敛到同一唯一最优（spread=0 是真实性质）。
4. 控制臂 `analytic16_fixed`（幅值钉死）−3.4163% 超门——选型 A（幅值 nuisance 必需）的反证，故意保留。

## 诚实说明

- 前轮 m15358 honest-FAIL（fail_stage/原因未留）的教训：本轮先参数侦察再定判据与轨道（见
  `docs/OPT_LOOP_TAU_RECOVERY.md` ②⑥）。
- 首轮集群提交 cj7292 因 128 核节点上 torch 默认 intra-op 线程过订（3 分片进程 × 128 线程）
  跑满 60 min 超时未竟，kill 后以 `--threads 4` 重投（cj7315/cj7316）——失败模式已留痕。
- 数字零手抄：报告表由 `check_report_table.py` 对运行 JSON 机器复核。
