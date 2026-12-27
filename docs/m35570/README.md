# m35570 · DFG 2D-2 (Re=100) 升力偏差根因定位 — 证据索引

锚点 **LBM-P0-DFG** · 仓 TensorLBM · 返修轮 1（原单 m35547，达标复核仅 L1：impl_files 以字符串提交，
`maturity_gate.files_exist()` 按字符迭代导致误判；本单全部指针以**列表**给出）。

## 达标判断方案对应的证据指针

| 键 | 指针 |
|---|---|
| `impl_files` | `docs/m35570/dfg_isolation.py`（估计器/隔离表/求解器入口，numpy 独立实现）、`docs/m35570/assemble.py`、`docs/m35570/make_report.py`、`docs/m35570/write_report.py`、`docs/m35570/publish_report.py` |
| `entry` | `docs/m35570/dfg_isolation.py`（CLI：`score` / `run` / `table`） |
| `run_artifacts` | `docs/m35570/results/scores_all.json`、`docs/m35570/results/isolation_table.json`、`docs/m35570/results/runs_meta.json`、`docs/m35570/series/*.npz`（9 个新算例的逐步力记录 + 1 个涡量场）、`docs/m35570/runs/run_*.json`（求解器原始返回） |
| `tests` | `docs/m35570/test_dfg_isolation.py`（15 条不变量测试，全部通过） |
| `integration_callers` | `docs/m35570/dfg_isolation.py` → 调用生产求解器 `tensorlbm.validation.cylinder_dfg.run_case`（`run_solver()`）；反向调用方（src/ 侧）因 EDIT_WHITELIST 未添加 |
| `benchmark` | `docs/m35570/results/isolation_table.json`（ref vs got + 误差），摘要见下 |
| `repro_cmd` | `PYTHONPATH=src python3 docs/m35570/dfg_isolation.py score --series frozen_D40_u0833=benchmarks/verified/cylinder/re100_dfg/artifacts/level_D40_u0833.series.npz:40:0.0833:0.05 --out /tmp/rescore.json` |
| `external_anchor` | Schäfer & Turek (1996), NNFM 48, pp. 547–566, Table 3, case 2D-2（仓内冻结登记 `benchmarks/verified/cylinder/re100_dfg/REFERENCE.md`） |

## benchmark（ref vs got，机器可读）

| 配置 | got C_L | ref | 误差 | legacy 误差 |
|---|---|---|---|---|
| D40, u_mean 0.0833（生产，`new_long_D40`，24 周期） | 1.0474 | 1.0000 | +4.74 % | +35.07 % |
| D40, u_mean 0.0833（`new_confirm_D40`，17 周期） | 1.0490 | 1.0000 | +4.90 % | +35.07 % |
| D48, u_mean 0.0833（最细档） | 1.0795 | 1.0000 | +7.95 % | +46.99 % |
| D28, u_mean 0.0833（`new_repro_D28`） | 1.1987 | 1.0000 | +19.87 % | +36.04 % |
| D40, u_mean 0.06（低马赫） | 1.0163 | 1.0000 | +1.63 % | +67.05 % |

机器判据（修正后 |C_L 误差| < 15 %）：生产档 **PASS**（+4.74 %），最细档 **PASS**（+7.95 %）。
**未达 3% 生态地板**（默认 u_mean=0.0833）；D40 + u_mean 0.06 时四量全部 < 3 %。

## 复现（全部命令）

```bash
# 1) 重新打分冻结记录（复现 35% 偏差与修正值，秒级）
PYTHONPATH=src python3 docs/m35570/dfg_isolation.py score \
  --series frozen_D20_u0600=benchmarks/verified/cylinder/re100_dfg/artifacts/level_D20_u0600.series.npz:20:0.06:0.05 \
           frozen_D20_u0833=benchmarks/verified/cylinder/re100_dfg/artifacts/level_D20_u0833.series.npz:20:0.0833:0.05 \
           frozen_D28_u0833=benchmarks/verified/cylinder/re100_dfg/artifacts/level_D28_u0833.series.npz:28:0.0833:0.05 \
           frozen_D40_u0833=benchmarks/verified/cylinder/re100_dfg/artifacts/level_D40_u0833.series.npz:40:0.0833:0.05 \
  --out docs/m35570/results/scores_frozen.json
# 2) 新算例（走生产求解器；集群递交，见报告 3.6 表的 tag/步数）
PYTHONPATH=src python3 docs/m35570/dfg_isolation.py run --D 28 --u-mean 0.0833 --steps 20000 \
  --seed-ampl 0.05 --threads 4 --tag repro_D28 --out artifacts/m35570/runs
# 3) 汇总 + 图 + 报告
PYTHONPATH=src python3 docs/m35570/assemble.py
PYTHONPATH=src python3 docs/m35570/make_report.py
PYTHONPATH=src python3 docs/m35570/write_report.py
# 4) 不变量测试
PYTHONPATH=src python3 -m pytest docs/m35570/test_dfg_isolation.py -q
```

## 集群作业（run_compute，mission 35570）

`cj16251` repro_D28 · `cj16252` confirm_D40 · `cj16253` seed_D20×3 · `cj16254` res_D48 ·
`cj16255` tau_D40_u006 · `cj16258` long_D40 · `cj16271` field_D20（已 kill，本机短算例替代）。

## 报告

`docs/m35570/m35570_report.md`（六要素，数字全部由 JSON 注入）；平台报告 id **38530**（已 link-report 到 mission 35570；38529 为同内容前一版）。
建议的 case 修正见 `docs/m35570/RECOMMENDED_CASE_FIX.md`（目标文件越 EDIT_WHITELIST，未落盘）。
