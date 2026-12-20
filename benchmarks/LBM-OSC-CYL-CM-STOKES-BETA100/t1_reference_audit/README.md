# benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit — T1 参考/几何/估计器审计（mission 33635）

本目录是 W97 新 external 课题 T1 的审计工件包：复核振荡圆柱 β=100 的
Stokes 参考、β/KC/直径/盒约束定义、惯性估计器与力积分，并补充 10 篇带
原文引句的文献定量对话。

## 目标工件

- `data/t1_reference_audit.json` — 主审计 JSON（参考四路复算、口径、
  几何复算、估计器审计、动量收支、文献记录、逐项误差、SHA256、局限）
- `evidence_pack.md` — 论文级证据包（①-⑧ 节，数字全部由 JSON 程序化注入）

## 支撑工件

- `data/literature_records.json` — Crossref/OpenAlex 按 DOI 机器拉取的题录与摘要引句
- `data/momentum_budget_audit.json` — D=8/12 独立离散动量收支审计输出
- `data/evidence_pack_check.json` — 机检结果（23/23，100%）
- `figures/fig1..fig4.png` — 参考曲线、几何口径、逐项误差、动量收支图
- `fetch_literature.py`, `run_momentum_budget_audit.py`, `build_t1_audit.py`,
  `build_evidence_pack.py`, `check_evidence_pack.py` — 全部可复现脚本

## 复现

```bash
python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/fetch_literature.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/run_momentum_budget_audit.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_t1_audit.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_evidence_pack.py
python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/check_evidence_pack.py
```

## 结论摘要（honest）

- 精确非定常 Stokes 参考四路独立复算一致：`C_I(β=100)=1.159635651277283`，
  声明取整值 1.1596 的取整误差 3.07e-5，不影响判据。
- β/KC/直径/盒约束与估计算法口径均有公式与代码/JSON 锚；β 由 D_area/D_halfway
  口径变化只让参考变 ≤0.43%，直径约定让 C_I 变约 7.6%，均无法解释 30.4% 偏差。
- 估计器与力积分自洽：E1 wet-node 与 legacy 差 1.8e-15；E1 与独立动量收支
  F=a(t)N_fluid−dP/dt 在 D=8/12 上一致到 0.22%/0.17%。
- 生产主量 C_I(E1,D_halfway)=1.5121480190，vs 1.1596 误差 30.4026%；
  **是否 <3%：否**；verdict 维持 honest **FAIL**，未改参考/容差。
