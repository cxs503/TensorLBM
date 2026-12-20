# mission 33635 — W97 T1 振荡圆柱 Stokes 参考/几何/估计器审计+文献

目标工件：`benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/data/t1_reference_audit.json`、
`benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/evidence_pack.md`（详见该目录 README）。

## 判据逐项

1. **参考独立复算一致** — 四路（scipy kv、mpmath 50dps、30 项渐近级数、
   积分表示）最大 |ΔC_I| = 6.78e-17 ≤ 1e-12；β=100 精确值
   C_I = 1.159635651277283，声明 1.1596 取整相对差 3.07e-5。PASS。
2. **每个口径有公式/原文锚** — β、KC、Re、Stokes k/δ、直径（D_input/D_area/
   D_halfway）、盒约束、拟合窗/谐波模型、惯性系数定义均给出公式与
   `src/tensorlbm/...` 行号或 case.json JSON 指针；锚点全部可解析。PASS。
3. **文献 ≥5 篇含引句** — 10 篇（9 篇 Crossref/OpenAlex 摘要原文 + Stokes
   1851 标题/公式锚），逐条给出定量对话数字；来源 DOI/API 记录在
   `data/literature_records.json`。PASS。
4. **evidence_pack 机检 100%** — `check_evidence_pack.py` 23/23 通过
   （`data/evidence_pack_check.json`, pass_fraction=1.0, status=PASS_100）。PASS。

## 关键结论

- 主量 C_I(E1,D_halfway,D=24)=1.5121480190 vs 1.1596 → 30.4026%；**是否 <3%：否**；
  honest FAIL 维持，未改参考值/容差/几何约定/拟合窗。
- 参考算术、β/KC/直径/盒口径、E1 估计器、Guo 力积分、动量收支均审计通过；
  排除这些作为 30.4% 偏差的解释。
- 局限：生产 D=24 trace 未入库（动量收支审计在 D=8/12 同代码路径上）；精确
  Stokes 为线性无界小 KC 解，生产点 Re=100/KC=1/box=12D 超出其严格假设；
  生产窗一阶谐波拟合残差 15.1%（非线性/历史成分），盒=8D 仍 +10.67%。

## 验证命令（本地已跑）

```bash
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/run_momentum_budget_audit.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_t1_audit.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_evidence_pack.py
python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/check_evidence_pack.py
pytest -q tests/test_m33635_osc_cyl_stokes_audit.py
```
