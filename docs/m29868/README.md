# m29868 交差核验审计：m29451 CASE-MCMP-LAPLACE（TensorLBM）

审计单（board-audit）：核验 m29451（task_key=case-mcmp-laplace-r2-rework4，返修轮 4，succeeded，
PR #3204 并入 main）的验收三件套与基准判据，判级并落表。

## 结论

- **判级 L2**（独立功能实现：真代码 + 入口 + 真实运行工件），**不达 L4**（基准验证）。
- 理由：m29451 自身交付（QUICK v2 运行）对算例池判据（Δp=σ/R，<5%）honest FAIL
  （cross-route 9.52%、逐半径 σ 离散 25%、r2=-0.15）；mission 自带 checks 字段同判 FAIL。
- **verdict id=1176** 已落 tensor_maturity_verdicts（repo=TensorLBM, scope=m29451 CASE-MCMP-LAPLACE,
  level=2, verdict_by=board-audit），待 maturity_gate 自动裁定（预期 reopened=返修）。

## 关键取证

| 项 | 结果 |
|---|---|
| run_artifacts | 真实存在（summary.json/hero_fields.npz/hero_profile.json/round3_closed_virial.json），审计员独立复算逐位一致 |
| benchmark ref vs got | tensor_benchmark_cases 无 CASE-MCMP-LAPLACE 行（0 行）；回落 feature_ledger 算例池总账（<5%）；m29451 交付 FAIL |
| repro_cmd | `python benchmarks/case_pool/mcmp_laplace/run_case_v2.py --quick` 可执行（exit=0，~2min，bit-identical） |
| tests | 21 passed（report integrity G1-G4 + closed virial + anchor gate） |
| 双工件状态 | m29451 工作树=QUICK v2（FAIL）；origin/main=全协议 round-3（2026-11-13，Laplace 律 2.54% PASS），系治理合并 #3190 恢复的历史工件，非 m29451 产出 |

## 文件

- `report.md` — 论文级审计报告（六要素，数字程序化注入自两份 summary.json，零手抄）
- `verdict.json` — 机器可读判级证据（三件套逐项 + 判级理由 + 差异清单）
- `figures/fig1_laplace_full_protocol.png` — 全协议 round-3 Laplace 律验证（对照用，非 m29451 产出）
- `figures/fig2_m29451_quick_v2_fail.png` — m29451 QUICK v2 交付：hero 液滴场 + 判据 vs 容差

已发布平台报告：tensor_reports id=27212。
