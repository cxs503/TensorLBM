# X256 裸艇 A1 锚点定常性审计

## 任务描述
对 SUBOFF 裸艇 (S0) A1 锚点 (5.92 kn, Re_L=1.1647e7) 在 G1 网格下的 C_T 时间序列进行分段窗口分析，量化后验截断对 C_T 均值与 5% 门的影响，验证定常三件（均值/方差/趋势）是否满足协议 §4。

## 为什么值得做
基准案例 `benchmarks/LBM-SUBOFF-BENCH/case.json` 声明了 5% 门，但未明确后验截断对均值的影响。工程成熟化要求每个 C_T 带定常三件。本任务填补这一缺口。

## 去重说明
查阅 `themes/CLAIMS.jsonl` 与 `benchmarks/LBM-SUBOFF-BENCH/` 近 30 条提交，无重复。X244-X255 均为审计或参考值重算，本任务聚焦定常性诊断。

## 验收
- 输出 `docs/suboff_accuracy/X256_audit.json` 与 `docs/suboff_accuracy/X256_audit.md`
- 定常三件齐全，门判定明确
- 本地冒烟测试通过

## 预算
- 容器内：微型冒烟 (L=60, 100 步)
- 远端：G1 网格 Re=1.1647e7 算例 (投队列)
