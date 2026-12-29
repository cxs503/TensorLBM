# X47 — LBM-SUBOFF-BENCH 跨工件一致性与溯源门

- 总结：**FAIL**；数值一致性 **True**；元数据一致性 **False**。
- 检查：45 PASS / 8 FAIL；blocking 0，major 8。
- 运行：4 个，其中主锚 3 个。
- 方法：只读复算原始 `ct_time_series`、AFF-1 参考 C_T、M1 误差与 verdict 字段；不执行求解器。

## 逐运行结果

| run | post-warmup mean | published primary | rel diff | reference rel diff | error rel diff | warmup consistent |
|---|---:|---:|---:|---:|---:|---|
| S0-A1 | 0.08798992992151565 | 0.08798992992151564 | 1.5772018252762588e-16 | 0.0 | 1.6840097691926353e-16 | False |
| S0-A3 | 0.08563190567904631 | 0.08563190567904623 | 9.723797010774894e-16 | 0.0 | 1.1524868439127808e-15 | False |
| S0-A5 | 0.06571920015332022 | 0.0657192001533202 | 4.223358706569206e-16 | 0.0 | 4.106729256960228e-16 | False |
| S0-A1-G0 | 0.09302989085006456 | 0.09302989085006451 | 5.967023149658929e-16 | 0.0 | 6.358353067359297e-16 | False |

## Findings

### S0-A1:runner_window_metadata — major / FAIL

Ct_sim_cv is a trailing-window mean, but averaging_window describes it as covering the whole series

```json
{
  "claim": "whole series (documented as post-warmup - defect)",
  "full_series_mean": 0.107665883929329,
  "full_series_rel_diff": 0.37767885509712684,
  "published_ct_sim_cv": 0.07815020425913304,
  "trailing_window_mean": 0.07815020425913297,
  "trailing_window_n": 300
}
```

### S0-A1:warmup_provenance — major / FAIL

warmup_steps conflicts with the window_start_steps used for the post-warmup mean

```json
{
  "averaging_window_warmup_steps": 600,
  "averaging_window_window_start_steps": 600,
  "raw_meta_warmup_steps": 0,
  "raw_meta_window_start_steps": 600,
  "top_level_warmup_steps": 0
}
```

### S0-A3:runner_window_metadata — major / FAIL

Ct_sim_cv is a trailing-window mean, but averaging_window describes it as covering the whole series

```json
{
  "claim": "whole series (documented as post-warmup - defect)",
  "full_series_mean": 0.10644512577637508,
  "full_series_rel_diff": 0.4206897626857438,
  "published_ct_sim_cv": 0.07492496150260548,
  "trailing_window_mean": 0.07492496150260543,
  "trailing_window_n": 300
}
```

### S0-A3:warmup_provenance — major / FAIL

warmup_steps conflicts with the window_start_steps used for the post-warmup mean

```json
{
  "averaging_window_warmup_steps": 600,
  "averaging_window_window_start_steps": 600,
  "raw_meta_warmup_steps": 0,
  "raw_meta_window_start_steps": 600,
  "top_level_warmup_steps": 0
}
```

### S0-A5:runner_window_metadata — major / FAIL

Ct_sim_cv is a trailing-window mean, but averaging_window describes it as covering the whole series

```json
{
  "claim": "whole series (documented as post-warmup - defect)",
  "full_series_mean": 0.09648005418363084,
  "full_series_rel_diff": 1.689319762968888,
  "published_ct_sim_cv": 0.035875263147258175,
  "trailing_window_mean": 0.035875263147258155,
  "trailing_window_n": 300
}
```

### S0-A5:warmup_provenance — major / FAIL

warmup_steps conflicts with the window_start_steps used for the post-warmup mean

```json
{
  "averaging_window_warmup_steps": 600,
  "averaging_window_window_start_steps": 600,
  "raw_meta_warmup_steps": 0,
  "raw_meta_window_start_steps": 600,
  "top_level_warmup_steps": 0
}
```

### S0-A1-G0:runner_window_metadata — major / FAIL

Ct_sim_cv is a trailing-window mean, but averaging_window describes it as covering the whole series

```json
{
  "claim": "whole series (documented as post-warmup - defect)",
  "full_series_mean": 0.07814599793050915,
  "full_series_rel_diff": 0.3010686400886671,
  "published_ct_sim_cv": 0.11180782894106057,
  "trailing_window_mean": 0.11180782894106053,
  "trailing_window_n": 400
}
```

### S0-A1-G0:warmup_provenance — major / FAIL

warmup_steps conflicts with the window_start_steps used for the post-warmup mean

```json
{
  "averaging_window_warmup_steps": 600,
  "averaging_window_window_start_steps": 600,
  "raw_meta_warmup_steps": 0,
  "raw_meta_window_start_steps": 600,
  "top_level_warmup_steps": 0
}
```

## 输入工件身份

| path | SHA-256 | bytes |
|---|---|---:|
| benchmarks/LBM-SUBOFF-BENCH/case.json | 2ce4473a47e6df99020ab32c343fb1174de71eaa2327c6b724eaee4ef3579414 | 17702 |
| benchmarks/LBM-SUBOFF-BENCH/results.json | 253c14cd1d7ede9be644ca32c2eb39d5cbdbb2bda597fd1585db3ae29b4c96bd | 39794 |
| benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json | ec24955b6c4d1fa9995203c021bd0d3f682f6f6aa4445d6d3f269ed0cf0c6b19 | 345118 |
| benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json | d02f0dc63861dd593a38205ac514d8fb1979f4fb59adfbd22c0aec389a5bfb70 | 388500 |
| benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json | 232288dbd4357660418c066c0f4702999ec8ad13ee762677792e71e332f0f191 | 389093 |
| benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json | 7606f6d151bff591551e8685b29eb7fb02da970e588cb0eff0ff6c02351f9a63 | 390072 |
| benchmarks/LBM-SUBOFF-BENCH/verdict.json | 1da4d2cf0c3b692b9e19d96437b8641ab9f57828fc073d31fcdea64980d5d44f | 4201 |

## 对抗式复核

- 独立性限制：本审计由执行同一任务的智能体完成；未由异模型或外部人员复核。输入 SHA-256 提供精确工件身份，但不能替代独立复算。
- 已检查：53 项机器检查，覆盖原始序列完整性、后热身均值、参考 C_T、M1 误差/门标志、verdict 字段、warmup 溯源与 AFF-8 参考隔离。
- 未运行：任何求解器步、物理精度验证、协议§4 定常判定、原始文献重转录、远端算力与并发/权限测试；这些项目不得视为 passed。
- 过度声明：失败的 major 检查表明现有元数据把尾窗均值写成全序列均值，并让 warmup_steps 与实际窗口起点冲突；数值主值可复算不等于这些元数据正确。

## 处置与修复建议

- approve with notes：主锚数值链内部可复算，但必须修正 major 元数据溯源问题后再作为下游输入。
- 将 `warmup_steps` 与 `window_start_steps` 统一为实际后热身边界（当前为 600），或删除歧义字段并保留单一窗口定义。
- 将 `runner_mean_covers` 改为 trailing stationarity window，或明确记录 `stationarity.sample_count` 对应的原始样本区间。
- 在基准生成流程中加入本工具作为回归门，防止元数据与数值窗口再次漂移。

## 范围与限制

- Static consistency audit only; no solver step is executed and no stationarity claim is made.
- The audit verifies internal reproducibility against in-repository artifacts, not primary-source transcription or physical accuracy.
- A passing numerical check does not override the separate protocol stationarity requirements.
