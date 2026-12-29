# Scale-safe BF16 VJP error contract

## Scope

This probe audits the both-operand BF16 VJP reference used by mixed-precision AD experiments. It does not make a hardware performance claim.

## Metric findings

| case | old relative L2 | stable relative L2 | old normalized | stable normalized | log10 stable normalized |
|---|---:|---:|---:|---:|---:|
| tiny_relative_hypothesis | 1.0 | 1.0 | 1e-300 | 1.0000000000001308e-300 | -299.99999999999994 |
| huge_relative_control | 1.0 | 1.0 | 1e+300 | 9.99999999999869e+299 | 299.99999999999994 |
| tiny_normalized_scale | 1.0 | 1.0 | Infinity | 1e+200 | 200.0 |
| huge_normalized_scale | 1.0 | 1.0 | 0.0 | 0.0 | -400.0 |

The preregistered hypothesis that the old relative-L2 metric reports zero for a wrong `1e-300` gradient was **falsified**: both metrics report `1.0`. The reproduced defect is instead in the normalized product scale: the old metric reports infinity for a tiny operand scale and zero for a huge operand scale. Normalized scale defects reproduced: `1/1`.

## Fail-closed domain gate

| case | target | value | accumulation | expected | observed | pass |
|---|---|---:|---|---|---|:---:|
| a_overflow | a | 1e+300 | fp64 | ValueError | ValueError | True |
| x_overflow | x | 1e+300 | fp64 | ValueError | ValueError | True |
| a_inf | a | Infinity | fp64 | ValueError | ValueError | True |
| x_nan | x | NaN | fp64 | ValueError | ValueError | True |
| a_underflow | a | 1e-300 | fp64 | ValueError | ValueError | True |
| x_underflow | x | 1e-300 | fp64 | ValueError | ValueError | True |
| a_subnormal_bound | a | 1e-40 | fp64 | ValueError | ValueError | True |
| x_subnormal_bound | x | 1e-40 | fp64 | ValueError | ValueError | True |
| g_overflow | g | 1e+300 | fp64 | ValueError | ValueError | True |
| g_underflow | g | 1e-300 | fp64 | ValueError | ValueError | True |
| fp32_accumulation_overflow | product | 3e+38 | fp32 | RuntimeError | RuntimeError | True |
| fp32_accumulation_overflow_large | product | 2e+38 | fp32 | RuntimeError | RuntimeError | True |

Rejected invalid cases: `12/12`.

## Normal controls

| case | shape | terms | accumulation | forward | da | dx | pass |
|---|---|---:|---|---|---|---|:---:|
| control_1 | [4, 19, 64] | 1 | fp64 | True | True | True | True |
| control_2 | [19, 29, 216] | 2 | fp64 | True | True | True | True |
| control_3 | [19, 4, 256] | 2 | fp32 | True | True | True | True |
| control_4 | [3, 5, 7] | 3 | fp64 | True | True | True | True |
| control_5 | [1, 1, 1] | 1 | fp32 | True | True | True | True |
| control_6 | [19, 19, 216] | 3 | fp32 | True | True | True | True |

Bitwise-equal normal controls: `6/6`.

## Interpretation and limitations

- The checked wrapper enforces the stated BF16 relative-error precondition elementwise; it intentionally rejects out-of-domain values instead of rescaling them.
- FP32 accumulation has a separate finiteness check because BF16-representable operands can still overflow an FP32 product.
- The stable normalized metric retains a log10 value when the ratio itself underflows.
- Independent review is pending.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/theme_adapp_1229_2240_74_bf16_error_contract.py --output docs/theme_adapp_1229_2240_74/results.json --markdown docs/theme_adapp_1229_2240_74/REPORT.md
PYTHONPATH=src:. python3 tools/theme_adapp_1229_2240_74_bf16_error_contract.py --check docs/theme_adapp_1229_2240_74/results.json
PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1229_2240_74_bf16_error_contract.py
```
