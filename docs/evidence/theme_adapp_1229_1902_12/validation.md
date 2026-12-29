# theme-adapp-1229-1902-12: validation summary

## Commands

```text
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1229_1902_12_rate_domain.py tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py tests/test_gemm_step.py tests/test_differentiable_step_equivalence.py
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_1902_12_rate_domain.py --output work/after.json --markdown work/after.md --require-fixed
```

## Test result

- return code: 0
- passed: 155
- warnings: 3
- duration: 12.94 s

## Tool result

- return code: 0
- invalid fail-closed: 42/42
- invalid silently accepted: 0
- valid AD/FD pass: 21/21
- maximum AD/FD relative error: 1.195e-07
- contract pass: True

## Local versus independent worker

| metric | local | independent worker |
|---|---:|---:|
| invalid fail-closed | 42/42 | 42/42 |
| valid AD/FD pass | 21/21 | 21/21 |
| max gradient relative error | 2.050e-07 | 1.195e-07 |

The independent worker confirms the contract. Raw logs are omitted because they contain runner-local paths; the sanitized command, return codes, counts, and machine-readable tool result are retained.
