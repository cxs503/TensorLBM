# SME application benchmark deadline evidence

## Result

- Legacy hang reproduced: `True`
- Checks: `9/9`
- Source SHA-256: `0a533785f5786968727906a9868361d141d8e8e109564ccd8322a82299aa7648`

| probe | rc | internal elapsed (s) | reported | timed_out | survivors | descendant alive |
|---|---:|---:|---:|---|---|---:|
| hang_all | 1 | 0.311442 | 0 | True | 0 | False |
| report_then_hang | 1 | 0.311561 | 1 | True | 0 | False |
| ignore_sigterm | 1 | 0.562343 | 0 | True | 0 | False |
| escape_descendant | 1 | 0.572671 | 0 | True | 0 | False |

## Interpretation limits

The probe processes are real children; no numerical result is mocked. The legal comparison excludes timing and peak-RSS fields and checks the deterministic benchmark summary only. This is implementation evidence pending independent review, not an engineering acceptance verdict.
