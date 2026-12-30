# SME application benchmark deadline evidence

## Result

- Legacy hang reproduced: `True`
- Checks: `9/9`
- Source SHA-256: `745f5909dc9fd3339db916e2265a642f1a023808918731b2dabe62ec7e4e41a4`

| probe | rc | internal elapsed (s) | reported | timed_out | survivors | descendant alive |
|---|---:|---:|---:|---|---|---:|
| hang_all | 1 | 0.310411 | 0 | True | 0 | False |
| report_then_hang | 1 | 0.311299 | 1 | True | 0 | False |
| ignore_sigterm | 1 | 0.560745 | 0 | True | 0 | False |
| escape_descendant | 1 | 0.571308 | 0 | True | 0 | False |

## Interpretation limits

The probe processes are real children; no numerical result is mocked. The legal comparison excludes timing and peak-RSS fields and checks the deterministic benchmark summary only. This is implementation evidence pending independent review, not an engineering acceptance verdict.
