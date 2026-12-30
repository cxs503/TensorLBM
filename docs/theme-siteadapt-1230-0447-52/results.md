# SME application benchmark deadline evidence

## Result

- Legacy hang reproduced: `True`
- Checks: `9/9`
- Source SHA-256: `682a9fb68cca6d142d5c8c3731649ba99881184ed1e890752f12f8e63bb2fb8f`

| probe | rc | internal elapsed (s) | reported | timed_out | survivors | descendant alive |
|---|---:|---:|---:|---|---|---:|
| hang_all | 1 | 0.311906 | 0 | True | 0 | False |
| report_then_hang | 1 | 0.311812 | 1 | True | 0 | False |
| ignore_sigterm | 1 | 0.561723 | 0 | True | 0 | False |
| escape_descendant | 1 | 0.573606 | 0 | True | 0 | False |

## Interpretation limits

The probe processes are real children; no numerical result is mocked. The legal comparison excludes timing and peak-RSS fields and checks the deterministic benchmark summary only. This is implementation evidence pending independent review, not an engineering acceptance verdict.
