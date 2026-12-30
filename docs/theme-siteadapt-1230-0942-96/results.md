# T14 retest executor escaped-descendant audit

- Schema: `siteadapt-t14-retest-escape-audit/1`
- Baseline ref: `30d354e48`
- Baseline commit: `30d354e485b1481324438f760b14acaa9094e0e3`
- Current commit: `0706b0b41756caecb6ace22b1de90b84d4208ec1`
- Baseline escaped: 4/4
- Current escaped: 0/4
- Fixed contract: `True`

| variant | baseline alive | current alive | current rc | current timed_out | current elapsed_s |
|---|---:|---:|---:|---:|---:|
| `detached_hold` | True | False | 124 | True | 0.273641 |
| `doublefork_hold` | True | False | 124 | True | 0.273964 |
| `detached_close` | True | False | 124 | True | 0.27367 |
| `normal_exit` | True | False | 0 | False | 0.085637 |

The liveness reference is the operating-system process table plus the child exit status; this is an infrastructure check, not a physical benchmark.

Disposition: implementation complete, pending independent verification.
