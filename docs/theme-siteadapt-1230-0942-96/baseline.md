# T14 retest executor escaped-descendant audit

- Schema: `siteadapt-t14-retest-escape-audit/1`
- Baseline ref: `30d354e48`
- Baseline commit: `30d354e485b1481324438f760b14acaa9094e0e3`
- Current commit: `30d354e485b1481324438f760b14acaa9094e0e3`
- Baseline escaped: 4/4
- Current escaped: 4/4
- Fixed contract: `False`

| variant | baseline alive | current alive | current rc | current timed_out | current elapsed_s |
|---|---:|---:|---:|---:|---:|
| `detached_hold` | True | True | -9 | True | 0.252455 |
| `doublefork_hold` | True | True | -9 | True | 0.252272 |
| `detached_close` | True | True | -9 | True | 0.252685 |
| `normal_exit` | True | True | 0 | False | 0.065076 |

The liveness reference is the operating-system process table plus the child exit status; this is an infrastructure check, not a physical benchmark.

Disposition: implementation complete, pending independent verification.
