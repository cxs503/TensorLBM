# X117 — hardened initial-field metrics for SUBOFF

Generated UTC: 2026-12-29T23:22:21.112217+00:00

## Scope and method

Static replay of four embedded X50 force histories plus synthetic adversarial probes; 0 solver steps, 0 remote jobs, no C_T accuracy claim

Both step columns must be dense, one-based, integer, matching, and finite. The period-2 decision uses the detrended-parity amplitude; the legacy projection and second difference are retained only as diagnostics. Entry requires five consecutive in-band samples. A support claim additionally requires a non-null sustained-entry comparison.

## Replayed X50 histories

| L | SHA matches | independent max rel diff | X50 metric max rel diff | flow-through | stationary | supports removal |
|---:|---:|---:|---:|---:|:---:|:---:|
| 12 | 2/2 | 5.15214017453e-16 | 0 | 0.4 | False | False |
| 20 | 2/2 | 4.02419435831e-16 | 0 | 0.24 | False | False |

| L | startup-L1 ratio | projection ratio (diagnostic) | second-difference ratio (diagnostic) | detrended-parity ratio (primary) | uniform sustained entry | rest sustained entry |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.901138805436 | 0.764472225975 | 0.603497511342 | 0.722357041046 | 69 | 68 |
| 20 | 0.854819166529 | 0.522058077745 | 0.325407294523 | 0.469199657989 | 60 | 60 |

## X57 defect reproduction and remediation

- Non-dense steps: X50 accepted = **True**; X117 rejected = **True**.
- Single-point touch: X50 first step = **1**; X117 first sustained step = **61**.
- Pure linear trend: X50 period-2 pass = **True**; X117 detrended ratio = **None** and support = **False**.
- Defects reproduced: **3/3**.

## Adversarial gate

Predeclared invalid-input and false-pass cases passed: **17/17**.

| case | expected | rejected | support | first touch | first sustained | pass |
|---|---|:---:|---:|---:|---:|:---:|
| shape_1d | reject | True | None | None | None | True |
| mismatched_shapes | reject | True | None | None | None | True |
| wrong_columns | reject | True | None | None | None | True |
| too_few_samples | reject | True | None | None | None | True |
| nonfinite_uniform | reject | True | None | None | None | True |
| nonfinite_rest | reject | True | None | None | None | True |
| complex_uniform | reject | True | None | None | None | True |
| nondense_uniform_steps | reject | True | None | None | None | True |
| nondense_rest_steps | reject | True | None | None | None | True |
| differing_step_columns | reject | True | None | None | None | True |
| noninteger_uniform_step | reject | True | None | None | None | True |
| zero_common_tail | reject | True | None | None | None | True |
| overflow_metric | reject | True | None | None | None | True |
| pure_linear_trend_false_pass | block_false_pass | False | False | 33 | 33 | True |
| single_touch_not_sustained | correct_metric | False | False | 1 | 61 | True |
| no_sustained_entry | block_false_pass | False | False | None | None | True |
| constant_zero_transient | block_false_pass | False | False | 1 | 1 | True |

## Decision and limits

- History SHA matches: **4/4**.
- Maximum independent recompute relative difference: **5.15214017453e-16** (gate <=1e-12).
- Maximum comparison to mapped X50 metrics: **0**.
- Not stationary: **2/2**; supporting transient removal: **0/2**.
- No solver step, field solution, remote job, stationarity triple, grid study, or experimental C_T comparison was performed.
- The result is limited to the four archived L=12/20, Re=1000, 80-step histories and the synthetic probes.

Disposition: X117 delivers a replacement API that corrects the three X57 metric defects without changing the X50 negative micro-run conclusion; caller migration and physical drag accuracy remain untested. Status: pending independent review.
