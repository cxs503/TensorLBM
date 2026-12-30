# X219 — scale-invariance audit of X213

- Reviewed target commit: `3dd4cedec5dea3e88a5d5bf2b0e014f5c971db67`
- Preregistration: `2026-12-30T17:30:04.308576+00:00`
- Scope: deterministic local arrays; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X59 is an in-repository reference.

## Result

X213 falsely accepted **12/12** low-scale non-stationary cases; X59 rejected **12/12**. X219 rejected **12/12** and accepted **6/6** legal controls.

## Severity-ranked findings

### F1 — HIGH: X213 accepts non-stationary low-scale series because X201 uses absolute scale guards

- Evidence: All 12 predeclared positive-scale waveforms return stationary=True in X213 while X59 rejects all 12.
- Affected scope: Any stationarity evidence with small positive C_T units or rescaled data can bypass the percentage criteria.
- Remediation: Normalize the positive series by its maximum before evaluating relative metrics, or replace absolute guards with scale-invariant arithmetic.

### F2 — MEDIUM: X213 canonical regression decisions do not establish scale invariance

- Evidence: The six existing canonical decisions agree, but none probes the absolute 1e-15 guard boundary.
- Affected scope: Regression tests can remain green while a whole class of relative waveforms is misclassified.
- Remediation: Add paired-scale controls that preserve the relative waveform and require identical verdicts.

## Mutation evidence

| Case | X213 | X59 | X219 | X213 CI95 % | X219 CI95 % |
|---|---:|---:|---:|---:|---:|
| `symmetric_12_scale_1e-18` | True | False | False | 0.0 | 10.8369 |
| `symmetric_12_scale_1e-20` | True | False | False | 0.0 | 10.8369 |
| `symmetric_12_scale_1e-22` | True | False | False | 0.0 | 10.8369 |
| `symmetric_12_scale_1e-25` | True | False | False | 0.0 | 10.8369 |
| `symmetric_8_scale_1e-18` | True | False | False | 0.0 | 20.7146 |
| `symmetric_8_scale_1e-20` | True | False | False | 0.0 | 20.7146 |
| `symmetric_8_scale_1e-22` | True | False | False | 0.0 | 20.7146 |
| `symmetric_8_scale_1e-25` | True | False | False | 0.0 | 20.7146 |
| `symmetric_16_scale_1e-18` | True | False | False | 0.0 | 11.1872 |
| `symmetric_16_scale_1e-20` | True | False | False | 0.0 | 11.1872 |
| `symmetric_16_scale_1e-22` | True | False | False | 0.0 | 11.1872 |
| `symmetric_16_scale_1e-25` | True | False | False | 0.0 | 11.1872 |

## Legal controls

| Control | X213 | X219 |
|---|---:|---:|
| `canonical_scale_1` | True | True |
| `canonical_scale_1e-18` | True | True |
| `canonical_scale_1e-25` | True | True |
| `canonical_float32` | True | True |
| `canonical_noncontiguous` | True | True |
| `canonical_stricter_min_blocks` | True | True |

## Normal-scale negative controls

| Control | X213 | X59 | X219 |
|---|---:|---:|---:|
| `symmetric_12_scale_1e+00` | False | False | False |
| `symmetric_8_scale_1e+00` | False | False | False |
| `symmetric_16_scale_1e+00` | False | False | False |

## Checks not run

- No solver step or physical C_T computation.
- No remote or GPU job.
- No full-repository test suite.
- No different-model independent review.
- No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.

## Disposition

**REQUEST_CHANGES_TO_X213_SCALE_GUARDS_BEFORE_REUSE**. X219 is a repair proposal only; no existing file or test assertion was modified.

This audit does not compute or validate a physical resistance coefficient and does not replace professional review.
