# SUBOFF mixed-precision AD baseline contract hardening

## 1. Case introduction

The runner compares FP64, FP32, and optional BF16 backward paths for the differentiable bare-hull SUBOFF chain. The FP64 row is the numerical reference for every mixed-precision row. The audited defect is that the runner previously allowed missing, duplicate, or non-first FP64 baselines and could exit with code 0 while emitting non-comparable evidence.

Micro case: `L=4`, `1` step, `Re=1000`, CPU, float64 forward storage, checkpoint enabled. This is a contract smoke case, not an engineering resistance prediction.

## 2. Method

- Predeclared 14 invalid mode strings and 6 valid mode plans.
- Added `parse_modes` before any `SuboffAdConfig` construction or rollout.
- Contract: non-empty, unique, supported entries; exactly one `float64`; baseline first.
- Refactored the runner to return JSON-ready rows with explicit `baseline_mode`, `comparison_reference`, and `is_baseline`.
- Ran two real micro comparisons and 23 new pytest cases; ran 28 related mixed/GEMM AD tests.

## 3. Results

| quantity | pre-fix | post-fix | reference qualification |
|---|---:|---:|---|
| invalid plans accepted with rc=0 | 5/14 | 0/14 | CLI contract, not physics |
| invalid plans rejected before solver | not enforced | 14/14 | direct parser and no-call tests |
| valid plans accepted in order | n/a | 6/6 | parser contract |
| real micro comparisons with explicit reference | n/a | 2/2 | same discrete solver, FP64 AD reference |

| micro plan | row | Cd | shape gradient | Cd abs error vs FP64 | gradient rel error vs FP64 |
|---|---|---:|---:|---:|---:|
| float64 | float64 | 1.167075085448e+02 | -5.700345325065e+01 | 0.000e+00 | 0.000e+00 |
| float64,float32 | float64 | 1.167075085448e+02 | -5.700345325065e+01 | 0.000e+00 | 0.000e+00 |
| float64,float32 | float32 | 1.167075085448e+02 | -5.700345288300e+01 | 0.000e+00 | 6.450e-09 |

## 4. Figure

![Baseline contract and micro gradient comparison](audit.png)

No field cloud map is included because this task audits an evidence-runner contract and performs only a one-step micro comparison; a flow-field cloud map would not test the baseline invariant.

## 5. Notes and limitations

- The combined regression command exceeded the 120-second local command limit after 36 passing dots; it was terminated and is not counted as a completed pass.
- The full `tests/test_suboff_ad.py` and `tests/test_suboff_ad_fp32_gradient.py` suites were not completed in this task.
- BF16 parsing is covered, but BF16 execution was not run because the micro environment has no supported BF16 backend.
- The FP64 AD row is a numerical reference for the same discrete objective. It is not a towing-tank or experimental reference.
- This task does not establish SUBOFF engineering acceptance and does not replace professional review or sign-off.

## 6. Error judgment

- FP32 shape-gradient relative error versus the FP64 AD baseline: 6.450e-09; **<3%: yes** for this micro case.
- SUBOFF resistance coefficient versus experiment: **not assessable**; no experimental reference was used and the one-step `L=4` case is not an engineering resistance calculation.
- Disposition: implementation complete, pending independent verification.
