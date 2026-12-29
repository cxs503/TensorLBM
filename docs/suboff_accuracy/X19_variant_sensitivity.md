# X19 — variant-aware SUBOFF geometric sensitivity audit

## Scope and method

This note challenges the analytic leg of the earlier X12 sensitivity table. The mother-hull area helper reads only `r_over_l`; the production hull-form axes also apply an inverse-frame axial map.  X19 integrates those variants with graded conical frustums, checks 4000/8000-panel convergence and mother parity, then reuses X12 raw `fx0`/`fx1` summaries with the corrected area. No flow-solver step, stationarity test, or experimental-accuracy claim is made.

## Analytic variant sensitivity

Elasticities are central differences at `h_rel=0.001`; all other predeclared step sizes are retained in the JSON evidence.

| L | axis | area elasticity | volume elasticity | area convergence |
|---:|---|---:|---:|---:|
| 60 | r_over_l | 1.020605962 | 2.000000000 | 1.389e-08 |
| 60 | l_over_d_mult | -0.839072563 | -1.737282575 | 3.035e-08 |
| 60 | nose_len_mult | -0.051732640 | -0.082890987 | 7.086e-07 |
| 60 | stern_len_mult | -0.129801276 | -0.179828862 | 2.300e-08 |

The three hull-form axes are not area-invariant.  The largest absolute hull-form area elasticity is 0.840366306; the worst area quadrature convergence error is 7.086e-07; the worst mother-helper parity error is 7.056e-09.

## X12 raw-force recomputation

Only the wetted-area denominator changes.  The force rows remain the previously recorded start-up-transient diagnostics and remain `not_stationary`.

| row | S1/S0 - 1 (%) | published elasticity | variant elasticity | sign flip |
|---|---:|---:|---:|---|
| u_in_p1pct | 0.000000 | -0.399989215 | -0.399989215 | no |
| re_p10pct | 0.000000 | -0.071378530 | -0.071378530 | no |
| eps_m20pct | 0.000000 | 1.702544031 | 1.702544031 | no |
| r_over_l_p1pct | 1.020888 | -0.829080157 | -0.829080162 | no |
| l_over_d_p1pct | -0.832342 | -0.303443929 | 0.533337233 | yes |
| nose_len_p1pct | -0.051698 | -0.009156554 | 0.042563308 | yes |
| stern_len_p1pct | -0.129761 | -0.015331904 | 0.114577950 | yes |

The largest relative change in an X12 C_T elasticity is 847.317%.  Sign flips: `l_over_d_p1pct`, `nose_len_p1pct`, `stern_len_p1pct`.

## Findings and disposition

- **Major — unsupported zero-elasticity claim.**  The earlier analytic table reported exact zero for `l_over_d_mult`, `nose_len_mult`, and `stern_len_mult`. Those zeros follow from the mother-only helper's signature, not from the production variant geometry.  Request correction of that claim and any ranking that reused it.
- **Major — normalization changes the diagnostic conclusion.**  With the variant area denominator, the three hull-form C_T elasticities change sign. The force data themselves are not rejected; the normalization interpretation is.
- **Minor — physical accuracy remains unestablished.**  X12 force rows are short, non-stationary micro-smokes.  X19 does not promote them to valid C_T values or to an optimization recommendation.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x19_variant_sensitivity.py \
  --x12-extract docs/suboff_accuracy/X19_x12_raw_extract.json \
  --out docs/suboff_accuracy/X19_variant_sensitivity.json \
  --markdown docs/suboff_accuracy/X19_variant_sensitivity.md
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x19_test_variant_sensitivity.py
```

Status: pending independent review.
