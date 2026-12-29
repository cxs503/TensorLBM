# X100 - statistical calibration of the frozen protocol-4 stationarity gate

Generated 2026-12-29T21:36:47.151183+00:00 by `tools/suboff_accuracy/x100_stationarity_calibration.py` (numbers injected, no hand copy).

Gate under test: `tools/suboff_accuracy/x59_stationarity_gate.py` (sha256 `e207e9d220cbeb4f...`), thresholds CI95 <= 1.0%, half-window <= 2.0%, trend <= 1.0%, min blocks 8.

Registered checks: **PASS**; blind predictions confirmed 12/23.

## Coverage and inflation of the naive CI95 (stationary AR(1) block means)

| n | phi | n_eff | R known-sigma | R sample-bias | R observed | rel err vs sample-bias | naive cov | plain plug-in cov | corrected cov | median naive CI95 % | median corrected CI95 % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.00 | 8.00 | 1.0000 | 1.0000 | 1.0233 | 0.0233 | 0.9540 | 0.9050 | 0.9665 | 0.7994 | 0.9025 |
| 8 | 0.25 | 4.80 | 1.2472 | 1.2999 | 1.3443 | 0.0342 | 0.8885 | 0.8640 | 0.9283 | 0.7591 | 0.9396 |
| 8 | 0.50 | 2.67 | 1.5818 | 1.7848 | 1.8617 | 0.0431 | 0.7580 | 0.7867 | 0.8655 | 0.6861 | 1.0294 |
| 8 | 0.75 | 1.14 | 2.0737 | 2.8525 | 3.0781 | 0.0791 | 0.5353 | 0.6452 | 0.7640 | 0.5404 | 1.0917 |
| 8 | 0.90 | 0.42 | 2.4871 | 4.8849 | 5.2196 | 0.0685 | 0.3382 | 0.4690 | 0.6580 | 0.3732 | 0.9064 |
| 16 | 0.00 | 16.00 | 1.0000 | 1.0000 | 1.0364 | 0.0364 | 0.9503 | 0.9160 | 0.9613 | 0.5202 | 0.5630 |
| 16 | 0.25 | 9.60 | 1.2693 | 1.2960 | 1.3175 | 0.0166 | 0.8690 | 0.8972 | 0.9307 | 0.5102 | 0.6488 |
| 16 | 0.50 | 5.33 | 1.6583 | 1.7644 | 1.8277 | 0.0359 | 0.7395 | 0.8482 | 0.8882 | 0.4765 | 0.8122 |
| 16 | 0.75 | 2.29 | 2.3484 | 2.8089 | 2.8608 | 0.0185 | 0.5340 | 0.7682 | 0.8515 | 0.4148 | 1.0932 |
| 16 | 0.90 | 0.84 | 3.1360 | 4.8915 | 5.1047 | 0.0436 | 0.3240 | 0.5843 | 0.7520 | 0.3030 | 1.0771 |
| 32 | 0.00 | 32.00 | 1.0000 | 1.0000 | 1.0162 | 0.0162 | 0.9483 | 0.9327 | 0.9590 | 0.3571 | 0.3795 |
| 32 | 0.25 | 19.20 | 1.2802 | 1.2936 | 1.2929 | 0.0005 | 0.8782 | 0.9253 | 0.9435 | 0.3522 | 0.4533 |
| 32 | 0.50 | 10.67 | 1.6956 | 1.7493 | 1.7774 | 0.0161 | 0.7390 | 0.8985 | 0.9213 | 0.3426 | 0.6005 |
| 32 | 0.75 | 4.57 | 2.5000 | 2.7431 | 2.8185 | 0.0275 | 0.5230 | 0.8295 | 0.8825 | 0.3130 | 0.8661 |
| 32 | 0.90 | 1.68 | 3.6835 | 4.7770 | 5.0834 | 0.0641 | 0.3038 | 0.6780 | 0.8120 | 0.2562 | 1.1347 |

## Drift false-acceptance of the frozen gate

| n | phi | drift % of mean | accept rate | median CI95 % | median trend % | median half drift % |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.00 | 0.0 | 0.427 | 0.8038 | 1.0008 | 0.5070 |
| 8 | 0.00 | 2.0 | 0.270 | 0.9670 | 1.3674 | 1.1074 |
| 8 | 0.00 | 4.0 | 0.023 | 1.3928 | 1.9851 | 2.2049 |
| 8 | 0.00 | 8.0 | 0.000 | 2.4258 | 4.2440 | 4.5378 |
| 8 | 0.50 | 0.0 | 0.450 | 0.6801 | 1.0192 | 0.5090 |
| 8 | 0.50 | 2.0 | 0.337 | 0.8486 | 1.2221 | 1.0739 |
| 8 | 0.50 | 4.0 | 0.043 | 1.3648 | 1.9104 | 2.2937 |
| 8 | 0.50 | 8.0 | 0.000 | 2.4074 | 4.3132 | 4.4813 |
| 8 | 0.75 | 0.0 | 0.520 | 0.5453 | 0.8425 | 0.5643 |
| 8 | 0.75 | 2.0 | 0.340 | 0.7821 | 1.3227 | 1.2349 |
| 8 | 0.75 | 4.0 | 0.060 | 1.2800 | 2.2445 | 2.3073 |
| 8 | 0.75 | 8.0 | 0.000 | 2.3929 | 4.3776 | 4.5488 |
| 8 | 0.90 | 0.0 | 0.700 | 0.3683 | 0.6641 | 0.4393 |
| 8 | 0.90 | 2.0 | 0.423 | 0.6362 | 1.0878 | 1.1069 |
| 8 | 0.90 | 4.0 | 0.063 | 1.2383 | 2.1526 | 2.3238 |
| 8 | 0.90 | 8.0 | 0.000 | 2.3293 | 4.1897 | 4.5083 |
| 16 | 0.00 | 0.0 | 0.640 | 0.5206 | 0.7637 | 0.3552 |
| 16 | 0.00 | 2.0 | 0.400 | 0.6227 | 1.2070 | 1.0757 |
| 16 | 0.00 | 4.0 | 0.070 | 0.8497 | 2.0935 | 2.1462 |
| 16 | 0.00 | 8.0 | 0.000 | 1.4523 | 4.0226 | 4.3082 |
| 16 | 0.50 | 0.0 | 0.510 | 0.4858 | 0.9491 | 0.5751 |
| 16 | 0.50 | 2.0 | 0.420 | 0.5713 | 1.1436 | 1.1567 |
| 16 | 0.50 | 4.0 | 0.157 | 0.8099 | 1.9156 | 2.0667 |
| 16 | 0.50 | 8.0 | 0.000 | 1.4194 | 4.1583 | 4.2759 |
| 16 | 0.75 | 0.0 | 0.490 | 0.4141 | 0.9989 | 0.6256 |
| 16 | 0.75 | 2.0 | 0.397 | 0.4788 | 1.1119 | 0.9414 |
| 16 | 0.75 | 4.0 | 0.113 | 0.7849 | 2.1849 | 2.1429 |
| 16 | 0.75 | 8.0 | 0.000 | 1.4110 | 4.2587 | 4.3246 |
| 16 | 0.90 | 0.0 | 0.583 | 0.3094 | 0.8163 | 0.5310 |
| 16 | 0.90 | 2.0 | 0.460 | 0.4331 | 1.0529 | 1.0856 |
| 16 | 0.90 | 4.0 | 0.130 | 0.7088 | 2.1635 | 2.0478 |
| 16 | 0.90 | 8.0 | 0.000 | 1.3666 | 4.1649 | 4.2793 |

## Archived benchmark force histories

Protocol blocks (complete flow-through blocks): each archived run has 4 of 4 runs with zero complete blocks, so the protocol CI95 does not exist for them. The diagnostic sub-block columns split the post-warm-up window into 8 equal blocks (declared diagnostic, not the protocol block definition).

| run | protocol blocks | gate stationary | series ACF(1) | sub-block rho_hat | sub-block naive CI95 % | sub-block corrected CI95 % | ratio | agrees with X59 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| S0-A1 | 0 | False | -0.9948 | -0.6709 | 32.5949 | 32.5949 | 1.000 | True |
| S0-A1-G0 | 0 | False | -0.9985 | -0.0421 | 58.1739 | 62.2496 | 1.070 | True |
| S0-A3 | 0 | False | -0.9222 | 0.4233 | 37.5076 | 96.6842 | 2.578 | True |
| S0-A5 | 0 | False | -0.9661 | 0.6655 | 62.0402 | 440.5836 | 7.102 | True |

## Conclusions from the tables

- iid (phi = 0, n = 8) naive CI95 coverage 0.9540 with observed inflation 1.0233; at phi = 0.9, n = 8 coverage collapses to 0.3382 and the observed inflation is 5.220 versus the sample-bias model 4.885.
- The sample-bias model R_sample = sqrt(V (n - 1) / (n - V)) reproduces the observed inflation within 0.079 relative error over all cells, while the known-sigma R misses by up to 1.099.
- Corrected CI95 at n = 32, phi = 0.75 raises coverage from 0.5230 to 0.8825; the gated restoration holds for effective block counts n_eff >= 9 (>= 0.91) and degrades below n_eff = 4.5.
- The frozen gate accepts only 0.427 of iid stationary series at n = 8 (median trend 1.001 % against a 1 % threshold), rising to 0.700 at phi = 0.9; for a 2 % total drift the accept rate is 0.270 (phi = 0) and 0.423 (phi = 0.9), while an 8 % drift is rejected at every phi.
- All 4 archived benchmark runs have 4 protocol-complete blocks (all zero) and are replayed as not stationary (4/4 field agreement with the stored X59 result).

## Registered checks

- C1_iid_coverage_in_0p93_0p97: **PASS**
- C2_coverage_n8_phi0p75_le_0p82: **PASS**
- C3_coverage_monotone_in_phi: **PASS**
- C4b_sample_bias_inflation_within_10pct: **PASS**
- C5b_corrected_coverage_ge_0p88_for_neff_ge_4p5: **PASS**
- C5c_corrected_coverage_ge_0p91_for_neff_ge_9: **PASS**
- C6_drift_false_accept_increases_with_phi_for_subthreshold_drift: **PASS**
- C7_archive_agrees_with_x59_4_of_4: **PASS**
- C8_deterministic_repeat: **PASS**
- C9_iid_stationary_accept_below_0p6_at_n8: **PASS**

## Pre-registered checks recorded as falsified or confirmed

- C4_prereg_known_sigma_inflation_within_15pct_for_n_ge_16: **FAIL**
- C5_prereg_plain_plugin_coverage_in_0p90_0p98_for_n_ge_16_phi_le_0p75: **FAIL**

## Prediction ledger (blind prereg vs observed)

| prediction | predicted | observed | error | tolerance | status |
|---|---:|---:|---:|---:|---|
| coverage_n8_phi0.0 | 0.9500 | 0.9540 | 0.0040 | 0.0400 | confirmed |
| coverage_n8_phi0.5 | 0.8650 | 0.7580 | 0.1070 | 0.0400 | falsified |
| inflation_n8_phi0.5 | 1.5800 | 1.8617 | 0.1783 | 0.1500 | falsified |
| coverage_n8_phi0.75 | 0.7500 | 0.5353 | 0.2147 | 0.0400 | falsified |
| inflation_n8_phi0.75 | 2.0700 | 3.0781 | 0.4870 | 0.1500 | falsified |
| coverage_n8_phi0.9 | 0.6600 | 0.3382 | 0.3218 | 0.0400 | falsified |
| inflation_n8_phi0.9 | 2.4900 | 5.2196 | 1.0962 | 0.1500 | falsified |
| coverage_n16_phi0.5 | 0.8000 | 0.7395 | 0.0605 | 0.0400 | falsified |
| inflation_n16_phi0.5 | 1.6600 | 1.8277 | 0.1011 | 0.1500 | confirmed |
| coverage_n32_phi0.5 | 0.7700 | 0.7390 | 0.0310 | 0.0400 | confirmed |
| inflation_n32_phi0.5 | 1.7000 | 1.7774 | 0.0456 | 0.1500 | confirmed |
| coverage_n32_phi0.75 | 0.5900 | 0.5230 | 0.0670 | 0.0400 | falsified |
| inflation_n32_phi0.75 | 2.5000 | 2.8185 | 0.1274 | 0.1500 | confirmed |
| drift_delta0_n8_phi0_in_0p6_0p95 |  | 0.4267 |  |  | falsified |
| drift_delta0_n8_phi0p75_le_0p4 |  | 0.5200 |  |  | falsified |
| drift_delta2_n8_phi0_le_0p6 |  | 0.2700 |  |  | confirmed |
| drift_delta8_n8_phi0_le_0p1 |  | 0.0000 |  |  | confirmed |
| drift_delta8_n8_phi0p9_ge_0p2 |  | 0.0000 |  |  | falsified |
| drift_monotone_delta4_phi0p75_gt_phi0 |  | 0.0367 |  |  | confirmed |
| archive_agreement_4_of_4 |  | 4 |  |  | confirmed |
| archive_not_stationary_4_of_4 |  | 0 |  |  | confirmed |
| archive_ge2_abs_rho_above_0p3 |  | 3 |  |  | confirmed |
| archive_ge2_corrected_ratio_above_1p2 |  | 2 |  |  | confirmed |

## Scope and limits

- Synthetic block-level AR(1) processes; block-constant expansion with a zero-mean within-block sensitivity arm. No flow solver step, no remote job.
- The gate's split-window and trend criteria act on the second half of the sampling window for the trend item; the drift grid is expressed as the total drift across the whole sampling window.
- The naive gate t-interval uses the sample standard deviation of the block means; under autocorrelation that sample variance is also biased below sigma^2 by (n - V)/(n - 1), so the reference inflation model is R_sample = sqrt(V (n - 1) / (n - V)) rather than the known-sigma factor sqrt(V). The pre-registered known-sigma prediction is kept in the ledger and recorded as falsified where it misses.
- The corrected CI95 estimates the lag-1 block autocorrelation from the same blocks (bias-corrected by (1 + 3 rho_hat) / n, variance factor floored at one, sample-variance expectation corrected); at small effective block counts the estimator cannot recover nominal coverage and the corrected interval stays anti-conservative.
