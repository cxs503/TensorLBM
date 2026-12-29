# X61 - adversarial audit of X01 geometry-reference handling

Generated 2026-12-29T18:21:23.078460+00:00 by `tools/suboff_accuracy/x61_x01_config_audit.py`.
Every number below is produced by that script; nothing is transcribed by hand.

## 1. Default-configuration production BFL versus X01

| L (lu) | X01 A_proj (lu^2) | production BFL raw area (lu^2) | production/X01 - 1 (%) | published reproduction rel diff |
|---:|---:|---:|---:|---:|
| 30 | 275.272977037 | 279.069000244 | 1.37900322 | 0 |
| 40 | 555.695228655 | 557.430969238 | 0.312354775 | 0 |
| 60 | 1153.85545113 | 1155.52880859 | 0.145023145 | 0 |
| 120 | 4781.42697812 | 4770.02734375 | -0.238414901 | 0 |

Maximum absolute default-path difference: **1.37900322%**.
Rows above 5%: **0/4**.
The original prediction of at least three rows above 5% is therefore falsified.

## 2. Non-default hull-form configurations

X01 accepts a `SuboffConfig` but keeps the mother-hull analytic reference.
The independent reference below maps the variant axial frame back to the mother profile,
uses the effective radius, and integrates on 200001 points.

| variant | area ref diff (%) | volume ref diff (%) | A_proj ratio diff (%) | volume ratio diff (%) | validator |
|---|---:|---:|---:|---:|---|
| default | 1.31944788e-07 | 7.60473906e-09 | -1.31944788e-07 | -7.60473906e-09 | accept |
| l_over_d_1p2 | 16.8655124 | 37.959229 | -14.4315565 | -27.5148167 | reject |
| nose_1p2 | 1.03304387 | 1.68576656 | -1.02248119 | -1.65781959 | reject |
| stern_1p2 | 2.65080597 | 3.73075674 | -2.58235281 | -3.59657719 | reject |

## 3. Findings

- **F1 (falsified hypothesis):** the default production BFL raw-area estimator and X01 `A_proj` agree within 1.4%; the predeclared >5% discrepancy is not present.
- **F2 (high, variant scope):** `l_over_d_mult=1.2` leaves X01's analytic area and volume at the mother-hull values; the independent volume mismatch is 37.96%.
- **F3 (medium, variant scope):** nose and stern length multipliers change the production displacement by 1.69% and 3.73%, while X01's analytic volume remains unchanged.
- **F4 (high, variant scope):** the wrong denominator propagates to `area_proj_ratio` and `volume_ratio`; the `l_over_d_mult=1.2` area-ratio mismatch is 14.43%.
- **Disposition:** default AFF-1 geometry conclusions are supported with notes; request changes before `voxel_metrics(config=...)` is used for hull-form variants. The delivered validator fails closed on all three variant axes.

## 4. Scope and limits

- No solver step, force, or C_T is computed; this audit covers deterministic geometry references only.
- The production BFL comparison is restricted to the default bare-hull configuration.
- The independent variant reference uses the production profile mapping but a separate dense quadrature.
- Independent review is pending.
