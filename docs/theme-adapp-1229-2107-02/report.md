# theme-adapp-1229-2107-02: SUBOFF sensitivity objective-contract audit

**Overall predeclared checks: PASS.**

## 1. Case

Bare-hull SUBOFF differentiable GEMM chain, FP64, rest initialization, `Re=1000`, `u_in=0.06`, `rho0=1`, `epsilon=0.5`. Two objectives are evaluated on the same rollouts: production drag coefficient `cd` with graph-connected `pi*D*L` normalisation, and fixed-area `cs` with the baseline wetted area held constant. No experimental drag reference is used.

## 2. Method

For rollout lengths 4, 8, and 50, one AD rollout and two forward rollouts per parameter produce both objectives' AD and central-FD gradients. Rankings use `|g|`, `|theta*g|`, and `|theta*g/J|`. Real plus/minus one-percent perturbations measure nonlinear response. The analytical normalisation identity `g_cd = (J_cd/J_cs)*g_cs - J_cd/r_over_l` is checked independently.

## 3. Rankings

| steps | objective | raw top 4 | scaled top 4 | elasticity top 4 |
|---:|---|---|---|---|
| 4 | cd | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult |
| 4 | cs | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | l_over_d_mult, r_over_l, stern_len_mult, nose_len_mult | l_over_d_mult, r_over_l, stern_len_mult, nose_len_mult |
| 8 | cd | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult |
| 8 | cs | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | l_over_d_mult, r_over_l, stern_len_mult, nose_len_mult | l_over_d_mult, r_over_l, stern_len_mult, nose_len_mult |
| 50 | cd | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult |
| 50 | cs | r_over_l, l_over_d_mult, stern_len_mult, nose_len_mult | l_over_d_mult, r_over_l, stern_len_mult, nose_len_mult | l_over_d_mult, r_over_l, stern_len_mult, nose_len_mult |

## 4. AD/FD and nonlinear response

| steps | objective | param | g_AD | g_FD | relative error | secant elasticity | secant - AD elasticity |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | cd | r_over_l | -2.722049160547e+02 | -2.722052081957e+02 | 1.073e-06 | -6.108602936640e-01 | -6.557e-05 |
| 4 | cd | l_over_d_mult | -1.257131447122e+01 | -1.257133106853e+01 | 1.320e-06 | -4.835589783433e-01 | -6.527e-05 |
| 4 | cd | nose_len_mult | -4.747319480273e-01 | -4.747315228375e-01 | 8.956e-07 | -1.825659110100e-02 | 1.635e-06 |
| 4 | cd | stern_len_mult | -1.233988889014e+00 | -1.233995871477e+00 | 5.658e-06 | -4.748621037210e-02 | -2.690e-05 |
| 4 | cs | r_over_l | 1.734056205780e+02 | 1.734056235721e+02 | 1.727e-08 | 3.892059375360e-01 | 6.652e-07 |
| 4 | cs | l_over_d_mult | -1.256795048534e+01 | -1.256796707821e+01 | 1.320e-06 | -4.835589783433e-01 | -6.527e-05 |
| 4 | cs | nose_len_mult | -4.746049134540e-01 | -4.746044883781e-01 | 8.956e-07 | -1.825659110100e-02 | 1.635e-06 |
| 4 | cs | stern_len_mult | -1.233658683194e+00 | -1.233665663790e+00 | 5.658e-06 | -4.748621037210e-02 | -2.690e-05 |
| 8 | cd | r_over_l | -2.098649890719e+02 | -2.098652229415e+02 | 1.114e-06 | -6.356241109449e-01 | -7.084e-05 |
| 8 | cd | l_over_d_mult | -9.028309878856e+00 | -9.028323230526e+00 | 1.479e-06 | -4.687003501151e-01 | -7.126e-05 |
| 8 | cd | nose_len_mult | -3.316863476687e-01 | -3.316860384590e-01 | 9.322e-07 | -1.721511329625e-02 | 1.605e-06 |
| 8 | cd | stern_len_mult | -8.345807525571e-01 | -8.345856591987e-01 | 5.879e-06 | -4.334578671012e-02 | -2.552e-05 |
| 8 | cs | r_over_l | 1.203111459244e+02 | 1.203111384302e+02 | 6.229e-08 | 3.644444506709e-01 | -2.279e-06 |
| 8 | cs | l_over_d_mult | -9.025893973422e+00 | -9.025907321519e+00 | 1.479e-06 | -4.687003501151e-01 | -7.126e-05 |
| 8 | cs | nose_len_mult | -3.315975909844e-01 | -3.315972818587e-01 | 9.322e-07 | -1.721511329625e-02 | 1.605e-06 |
| 8 | cs | stern_len_mult | -8.343574252454e-01 | -8.343623305720e-01 | 5.879e-06 | -4.334578671012e-02 | -2.552e-05 |
| 50 | cd | r_over_l | -9.218822396688e+01 | -9.218832253013e+01 | 1.069e-06 | -7.305511574000e-01 | -7.813e-05 |
| 50 | cd | l_over_d_mult | -3.191990111072e+00 | -3.191998214944e+00 | 2.539e-06 | -4.336271126642e-01 | -1.151e-04 |
| 50 | cd | nose_len_mult | -9.176279836590e-02 | -9.176271201738e-02 | 9.410e-07 | -1.246135670941e-02 | 1.173e-06 |
| 50 | cd | stern_len_mult | -2.318951072257e-01 | -2.318964908494e-01 | 5.967e-06 | -3.151306721712e-02 | -1.883e-05 |
| 50 | cs | r_over_l | 3.400613454845e+01 | 3.400613394899e+01 | 1.763e-08 | 2.695264737653e-01 | -4.993e-07 |
| 50 | cs | l_over_d_mult | -3.191135959369e+00 | -3.191144061073e+00 | 2.539e-06 | -4.336271126642e-01 | -1.151e-04 |
| 50 | cs | nose_len_mult | -9.173824335547e-02 | -9.173815703045e-02 | 9.410e-07 | -1.246135670941e-02 | 1.173e-06 |
| 50 | cs | stern_len_mult | -2.318330539004e-01 | -2.318344371539e-01 | 5.967e-06 | -3.151306721712e-02 | -1.883e-05 |

## 5. Objective-normalisation identity

| steps | J_cd | J_cs | g_cd(r) | g_cs(r) | (J_cd/J_cs)*g_cs - J_cd/r | relative identity error |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.600098897590e+01 | 2.599403131368e+01 | -2.722049160547e+02 | 1.734056205780e+02 | -2.722049160547e+02 | 2.088e-16 |
| 8 | 1.926536394046e+01 | 1.926020867906e+01 | -2.098649890719e+02 | 1.203111459244e+02 | -2.098649890719e+02 | 1.354e-16 |
| 50 | 7.363095725079e+00 | 7.361125417989e+00 | -9.218822396688e+01 | 3.400613454845e+01 | -9.218822396688e+01 | 0.000e+00 |

## 6. Checks

| check | result |
|---|---|
| ad_fd_all_pass | PASS |
| hull_nonzero_all_pass | PASS |
| appendage_zero_all_pass | PASS |
| normalization_ratio_identity | PASS |
| r_gradient_normalization_identity | PASS |
| cs_w4_raw_elasticity_top2_reverse | PASS |
| cd_w4_raw_elasticity_top2_same | PASS |
| objective_choice_reverses_elasticity_top2 | PASS |
| elasticity_top2_stable_4_to_50_within_objective | PASS |
| perturbations_all_finite | PASS |
| all_rankings_complete | PASS |

## 7. Interpretation and limits

The historical ranking discrepancy is explained by the objective normalisation, not by an AD implementation failure: differentiating the `r_over_l` factor in the production `cd` denominator subtracts `J_cd/r_over_l` after rescaling the fixed-area `cs` gradient by `J_cd/J_cs`. Raw gradients remain parameterisation-dependent; elasticity is the appropriate dimensionless ranking, but its sign and magnitude are objective-specific. These small-grid startup-transient results do not establish steady SUBOFF resistance accuracy or a production optimisation priority.

## 8. Reproduction

```bash
PYTHONPATH=src python tools/theme_adapp_1229_2107_02_sensitivity_ranking_audit.py --out docs/theme-adapp-1229-2107-02/results.json
PYTHONPATH=src python tools/theme_adapp_1229_2107_02_sensitivity_ranking_audit.py --check docs/theme-adapp-1229-2107-02/results.json
```

Source commit: `cc7e718fd8952916d58141713750977189cae9ec`

Status: pending independent review.
