# AD-versus-finite-difference error laws of the SUBOFF shape-optimisation gradient

Task key `theme_adapp_1231_1144_45`.  Every number in this report is written by `tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --report` from `docs/theme-adapp-1231-1144-45/results.json`, which in turn is derived from the raw forward/backward values in the `shard_*.json` files of the same directory.

## Question

The production shape-optimisation audit at `L = 120` (`docs/evidence/ad_opt120/audit.json`) reports a largest AD-versus-central-difference relative error of `5.184e-02` on `nose_len_mult` (`2.196e-02` on `stern_len_mult`).  The audit ran with a `float32` state and objective, `20` window steps and the relative step `0.001`.  A merged small-scale audit reproduced the gradient of the same parameter in double precision to about 1e-6 relative, five orders of magnitude tighter, and the difference was never explained.  This study asks which error law produces the gap:

* H1 single-precision objective noise (rel_err ~ 1/h, noise estimator flat in h);
* H2 truncation of the central difference (rel_err ~ h^2, dtype independent);
* H3 resolution-amplified truncation (H2 growing with the cell count);
* H4 a bias of the AD gradient itself (rel_err independent of h in double precision).

## Method

Bare-hull differentiable rollout (`tensorlbm.suboff_ad`, GEMM collision step, `Re = 1000`, `u_in = 0.06`, `epsilon = 0.5`, start at rest or from a spin-up field).  For every shard one backward pass gives the AD gradients of all seven parameters; every (parameter, relative step) pair adds two forward runs for a central difference with the effective (stored) step `h = theta * rel`.  The noise estimator of a step is `sigma_rel = h |g_fd - g_ad| / J`: a constant objective noise gives a flat plateau (log-log slope 0), truncation gives slope 3.

## Shards

| L | cells | steps | spin-up | J (fp32) | abs(g)/J nose | ulp(J)/J | fp64 rel_err @1e-3 | fp32 rel_err @1e-3 | fp32 noise (ulps) | plateau slope |
|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 45000 | 10 | 0 | 17.4051 | 0.0166 | 1.096e-07 | 9.296e-07 | 7.161e-04 | 0.92 | +0.20 |
| 12 | 45000 | 20 | 0 | 12.311 | 0.0143 | 7.747e-08 | 9.135e-07 | 4.954e-03 | 0.58 | +0.45 |
| 18 | 155952 | 20 | 0 | 8.63577 | 0.0220 | 1.104e-07 | 8.363e-07 | 1.031e-02 | 0.92 | +0.04 |
| 24 | 360000 | 20 | 0 | 7.05318 | 0.0287 | 6.761e-08 | 3.735e-07 | 6.199e-03 | 1.12 | +0.40 |
| 30 | 714420 | 20 | 0 | 6.20679 | 0.0341 | 7.683e-08 | 5.276e-07 | 1.308e-02 | 1.52 | +0.20 |
| 12 | 45000 | 40 | 0 | 8.32141 | 0.0127 | 1.146e-07 | 9.288e-07 | 5.849e-04 | 0.85 | +0.20 |
| 12 | 45000 | 20 | 1200 | 1.07862 | 0.0466 | 1.105e-07 | 7.129e-07 | 1.281e-02 | 5.74 | -0.24 |

## Double precision: truncation law (nose_len_mult)

| L | steps | spin-up | rel_err @1e-02 | rel_err @1e-03 | rel_err @1e-04 | rel_err @1e-05 | rel_err @1e-06 | ratio per decade |
|---|---|---|---|---|---|---|---|---|
| 12 | 10 | 0 | 9.297e-05 | 9.296e-07 | 8.971e-09 | 7.048e-10 | 3.032e-08 | 100.0, 103.6 |
| 12 | 20 | 0 | 9.136e-05 | 9.135e-07 | 8.761e-09 | 2.469e-09 | 5.107e-08 | 100.0, 104.3 |
| 18 | 20 | 0 | 8.389e-05 | 8.363e-07 | 8.449e-09 | 2.987e-09 | 2.959e-09 | 100.3, 99.0 |
| 24 | 20 | 0 | 3.726e-05 | 3.735e-07 | 3.574e-09 | 6.611e-10 | 1.093e-08 | 99.7, 104.5 |
| 30 | 20 | 0 | n/a | 5.276e-07 | 5.273e-09 | 9.743e-10 | 5.917e-09 | 100.1 |
| 12 | 40 | 0 | 9.289e-05 | 9.288e-07 | 8.816e-09 | 6.283e-10 | 6.812e-08 | 100.0, 105.4 |
| 12 | 20 | 1200 | 7.131e-05 | 7.129e-07 | 6.145e-09 | 1.449e-09 | n/a | 100.0, 116.0 |

Below a relative step of 1e-4 the double-precision round-off of the objective takes over and the error rises again as 1/h; those columns are reported for completeness.

## Single precision: noise law (nose_len_mult)

| L | steps | spin-up | rel_err @1e-02 | rel_err @1e-03 | rel_err @1e-04 | rel_err @1e-05 | rel_err @1e-06 | sigma_rel @1e-02 | sigma_rel @1e-03 | sigma_rel @1e-04 | sigma_rel @1e-05 | sigma_rel @1e-06 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 10 | 0 | 3.674e-04 | 7.161e-04 | 1.067e-01 | 3.391e-01 | 4.365e+00 | 6.083e-08 | 1.186e-08 | 1.768e-07 | 5.623e-08 | 7.108e-08 |
| 12 | 20 | 0 | 4.599e-04 | 4.954e-03 | 7.667e-02 | 8.498e-02 | 1.000e+00 | 6.558e-08 | 7.065e-08 | 1.093e-07 | 1.214e-08 | 1.402e-08 |
| 18 | 20 | 0 | 2.354e-04 | 1.031e-02 | 4.803e-02 | 5.013e-01 | 4.095e+00 | 5.187e-08 | 2.271e-07 | 1.059e-07 | 1.106e-07 | 8.876e-08 |
| 24 | 20 | 0 | 7.708e-04 | 6.199e-03 | 1.223e-02 | 6.476e-01 | 1.959e-01 | 2.215e-07 | 1.782e-07 | 3.515e-08 | 1.864e-07 | 5.537e-09 |
| 30 | 20 | 0 | n/a | 1.308e-02 | 2.419e-02 | 6.862e-01 | 1.000e+00 | n/a | 4.465e-07 | 8.255e-08 | 2.345e-07 | 3.356e-08 |
| 12 | 40 | 0 | 1.500e-04 | 5.849e-04 | 1.399e-01 | 3.564e-01 | 5.604e+00 | 1.899e-08 | 7.403e-09 | 1.771e-07 | 4.517e-08 | 6.975e-08 |
| 12 | 20 | 1200 | 3.431e-03 | 1.281e-02 | 9.946e-02 | 1.722e+00 | n/a | 1.600e-06 | 5.974e-07 | 4.638e-07 | 8.041e-07 | n/a |

## Resolution series (from rest, 20 steps) and extrapolation

| L | cells | sigma_rel | ulp(J)/J | ulps | abs(g)/J | fp32 rel_err @1e-3 | fp64 rel_err @1e-3 |
|---|---|---|---|---|---|---|---|
| 12 | 45000 | 4.517e-08 | 7.747e-08 | 0.58 | 0.0143 | 4.954e-03 | 9.135e-07 |
| 18 | 155952 | 1.018e-07 | 1.104e-07 | 0.92 | 0.0220 | 1.031e-02 | 8.363e-07 |
| 24 | 360000 | 7.569e-08 | 6.761e-08 | 1.12 | 0.0287 | 6.199e-03 | 3.735e-07 |
| 30 | 714420 | 1.169e-07 | 7.683e-08 | 1.52 | 0.0341 | 1.308e-02 | 5.276e-07 |

Power-law fit over the series (slope `0.293`, R^2 `0.684`, 4 points, monotone in cells: `False`) extrapolated to the audit cell count `45722880` predicts a relative objective noise of `3.877e-07` and therefore a nose relative error of `4.269e-04` at the audit operating point (`abs(g)/J = 0.9082`, relative step `0.001`), against the observed `5.184e-02` (ratio `0.008`).  The observed gap implies a relative objective noise of `4.708e-05`, i.e. `651` ulps of the audit objective.

## Developed-field arm

| L | spin-up | steps | sigma_rel | ulps | abs(g)/J | fp32 rel_err @1e-3 nose | fp32 rel_err @1e-3 stern | fp64 rel_err @1e-3 nose |
|---|---|---|---|---|---|---|---|---|
| 12 | 1200 | 20 | 6.339e-07 | 5.74 | 0.0466 | 1.281e-02 | 6.057e-02 | 7.129e-07 |

The window starts from the state reached after the spin-up, the same field for the AD run and for every finite-difference arm, as the production audit does with its stored start field.

## Two-step rows of the production audit

| param | rel steps | g_fd - g_ad (small) | g_fd - g_ad (big) | small/big | offset (rel) | noise @small (rel) | ulp floor @small (rel) |
|---|---|---|---|---|---|---|---|
| l_over_d_mult | 0.001, 0.01 | -1.1277e-03 | -9.7125e-04 | 1.16 | 1.217e-03 | 2.218e-04 | 9.506e-06 |
| r_over_l | 0.001, 0.01 | 2.6786e-02 | 1.3964e-02 | 1.92 | 7.999e-04 | 9.088e-04 | 4.753e-07 |

With `d(h) = a + b/h` a pure truncation law gives a small/big ratio of 0.01, pure objective noise 10 and a step-independent offset 1.  The split uses two points per parameter and is indicative only: the implied objective noise differs by two orders of magnitude between the two parameters, which is why the two-step rows cannot settle the cause.

## Cross-dtype agreement of the AD gradients

Largest relative difference between the single- and double-precision AD gradients over all shards and parameters: `3.119e-04`; from rest at most `1.267e-05`, the developed-field arm `3.119e-04` (above the 1e-4 bound that holds from rest).

## Findings

* H2 (truncation) is excluded at every container scale, from rest and from a developed field: in double precision the central difference falls as h^2 and stays at 9.296e-07 at the audit step, 5.58e+04x below the audit gap.
* H3 (resolution-amplified truncation) is excluded between 45000 and 714420 cells: the double-precision error at the audit step changes by a factor 0.58.
* H4 (AD bias) is excluded at container scale: the double-precision difference at a relative step of 1e-4 is at most 8.971e-09.
* H1 (single-precision objective noise) shows its signature in every shard: the single-precision difference grows as the step shrinks and the noise estimator h|g_fd-g_ad|/J is step independent.
* From rest the single-precision noise stays at the objective's ulp (4.52e-08 -> 1.17e-07 relative over the resolution series, monotone=False); its power-law extrapolation to the audit cell count predicts a nose relative error of 4.269e-04 against the observed 5.184e-02 (ratio 0.008). The audit gap implies a noise of 4.708e-05 relative, 651 ulps of its objective.
* Started from a developed field the single-precision floor leaves the ulp floor (5.7 ulps) and the error at the audit step reaches 1.281e-02 (nose) and 6.057e-02 (stern) against the audit's 5.184e-02 and 2.196e-02.
* Production audit, l_over_d_mult: the difference at the small step is 1.16x the difference at the large step (truncation 0.01, noise 10, offset 1); two-point split offset 1.22e-03, noise 2.22e-04 relative, against an ulp floor of 9.51e-06.
* Production audit, r_over_l: the difference at the small step is 1.92x the difference at the large step (truncation 0.01, noise 10, offset 1); two-point split offset 8.00e-04, noise 9.09e-04 relative, against an ulp floor of 4.75e-07.
* Disposition: mechanism supported, magnitude not reproduced. The audit gap is not explained by truncation or by an AD bias at container scale, and the from-rest extrapolation falls short by a factor 121; a window started from a developed field reproduces the gap in order of magnitude through single-precision finite-difference noise. The audit's two-step rows do not follow the pure 1/h law, so a step-independent component is not excluded. Independent verification at the production scale (double-precision objective, at least two step sizes per parameter) is required before the audit gradient is used as evidence.

## Defect found in a merged tool

`tools/theme_adapp_1231_0440_01_nose_len_mult_audit.py` calls `backward()` once per parameter without clearing the gradients.  Every backward populates all seven parameter gradients, so the value it reports for the k-th visited parameter is k times the true gradient, and the `other_params` entries of its committed `results.json` (relative errors 0.999 / 2.0 / 3.0) are harness artefacts rather than physics.  The reproduction is part of `tests/test_theme_adapp_1231_1144_45_fp32_fd_noise.py`; the tool itself is left untouched so that its `--check` mode keeps reproducing its committed evidence.

## Limits

* Small-scale evidence only: at most 714420 cells and a partly developed field, against 45722880 cells and a fully developed field in the production audit.
* The noise floor of a single-precision objective is a discrete quantisation error; one draw per step makes the plateau estimator noisy (coefficient of variation 0.09 to 1.05).
* The from-rest resolution series is not monotone in the cell count, so its power-law extrapolation over two further orders of magnitude is an order-of-magnitude statement only.
* No claim is made about the production gradient value itself; the audit gradient needs the independent verification described in the disposition.

## Reproduction

```
PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --shard \
    --L 12 --steps 20 --out docs/theme-adapp-1231-1144-45
PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --analyze \
    --out docs/theme-adapp-1231-1144-45
PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --check \
    --out docs/theme-adapp-1231-1144-45
PYTHONPATH=src python -m pytest tests/test_theme_adapp_1231_1144_45_fp32_fd_noise.py
```
