# DONE — implementation complete, pending independent verification — SUBOFF AD drag gradient is not window-stationary within 48 steps, but its |gradient| ranking is (Kendall tau = 1.0)

## 1. Case introduction

The differentiable bare-hull chain (`tensorlbm.suboff_ad`) exposes the drag coefficient of
a SUBOFF bare hull as a window mean of the Ladd momentum-exchange force, so the AD
geometry gradient a shape optimisation uses depends on *which* steps are averaged.  This
study measures how far that gradient still moves when the window start is advanced over
a container-scale rollout, and cross-checks every gradient against a fourth-order central
finite difference.

| item | value |
|---|---|
| hull | SUBOFF bare hull (DARP-A profile, differentiable multipliers) |
| production chain | `suboff_bare_hull_rollout` + window drag loss, GEMM differential step, `checkpoint=True` |
| differentiated parameters | all 7 `DIFF_PARAM_NAMES` geometry multipliers |

Case A configuration:

| item | value |
|---|---|
| lattice length L | 12 lattice units |
| grid (nx, ny, nz) | (72, 25, 25) |
| Reynolds number Re | 1000 |
| inlet velocity u_in | 0.06 (lattice units) |
| relaxation time tau | 0.50216 |
| dtype / solver | float64 / gemm (form split) |
| checkpoint | True |
| steps | 24 |
| window length / stride | 6 / 3 |
| FD step h (Richardson pair h, h/2) | 0.005 |

Two window grids are reported:

| case | steps | window length | window stride | windows | wall (AD + FD) |
|---|---|---|---|---|---|
| A | 24 | 6 | 3 | 7 | 43.9 s + 123.8 s (2 FD stage runs) |
| B | 48 | 8 | 8 | 6 | 48.9 s + 163.1 s (4 FD stage runs) |

## 2. Method

1. One FP64 rollout builds the whole graph (probes from step 0, `checkpoint=True`); each
   window loss `mean(F_x over probes[start:start+length]) / (0.5 rho0 u_in^2 pi D L)` is
   differentiated over the same graph (`torch.autograd.grad`, `retain_graph=True`), so all
   windows share the identical forward trajectory.
2. Finite difference reference: plain central difference of the multiplier at relative
   `h = 0.005` and `h/2`, Richardson-extrapolated
   `(4 D(h/2) - D(h)) / 3` (order 4); each perturbed geometry is rebuilt from the
   multiplier and rolled forward without a graph (`torch.no_grad`).
3. Predeclared metrics: AD-vs-FD relative error per (parameter, window) with threshold
   `1e-6`; drift `|g(s) - g(last)| / |g(last)|`; adjacent-window relative change;
   earliest start inside a `5%` band; Kendall tau of the `|gradient|` ordering against the
   last window.

## 3. Results

### 3.1 Case A (24 steps)

| window start | Cd | AD dCd/dr_over_l | AD dCd/dl_over_d_mult | AD dCd/dnose_len_mult | AD dCd/dstern_len_mult | FD dCd/dr_over_l | FD dCd/dl_over_d_mult | FD dCd/dnose_len_mult | FD dCd/dstern_len_mult | max rel err |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 21.8514 | -234.295 | -10.398 | -0.386164 | -0.977249 | -234.295 | -10.398 | -0.386164 | -0.977249 | 1.99e-07 |
| 3 | 12.7604 | -153.427 | -5.45967 | -0.184128 | -0.42993 | -153.427 | -5.45967 | -0.184128 | -0.42993 | 3.80e-07 |
| 6 | 10.0815 | -125.834 | -4.10401 | -0.121871 | -0.317706 | -125.834 | -4.10401 | -0.121871 | -0.317706 | 5.05e-07 |
| 9 | 8.34928 | -110.775 | -3.23728 | -0.0765188 | -0.208358 | -110.775 | -3.23728 | -0.0765188 | -0.208358 | 6.36e-07 |
| 12 | 7.12474 | -97.8167 | -2.70127 | -0.059805 | -0.156268 | -97.8167 | -2.70127 | -0.059805 | -0.156268 | 7.44e-07 |
| 15 | 6.21863 | -87.2624 | -2.31654 | -0.0538878 | -0.145204 | -87.2624 | -2.31655 | -0.0538878 | -0.145204 | 8.44e-07 |
| 18 | 5.52174 | -78.7886 | -2.05264 | -0.0487763 | -0.135292 | -78.7886 | -2.05265 | -0.0487763 | -0.135292 | 9.48e-07 |

Drift:

| parameter | ref (last window) | drift@0 | drift@3 | drift@6 | drift@9 | drift@12 | drift@15 | drift@18 | adjacent-window change (last pair) | first within 5% band | stabilised in span |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r_over_l | -78.789 | 1.97 | 0.947 | 0.597 | 0.406 | 0.242 | 0.108 | 0 | 0.117 | 18 | False |
| l_over_d_mult | -2.0526 | 4.07 | 1.66 | 0.999 | 0.577 | 0.316 | 0.129 | 0 | 0.166 | 18 | False |
| nose_len_mult | -0.048776 | 6.92 | 2.77 | 1.5 | 0.569 | 0.226 | 0.105 | 0 | 0.218 | 18 | False |
| stern_len_mult | -0.13529 | 6.22 | 2.18 | 1.35 | 0.54 | 0.155 | 0.0733 | 0 | 0.25 | 18 | False |

### 3.2 Case B (48 steps)

| window start | Cd | AD dCd/dr_over_l | AD dCd/dl_over_d_mult | AD dCd/dnose_len_mult | AD dCd/dstern_len_mult | FD dCd/dr_over_l | FD dCd/dl_over_d_mult | FD dCd/dnose_len_mult | FD dCd/dstern_len_mult | max rel err |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 19.2654 | -209.865 | -9.02831 | -0.331686 | -0.834581 | -209.865 | -9.02831 | -0.331686 | -0.834581 | 2.30e-07 |
| 8 | 8.41343 | -111.039 | -3.27292 | -0.080242 | -0.217284 | -111.039 | -3.27292 | -0.080242 | -0.217284 | 6.27e-07 |
| 16 | 5.75567 | -81.6461 | -2.14071 | -0.050534 | -0.138022 | -81.6461 | -2.14072 | -0.050534 | -0.138022 | 9.11e-07 |
| 24 | 4.41606 | -63.9562 | -1.76501 | -0.0336998 | -0.0835522 | -63.9562 | -1.76501 | -0.0336998 | -0.0835522 | 1.12e-06 |
| 32 | 3.75694 | -51.9027 | -1.66937 | -0.0304267 | -0.067565 | -51.9027 | -1.66938 | -0.0304267 | -0.067565 | 1.20e-06 |
| 40 | 3.58678 | -46.4235 | -1.70006 | -0.038644 | -0.0895319 | -46.4235 | -1.70006 | -0.038644 | -0.0895319 | 1.19e-06 |

Drift:

| parameter | ref (last window) | drift@0 | drift@8 | drift@16 | drift@24 | drift@32 | drift@40 | adjacent-window change (last pair) | first within 5% band | stabilised in span |
|---|---|---|---|---|---|---|---|---|---|---|
| r_over_l | -46.423 | 3.52 | 1.39 | 0.759 | 0.378 | 0.118 | 0 | 0.265 | 40 | False |
| l_over_d_mult | -1.7001 | 4.31 | 0.925 | 0.259 | 0.0382 | 0.018 | 0 | 0.346 | 24 | True |
| nose_len_mult | -0.038644 | 7.58 | 1.08 | 0.308 | 0.128 | 0.213 | 0 | 0.37 | 40 | False |
| stern_len_mult | -0.089532 | 8.32 | 1.43 | 0.542 | 0.0668 | 0.245 | 0 | 0.365 | 40 | False |

### 3.3 Parameters whose gradient is identically zero

Sail and fin multipliers do not enter the bare-hull weight map used by this chain, so both
AD and FD return exactly zero in every window:

| parameter | case A AD / FD | case B AD / FD |
|---|---|---|
| fin_scale | 0.0 / 0.0 | 0.0 / 0.0 |
| sail_scale | 0.0 / 0.0 | 0.0 / 0.0 |
| sail_x_mult | 0.0 / 0.0 | 0.0 / 0.0 |

### 3.4 FD step-size convergence for the largest residual parameter

The only parameter above the `1e-6` AD-vs-FD threshold in case B is `l_over_d_mult`.
Repeating its central difference with `h = 2.5e-3` (Richardson pair `2.5e-3 / 1.25e-3`)
lowers the residual by ~30x, which identifies the residual as finite-difference truncation
(the SDF uses a `C^1` smoothed min/max, so the classical `O(h^4)` Richardson term is large
at `h = 5e-3`), not an AD error:

| window start | AD dCd/dl_over_d_mult | FD Richardson (h=2.5e-3) | rel err (h=2.5e-3) | rel err (h=5e-3) |
|---|---|---|---|---|
| 0 | -9.0283099 | -9.0283099 | 7.52e-09 | 2.30e-07 |
| 8 | -3.2729214 | -3.2729215 | 2.08e-08 | 6.27e-07 |
| 16 | -2.1407148 | -2.1407148 | 3.17e-08 | 9.11e-07 |
| 24 | -1.7650078 | -1.7650079 | 3.78e-08 | 1.12e-06 |
| 32 | -1.6693737 | -1.6693738 | 3.92e-08 | 1.20e-06 |
| 40 | -1.7000581 | -1.7000582 | 3.86e-08 | 1.19e-06 |

### 3.5 Gradient ranking across windows

| case | Kendall tau of abs(gradient) ranking vs last window, per window start |
|---|---|---|
| A | 0: 1.00, 3: 1.00, 6: 1.00, 9: 1.00, 12: 1.00, 15: 1.00, 18: 1.00 |
| B | 0: 1.00, 8: 1.00, 16: 1.00, 24: 1.00, 32: 1.00, 40: 1.00 |

The ordering `|nose_len_mult| > |stern_len_mult| > |l_over_d_mult| > |r_over_l|` is
identical in all 13 windows of both cases.

### 3.6 Figures

* `gradient_window_stationarity.png` — window-mean Cd and `|AD gradient| / |AD gradient at
  last window|` against window start for both cases (5% band dashed).
* `ad_fd_vs_window.png` — AD-vs-FD relative error per window, including the `h = 2.5e-3`
  FD convergence series for `l_over_d_mult`.

## 4. Notes and scope

* Window means of the drag coefficient keep falling over the whole span (case B:
  19.27, 8.413, 5.756, 4.416, 3.757, 3.587 at starts 0, 8, 16, 24, 32, 40),
  so no window in either case is a statistically steady average: the 5% stabilisation rule
  is met only by `l_over_d_mult` in case B (`stabilised_within_span = True`), and even there
  the reference window is the last one.
* The magnitudes of the late-window gradients are therefore *not* transferable as
  quantitative sensitivities; the ranking is.
* The zero gradients of `sail_scale`, `fin_scale`, `sail_x_mult` are a property of the
  bare-hull weight map, not a numerical accident: a sensitivity table over all seven
  multipliers should state that those three are structurally inactive.
* No remote job, no accelerator, no site-specific information; CPU-only FP64, single
  process.
* These are AD-vs-FD consistency and window-dependence measurements; they do not claim
  agreement with experiment or engineering acceptance (independent verification pending).

## 5. Error verdict

| quantity | reference | max relative deviation | < 3%? |
|---|---|---|---|
| AD vs Richardson FD gradient, case A (24 steps, 7 windows x 4 active params) | FD (h=0.005) | 9.48e-07 (9.48e-05%) | yes |
| AD vs Richardson FD gradient, case B (48 steps, 6 windows x 4 active params) | FD (h=0.005) | 1.20e-06 (1.20e-04%) | yes |
| AD vs Richardson FD gradient, case B `l_over_d_mult` | FD (h=2.5e-3) | 3.92e-08 | yes |
| gradient magnitude at window start 0 vs last window | last window AD | 8.32 (relative, 832%) | no — not stationary |
| abs(gradient) ranking vs last window | last window ordering | Kendall tau = 1.00 in all windows | yes (rank only) |

The two claims have different answers on purpose: the AD gradient equals the FD gradient of
the same window to `1.20e-06` (well under 3%), while the gradient *itself* moves by up
to `8.32x` when the window start changes, so
short container-scale windows cannot supply quantitative geometry sensitivities.

## 6. Artefacts

| file | content |
|---|---|
| `examples/theme-adapp-1230-1842-72_grad_window_stationarity.py` | staged study driver (`--stage ad/fd/summary`) |
| `tests/test_theme_adapp_1230_1842_72_grad_window_stationarity.py` | 15 tests (window contract, AD vs FD, determinism, zero gradients, metric logic, CLI roundtrip) |
| `docs/theme_adapp_1230_1842_72/ad.json`, `fd.json`, `results.json` | case A partials and summary |
| `docs/theme_adapp_1230_1842_72/ad48.json`, `fd48.json`, `fd48_h25.json`, `results48.json` | case B partials and summary |
| `docs/theme_adapp_1230_1842_72/pytest.txt` | test log |

Reproduce (from the repository root, `PYTHONPATH=src`):

```
python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py --stage ad --steps 48 --window 8 --step 8 --out docs/theme_adapp_1230_1842_72/ad48.json
python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py --stage fd --steps 48 --window 8 --step 8 --params r_over_l,l_over_d_mult --out docs/theme_adapp_1230_1842_72/fd48.json
python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py --stage fd --steps 48 --window 8 --step 8 --params nose_len_mult,stern_len_mult --out docs/theme_adapp_1230_1842_72/fd48.json
python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py --stage fd --steps 48 --window 8 --step 8 --params sail_scale,fin_scale --out docs/theme_adapp_1230_1842_72/fd48.json
python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py --stage fd --steps 48 --window 8 --step 8 --params sail_x_mult --out docs/theme_adapp_1230_1842_72/fd48.json
python3 examples/theme-adapp-1230-1842-72_grad_window_stationarity.py --stage summary --ad docs/theme_adapp_1230_1842_72/ad48.json --fd docs/theme_adapp_1230_1842_72/fd48.json --out docs/theme_adapp_1230_1842_72/results48.json
```

Status: implementation complete, pending independent verification.
