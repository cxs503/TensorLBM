# SP1-D1 — stability-gate A/B at L=60 + fp64 L=30 diagnostics

Generated 2026-12-31T18:41:12Z by `tools/suboff_accuracy/sp1_d1_analysis.py` from the per-job micro JSON files (no hand-typed numbers).

## 1. Decision

**FAIL** — Hypothesis falsified (prereg falsification clause: A1 dKE odd/even relative value reaches 1e-3 after step 1000). The candidates move to the kernel / limiter / solid-interior path. D3 is not dispatched.

Falsification clauses triggered:
- A1 dKE odd/even relative value reaches 1e-3 after step 1000

## 2. Criteria actually used (verbatim)

Pre-registration `docs/suboff_accuracy/SP1_prereg.json` (sha256 `19adf41636c8e4861abb12da6e9b452057cbc00434c24d8c9eacfaec918ac473`, created 2026-12-31T13:41:31Z, written before: any stability-fix run and any confirmation run).

Stability gate (`stability_gate.criteria`):
- "dKE odd/even relative value < 1e-3 (|mean(KE_odd) - mean(KE_even)| / mean KE)"
- "Nyquist component not significant: RMS amplitude < 1e-3 of the series scale and Nyquist bin power < 3 x the strongest other bin"
- "both criteria hold continuously for >= 2 flow-through times"

Supporting: "amplitude-weighted per-cell sign-flip rate over Nyquist-active cells < 0.25"

Falsification condition: "The hypothesis is falsified if, in arm A1, the late-window Nyquist mode growth rate is >= 0.002 per step or the dKE odd/even relative value is >= 1e-3 at any time after step 1000; or if arm B0 shows no growth (< 0.002 per step) while A1 does; in that case the pump is neither the boundary treatment nor the fp32 seed and the kernel/limiter/solid-interior path must be examined."

Predicted sign: "late-window growth rate of the Nyquist mode amplitude: <= 0 per step in the fix arm (A1), > 0 in the as-is fp64 control (B0); the fp32 as-is control (B2) grows fastest"

Thresholds (`sp1_period2.py` `GATE_*` constants): `GATE_ODD_EVEN_REL = 0.001`, `GATE_NYQUIST_FRACTION = 0.010`, `GATE_NYQUIST_TO_NEXT = 3.000`, `GATE_NYQUIST_AMP_REL = 0.001`, `GATE_SHORT_PERIOD_STEPS = 8.000`, `GATE_SIGN_FLIP_RATE = 0.250`.

## 3. Three-arm gate readings (stitched per-step series, gate series = `ke_roi`)

| quantity | B0 (as-is fp64) | A1 (fix fp64) | B2 (as-is fp32) |
|---|---|---|---|
| dtype observed | torch.float64 | torch.float64 | torch.float32 |
| switch flags [inlet_sponge, far_field_once] | [[False, False]] | [[True, True]] | [[False, False]] |
| steps stitched | 4000 | 4000 | 4000 |
| flow-throughs | 2.000 | 2.000 | 2.000 |
| dKE odd/even rel, full window | 1.517e-04 | 9.171e-04 | 0.001 |
| dKE odd/even rel, late half | 1.564e-04 | 0.002 | 0.001 |
| Nyquist RMS amp / scale, full | 1.669e-04 | 4.525e-04 | 7.590e-04 |
| Nyquist RMS amp / scale, late | 2.030e-04 | 8.980e-04 | 5.657e-04 |
| Nyquist bin / strongest other bin, full | 3.903e-06 | 0.005 | 9.792e-05 |
| Nyquist bin / strongest other bin, late | 9.364e-06 | 0.030 | 2.063e-04 |
| Nyquist share of detrended variance, late | 8.596e-06 | 0.016 | 9.349e-05 |
| dominant period (steps), late | 2000.000 | 1000.000 | 2000.000 |
| tool label, late half | transient | sub_nyquist_oscillation | sub_nyquist_oscillation |
| tool gate trips, late half | none | odd_even_rel | odd_even_rel |
| prereg criterion 1 (odd/even < 1e-3), full / late | yes / yes | yes / no | no / no |
| prereg criterion 2 (amp < 1e-3 and bin < 3x), full / late | yes / yes | yes / yes | yes / yes |
| block (20-step) odd/even amplitude, max over the last 1000 steps | 0.018 | 0.009 | 0.014 |
| block (20-step) odd/even amplitude, median over the last 1000 steps | 0.006 | 0.004 | 0.006 |
| first block with odd/even >= 1e-3 (step) | 1901 | 1921 | 1301 |
| worst dKE odd/even in 250-step windows after step 1000 | 0.010 | 0.006 | 0.007 |
| worst dKE odd/even in 100-step windows after step 1000 | 0.011 | 0.007 | 0.013 |
| first 250-step window with odd/even >= 1e-3 (start step) | 1751 | 2001 | 1251 |
| first 100-step window with odd/even >= 1e-3 (start step) | 1901 | 2001 | 1301 |
| sustained >= 2 flow-throughs | yes | yes | yes |
| **stability gate (prereg + tool)** | yes | no | no |

## 4. Late-window growth rate of the Nyquist amplitude (per step)

| window | B0 | A1 | B2 |
|---|---|---|---|
| full window, steps 1..N (block 20) | 0.004 | 0.004 | 0.003 |
| late half (primary: drift-robust joint fit, block 20) | 1.529e-04 | 5.501e-04 | -8.253e-05 |
| last 1000 steps (block 20) | 8.557e-04 | 0.002 | 4.733e-04 |
| late half, SP1 tool block odd/even estimator | 1.254e-04 | 4.818e-04 | -1.658e-04 |
| late half, |dKE| estimator | 1.764e-04 | 3.410e-04 | -1.339e-04 |
| late half, R^2 of the log-linear fit | 0.005 | 0.044 | 0.002 |
| late half, fit window (steps) | [2000, 4000] | [2000, 4000] | [2000, 4000] |
| C_T (control volume) alternation rate, late half | 2.432e-04 | 0.002 | 8.837e-05 |

## 5. Field-level hot spot (last job of each arm)

| quantity | B0 | A1 | B2 |
|---|---|---|---|
| full-domain Nyquist argmax x (0 = inlet plane) | 0 | 106 | 0 |
| full-domain max Nyquist amplitude | 0.015 | 0.004 | 0.008 |
| full-domain mean Nyquist amplitude (fluid) | 2.963e-07 | 6.585e-09 | 3.304e-07 |
| near-wall RMS amplitude | 0.002 | 3.260e-04 | 9.585e-04 |
| far-field RMS amplitude | 8.296e-04 | 1.823e-04 | 4.921e-04 |
| amplitude share, near wall / far field / first two x planes | 0.026 / 0.974 / 0.110 | 0.060 / 0.940 / 0.123 | 0.032 / 0.968 / 0.101 |
| sign-flip rate over Nyquist-active cells (supporting, < 0.25) | n/a | n/a | n/a |
| amplitude-weighted sign-flip rate | 0.243 | 0.296 | 0.211 |

## 6. B0 (fp64) vs B2 (fp32): is fp32 only the seed?

| quantity | value |
|---|---|
| fp64 late growth rate (per step) | 1.529e-04 |
| fp32 late growth rate (per step) | -8.253e-05 |
| first-block |dKE| amplitude, fp64 / fp32 | 2.000e-04 / 2.029e-04 |
| last-block |dKE| amplitude, fp64 / fp32 | 0.053 / 0.073 |
| rate ratio fp32/fp64 | -0.540 |
| first 20-step block with odd/even >= 1e-3, fp64 / fp32 (step) | 1901 / 1301 |
| largest block amplitude in the last 1000 steps, fp64 / fp32 | 0.018 / 0.014 |
| seed ratio fp32/fp64 | 1.015 |
| fp32 grows at least as fast as fp64 (prereg prediction) | no |

## 7. D2 — fp64 L=30 diagnostics (1000 steps each)

| case | late growth rate | late dKE odd/even | ratio to base | late Nyquist amp rel | late label | C_T alternation rate | argmax x | mode above gate | at noise floor |
|---|---|---|---|---|---|---|---|---|---|
| channel | 0.004 | 0.001 | 179.318 | 5.389e-04 | sub_nyquist_oscillation | 8.620e-04 | 1 | yes | no |
| nu10 | 0.020 | 1.495e-06 | 0.250 | 1.038e-06 | stationary | 0.013 | 1 | no | yes |
| ramp0 | -5.063e-04 | 2.378e-04 | 39.693 | 2.985e-04 | transient | 0.006 | 36 | no | no |
| solid_flatplate | 0.015 | 5.992e-06 | 1.000 | 1.210e-06 | stationary | 0.019 | 1 | no | yes |
| farfield_once | 0.006 | 0.005 | 769.715 | 0.002 | sub_nyquist_oscillation | 0.008 | 0 | yes | no |
| base | 0.015 | 5.992e-06 | 1.000 | 1.210e-06 | stationary | 0.015 | 1 | no | yes |

Frozen fp32 SP1 references (same estimator, shorter windows):

| reference | steps | late growth rate | late window steps | late dKE odd/even | C_T alternation rate |
|---|---|---|---|---|---|
| E0b_L30_base | 464 | 0.012 | 232 | 4.185e-05 | 0.006 |
| E1_L30_channel | 460 | 0.010 | 230 | 1.048e-04 | -0.011 |
| E2a_L30_nu3 | 475 | 0.015 | 238 | 4.964e-05 | 0.005 |
| E7_L30_inlet_sponge | 446 | 0.018 | 223 | 5.885e-05 | 0.010 |

Cases with the mode above the gate in the late half: channel, farfield_once. 
Cases at the noise floor (below a tenth of the gate): nu10, solid_flatplate, base. 
The fp64 base control itself stays at 5.992e-06 in the late half, so within 1000 steps no case demonstrates the suppression of a growing mode: the cases above the gate (channel, farfield_once) excite it instead. A growth rate fitted on a noise-floor amplitude is not meaningful.

## 8. Prereg predictions vs measurements

| prereg item | prediction (verbatim) | measured |
|---|---|---|
| `fix_arm_A1.dke_odd_even_rel` | "< 1e-3 (stability gate)" | full 9.171e-04, late 0.002 |
| `fix_arm_A1.late_growth_rate_per_step` | "<= 0" | 5.501e-04 |
| `control_B0_fp64.late_growth_rate_per_step` | "0.005 to 0.05 (measured range at L=30 fp32: 0.011 in the channel, 0.044 for the force alternation)" | 1.529e-04 |
| `control_B2_fp32.late_growth_rate_per_step` | ">= the fp64 control rate (larger round-off seed)" | -8.253e-05 |
| `steps` / `flow_throughs` | 4000 / 2.0 | B0: 4000 / 2.000, A1: 4000 / 2.000, B2: 4000 / 2.000 |
| `predicted_sign` | "late-window growth rate of the Nyquist mode amplitude: <= 0 per step in the fix arm (A1), > 0 in the as-is fp64 control (B0); the fp32 as-is control (B2) grows fastest" | B0: 1.529e-04, A1: 5.501e-04, B2: -8.253e-05 |

## 9. Job ledger

| prefix | job | arm / case | start | steps | wall s | rc | s/step | dtype |
|---|---|---|---|---|---|---|---|---|
| sasp1_b0_fp64 | 1 | B0 | 0 | 218 | 780.3 | 3 | 3.5793 | torch.float64 |
| sasp1_b0_fp64 | 2 | B0 | 200 | 50 | 98.6 | 4 | 1.9724 | torch.float64 |
| sasp1_b0_fp64 | 3 | B0 | 250 | 259 | 871.3 | 3 | 3.3642 | torch.float64 |
| sasp1_b0_fp64 | 4 | B0 | 500 | 252 | 711.5 | 0 | 2.8234 | torch.float64 |
| sasp1_b0_fp64 | 5 | B0 | 752 | 300 | 629.7 | 0 | 2.0990 | torch.float64 |
| sasp1_b0_fp64 | 6 | B0 | 1052 | 362 | 872.1 | 3 | 2.4090 | torch.float64 |
| sasp1_b0_fp64 | 7 | B0 | 1410 | 352 | 837.0 | 0 | 2.3779 | torch.float64 |
| sasp1_b0_fp64 | 8 | B0 | 1762 | 238 | 489.4 | 3 | 2.0564 | torch.float64 |
| sasp1_b0_fp64 | 9 | B0 | 2000 | 410 | 871.9 | 3 | 2.1266 | torch.float64 |
| sasp1_b0_fp64 | 10 | B0 | 2410 | 392 | 871.8 | 3 | 2.2240 | torch.float64 |
| sasp1_b0_fp64 | 11 | B0 | 2800 | 382 | 846.9 | 0 | 2.2171 | torch.float64 |
| sasp1_b0_fp64 | 12 | B0 | 3182 | 373 | 871.2 | 3 | 2.3356 | torch.float64 |
| sasp1_b0_fp64 | 13 | B0 | 3550 | 220 | 433.6 | 3 | 1.9711 | torch.float64 |
| sasp1_b0_fp64 | 14 | B0 | 3770 | 230 | 502.7 | 0 | 2.1855 | torch.float64 |
| sasp1_a1_fix_fp64 | 1 | A1 | 0 | 271 | 781.2 | 3 | 2.8826 | torch.float64 |
| sasp1_a1_fix_fp64 | 2 | A1 | 250 | 50 | 101.4 | 4 | 2.0273 | torch.float64 |
| sasp1_a1_fix_fp64 | 3 | A1 | 300 | 272 | 872.4 | 3 | 3.2073 | torch.float64 |
| sasp1_a1_fix_fp64 | 4 | A1 | 550 | 264 | 804.3 | 0 | 3.0466 | torch.float64 |
| sasp1_a1_fix_fp64 | 5 | A1 | 814 | 278 | 839.6 | 0 | 3.0200 | torch.float64 |
| sasp1_a1_fix_fp64 | 6 | A1 | 1092 | 282 | 603.7 | 0 | 2.1409 | torch.float64 |
| sasp1_a1_fix_fp64 | 7 | A1 | 1374 | 106 | 184.9 | 3 | 1.7442 | torch.float64 |
| sasp1_a1_fix_fp64 | 8 | A1 | 1480 | 399 | 872.0 | 3 | 2.1854 | torch.float64 |
| sasp1_a1_fix_fp64 | 9 | A1 | 1870 | 80 | 157.3 | 3 | 1.9668 | torch.float64 |
| sasp1_a1_fix_fp64 | 10 | A1 | 1950 | 375 | 870.6 | 3 | 2.3215 | torch.float64 |
| sasp1_a1_fix_fp64 | 11 | A1 | 2320 | 366 | 828.1 | 0 | 2.2625 | torch.float64 |
| sasp1_a1_fix_fp64 | 12 | A1 | 2686 | 376 | 844.0 | 0 | 2.2446 | torch.float64 |
| sasp1_a1_fix_fp64 | 13 | A1 | 3062 | 378 | 770.6 | 0 | 2.0386 | torch.float64 |
| sasp1_a1_fix_fp64 | 14 | A1 | 3440 | 190 | 370.8 | 3 | 1.9516 | torch.float64 |
| sasp1_a1_fix_fp64 | 15 | A1 | 3630 | 370 | 845.5 | 0 | 2.2852 | torch.float64 |
| sasp1_b2_fp32 | 1 | B2 | 0 | 366 | 152.0 | 0 | 0.4153 | torch.float32 |
| sasp1_b2_fp32 | 2 | B2 | 366 | 823 | 780.5 | 3 | 0.9483 | torch.float32 |
| sasp1_b2_fp32 | 3 | B2 | 1150 | 50 | 34.0 | 4 | 0.6792 | torch.float32 |
| sasp1_b2_fp32 | 4 | B2 | 1200 | 1063 | 870.6 | 3 | 0.8190 | torch.float32 |
| sasp1_b2_fp32 | 5 | B2 | 2250 | 910 | 870.3 | 3 | 0.9564 | torch.float32 |
| sasp1_b2_fp32 | 6 | B2 | 3160 | 840 | 822.0 | 0 | 0.9786 | torch.float32 |
| sasp1_b0_fp64 | 0 | probe | 0 | 50 | 101.2 | 0 | 2.0245 | torch.float64 |
| sasp1_l30_fp64 | 1 | channel | 0 | 1000 | 348.6 | 0 | 0.3486 | torch.float64 |
| sasp1_l30_fp64 | 1 | nu10 | 0 | 1000 | 273.8 | 0 | 0.2738 | torch.float64 |
| sasp1_l30_fp64 | 1 | ramp0 | 0 | 1000 | 359.5 | 0 | 0.3595 | torch.float64 |
| sasp1_l30_fp64 | 1 | solid_flatplate | 0 | 1000 | 302.4 | 0 | 0.3024 | torch.float64 |
| sasp1_l30_fp64 | 1 | farfield_once | 0 | 450 | 121.5 | 3 | 0.2701 | torch.float64 |
| sasp1_l30_fp64 | 2 | farfield_once | 450 | 550 | 122.6 | 0 | 0.2229 | torch.float64 |
| sasp1_l30_fp64 | 1 | base | 0 | 120 | 44.7 | 3 | 0.3724 | torch.float64 |
| sasp1_l30_fp64 | 2 | base | 120 | 160 | 50.1 | 3 | 0.3132 | torch.float64 |
| sasp1_l30_fp64 | 3 | base | 280 | 720 | 182.0 | 0 | 0.2528 | torch.float64 |

Split plan derived from the timing probe: chunk 346 steps at 2.0245 s/step, 12 jobs per arm, soft budget 780 s.

## 10. Completion levels

| level | status | evidence |
|---|---|---|
| P0 | done | `tools/suboff_accuracy/sp1_d1_run.py` (arms, split plan), this file section 9 |
| P1 | done | `src/tensorlbm/suboff_wallmodel_les_runner.py` flags, `tools/suboff_accuracy/sp1_d1_test_switch.py` |
| P2 | incomplete | `docs/suboff_accuracy/SP1_D2_results.json`, `SP1_data/D2_*.json` |
| P3 | done | `SP1_data/D1_<arm>_j*.json`, this file section 9 |
| P4 | done | this file sections 1, 3-8 |
| P5 | done | this file (committed, clean worktree at finish) |

## 11. Limitations

- The field frames behind the block maps are stored by sp1_micro.py as float32 in both precisions (frozen file), so the field-level amplitude maps of the fp64 arms carry a ~1e-7 quantisation floor; the scalar gate series are fp64.
- sp1_micro.py writes configuration.precision='fp32' as a constant; driver.dtype_observed (dtype of the populations entering the collision kernel) is the authoritative precision and is asserted here.
- The primary growth-rate estimator is a per-block least-squares fit of 1 + t + (-1)^t (block 20 steps); the plain block odd/even estimator of sp1_period2 and a |dKE| estimator are reported next to it, and the verdict is marked when the tool estimator would flip it. The D2 cases have 1000 steps, so their late windows are 500 steps.
- A job stopped by the soft budget only contributes the steps up to its checkpoint; the stitched series never mixes two realisations of the same step.
- Only the stability gate is decided here; no C_T accuracy claim is made (the prereg's C_T interval belongs to D3).

