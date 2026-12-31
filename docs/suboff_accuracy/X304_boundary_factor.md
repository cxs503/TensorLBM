# X304 -- boundary-factor audit of the SP1 period-2 boundary-pump claim

Preregistered 2026-12-31T15:59:41Z (kind: audit; target: SP1 boundary-pump claim + X299 fp64 sponge invariance). Generated 2026-12-31T16:25:57Z.

## Verdict (machine decision, predeclared rules)

- verdict: **falsified**
- boundary treatment suppresses the field mode in arm(s) P1,P2: SP1's boundary-pump claim is supported at fp64, X304's hypothesis is falsified
- reproduction P0 vs X299 arm B: g ratio 1, amplitude ratio 1 (windows [0.5, 2.0] / [0.33, 3.0])

## Arms (all fp64, L=20, grid 40x20x20, Re=5e5, Ma=0.1, bgk_smag)

| arm | geometry | inlet sponge | far-field/step | steps | rc | s/step | field ux g (/step) | g r2 | full-domain ux Nyquist max | argmax (z,y,x) | tail3 C_T-CV (/step) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | suboff | no | 2 | 600 | 0 | 0.16 | 0.0126 | 0.772 | 4.551e-05 | [10, 10, 28] | -0.004828 |
| P1 | suboff | no | 1 | 600 | 0 | 0.129 | -0.004736 | 0.99 | 4.566e-05 | [10, 10, 28] | -0.02668 |
| P2 | suboff | yes | 1 | 600 | 0 | 0.133 | -0.006526 | 0.999 | 4.55e-05 | [10, 10, 28] | 0.001922 |
| P3 | channel | no | 2 | 600 | 0 | 0.148 | 0.0004798 | 0.516 | 0.0002522 | [9, 6, 1] | 0.05406 |
| P4 | channel | yes | 1 | 600 | 0 | 0.129 | 0.0008286 | 0.907 | 0.007493 | [19, 0, 37] | 0.004113 |

## Predeclared ratios

| ratio | value |
|---|---|
| g_ratio_P1_over_P0 | -0.3759 |
| g_ratio_P2_over_P0 | -0.518 |
| g_ratio_P3_over_P0 | 0.03808 |
| g_ratio_P4_over_P2 | -0.127 |
| amp_ratio_P1_over_P0 | 1.003 |
| amp_ratio_P2_over_P0 | 0.9997 |
| amp_ratio_P3_over_P0 | 5.54 |
| amp_ratio_P4_over_P2 | 164.7 |
| g_ratio_X299_C_over_B (archived X299 B/C) | 1.452 |
| amp_ratio_X299_C_over_B (archived X299 B/C) | 1.019 |
| sponge_invariance_in_archived_evidence (archived X299 B/C) | yes |

## Per-block field-mode envelopes (diagnostic, not part of the decision)

- P0 mode_rms_per_block: [8.899e-07, 2.695e-06, 3.76e-06, 4.143e-06, 4.09e-06, 3.807e-06, 3.397e-06, 2.89e-06, 2.345e-06, 1.859e-06, 1.484e-06, 1.203e-06, 1.086e-06, 1.78e-06, 5.475e-06]
- P0 mode_max_per_block: [1.908e-05, 5.559e-05, 8.656e-05, 9.655e-05, 0.0001021, 0.0001012, 8.739e-05, 6.594e-05, 4.385e-05, 3.085e-05, 2.316e-05, 1.788e-05, 1.66e-05, 6.442e-05, 0.0001842]
- P1 mode_rms_per_block: [8.898e-07, 2.694e-06, 3.759e-06, 4.142e-06, 4.09e-06, 3.81e-06, 3.402e-06, 2.902e-06, 2.365e-06, 1.885e-06, 1.51e-06, 1.213e-06, 9.687e-07, 7.944e-07, 6.891e-07]
- P1 mode_max_per_block: [1.908e-05, 5.562e-05, 8.669e-05, 9.681e-05, 0.0001022, 0.0001015, 8.773e-05, 6.638e-05, 4.451e-05, 3.204e-05, 2.451e-05, 1.614e-05, 1.201e-05, 8.424e-06, 7.988e-06]
- P2 mode_rms_per_block: [8.275e-07, 2.544e-06, 3.548e-06, 3.814e-06, 3.613e-06, 3.196e-06, 2.682e-06, 2.148e-06, 1.671e-06, 1.291e-06, 1.001e-06, 7.75e-07, 5.93e-07, 4.524e-07, 3.553e-07]
- P2 mode_max_per_block: [1.907e-05, 5.558e-05, 8.641e-05, 9.653e-05, 0.0001022, 0.000102, 8.887e-05, 6.806e-05, 4.66e-05, 2.895e-05, 1.742e-05, 1.077e-05, 7.87e-06, 5.365e-06, 5.068e-06]
- P3 mode_rms_per_block: [6.069e-06, 2.614e-05, 7.227e-05, 0.0001235, 0.0001617, 0.0001985, 0.0001927, 0.0002002, 0.0001875, 0.0002103, 0.0002096, 0.0002088, 0.0002059, 0.0002075, 0.000222]
- P3 mode_max_per_block: [4.663e-05, 0.0002993, 0.000743, 0.0007446, 0.001081, 0.001269, 0.001386, 0.001364, 0.001219, 0.0015, 0.001436, 0.001227, 0.001371, 0.001169, 0.001381]
- P4 mode_rms_per_block: [2.593e-05, 0.0001152, 0.0004885, 0.0006522, 0.0004754, 0.0003966, 0.0004553, 0.0005548, 0.0006008, 0.0006249, 0.0006532, 0.0006785, 0.0007148, 0.0007159, 0.0007574]
- P4 mode_max_per_block: [0.0005724, 0.001061, 0.004454, 0.008075, 0.008845, 0.005269, 0.01082, 0.01274, 0.01359, 0.01348, 0.01429, 0.01483, 0.0139, 0.009682, 0.01043]

## Post-hoc diagnostics (descriptive, NOT predeclared)

| arm | last-block mode max | ratio over P0 | last-block mode rms | ratio over P0 |
|---|---|---|---|---|
| P0 | 0.0001842 | 1 | 5.475e-06 | 1 |
| P1 | 7.988e-06 | 0.04337 | 6.891e-07 | 0.1259 |
| P2 | 5.068e-06 | 0.02751 | 3.553e-07 | 0.06489 |
| P3 | 0.001381 | 7.497 | 0.000222 | 40.55 |
| P4 | 0.01043 | 56.62 | 0.0007574 | 138.3 |

- max relative difference of the per-block mode rms against P0 over blocks 1-8: {"P1": 0.004152249134948116, "P2": 0.2567474048442906, "P3": 68.27335640138408, "P4": 190.97231833910038}
- first block whose mode rms differs from P0 by more than 1%: {"P1": 10, "P2": 1, "P3": 1, "P4": 1}

## Minimal patch under test (single far-field application)

```diff
--- a/src/tensorlbm/suboff_wallmodel_les_runner.py
+++ b/src/tensorlbm/suboff_wallmodel_les_runner.py
@@ -486,5 +486,5 @@
             f, sigma, velocity_target=(config.lattice_speed, 0.0, 0.0)
         )
-        f = outer(f)
+        f = f  # X304 variant: post-sponge far-field application skipped (single outer)
         cv_result = observe_control_volume_force(old, f, post, cv, solid=solid, periodic_axes=())
         cv_force = float(cv_result.force_on_body[0].item())
```

## Notes and limits

- All arms are container micro runs (L=20, grid 40x20x20, fp64, <=600 steps, wall-clock budget <=105 s): flow-through is 0.87, every run is non-stationary, no C_T accuracy claim is made and no reference value is used.
- The harness hard-codes precision='fp32' in its configuration block; the actual dtype is evidenced by the recorder dtype set of every arm.
- The metric 'field_ux_late_growth_rate_per_step' is X299's late-window growth rate of the roi-field ux Nyquist mode; the per-block envelopes are reported next to it because a late-window rate can be driven by a transient regrowth.
