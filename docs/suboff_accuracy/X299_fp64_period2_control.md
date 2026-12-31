# X299 — field-level fp32/fp64 control for the SP1 period-2 mechanism (f)

Preregistration: `prereg/X299.json` — blind prediction plus three append-only updates (metric refinement, the clamp discovery, and the post-falsification additions), all written before the corresponding runs.  Every number below is injected from `docs/suboff_accuracy/X299_fp64_period2_control.json`.

## Arms

| arm | dtype | sponge | L | steps | s/step | g (per step) | detected | r2 | late-window g | tail3 g | ke_roi g | field ux g |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X299_A_L20_fp32 | fp32 | no | 20 | 600 | 0.119 | 0.0262 | yes | 0.9979 | 0.03773 | 0.007909 | -0.003966 | 0.01484 |
| X299_B_L20_fp64 | fp64 | no | 20 | 600 | 0.153 | -0.00596 | yes | 0.9509 | 0.01903 | -0.004828 | 0.01993 | 0.0126 |
| X299_C_L20_fp64_sponge | fp64 | yes | 20 | 600 | 0.162 | -0.004368 | yes | 0.9675 | 0.02543 | 0.0613 | -0.00479 | 0.0183 |
| X299_D_L20_fp32_sponge | fp32 | yes | 20 | 600 | 0.119 | n/a | no | n/a | 0.02553 | 0.01937 | 0.03735 | 0.0188 |

## Link arms (not part of the decision; different grid or step budget)

| arm | dtype | L | steps | g (per step) | tail3 g | field ux g |
|---|---|---|---|---|---|---|
| X299_E_L30_fp32 | fp32 | 30 | 440 | -0.006385 | 0.04922 | 0.009334 |

## Decision (predeclared rule)

- verdict: **PREDICTION_FALSIFIED**
- R = g_fp64 / g_fp32 = -0.2275 (log10 R = n/a)
- reason: the fp64 arm's rate is non-positive or below the detection floor, i.e. R <= 0.1: the fp32 arm's stalled collision viscosity acts as a pump, not only a seed
- comparability: ok
- control validity (fp64 viscosity recovery at C_s=0): True

Full-domain Nyquist amplitude of ux (last even window):

| arm | max amplitude | argmax (z, y, x) | mean amplitude |
|---|---|---|---|
| X299_A_L20_fp32 | 0.02748 | [10, 10, 3] | -2.44e-06 |
| X299_B_L20_fp64 | 4.551e-05 | [10, 10, 28] | -6.644e-08 |
| X299_C_L20_fp64_sponge | 4.636e-05 | [10, 10, 28] | -1.471e-07 |
| X299_D_L20_fp32_sponge | 0.008933 | [10, 10, 3] | -1.995e-06 |

## Absorbing-inlet contrast

- fp32 sponge force growth: n/a per step (tail3 diagnostic 0.01937; ratio to the fp32 base arm n/a)
- fp64 sponge force growth: -0.004368 per step (ratio to the fp64 base arm 0.7329)
- field ux Nyquist growth, fp32 sponge arm: 0.0188 per step
- field ux Nyquist growth, fp64 sponge arm: 0.0183 per step

## Impact of the measured clamp floor on runner-path configurations

Measured clamp floor (single application, C_s = 0, fp64): delta_eff = 0.0001.  The table is computed from that measured floor; it is a property of the runner path only (the pure-BGK kernel and the GEMM fast path show no clamp).

| case | delta nominal | delta effective | viscosity ratio | Re effective |
|---|---|---|---|---|
| SP1 micro arm L=30, Re=5e5, Ma=0.1 | 1.039e-05 | 0.0001 | 9.623 | 5.196e+04 |
| X299 micro arm L=20, Re=5e5, Ma=0.1 | 6.928e-06 | 0.0001 | 14.43 | 3.464e+04 |
| anchor ladder L=60, Re=1.1647e7, u=0.06 | 9.273e-07 | 0.0001 | 107.8 | 1.08e+05 |
| anchor ladder L=90, Re=1.1647e7, u=0.06 | 1.391e-06 | 0.0001 | 71.9 | 1.62e+05 |
| anchor ladder L=120, Re=1.1647e7, u=0.06 | 1.855e-06 | 0.0001 | 53.92 | 2.16e+05 |
| benchmark grid G1 L=40, resolved Re=1e5, u=0.06 | 7.2e-05 | 0.0001 | 1.389 | 7.2e+04 |
| benchmark grid G0 L=30, resolved Re=1e5, u=0.06 | 5.4e-05 | 0.0001 | 1.852 | 5.4e+04 |

## Probe: effective relaxation time of the runner's collision operator

Single application on a pure shear-stress deviation (`tau_eff` is exact, no fit). The runner's `bgk_smag` kernel is `collide_smagorinsky_bgk3d`, which clamps `tau_eff >= 0.5001`.

| delta (nominal) | C_s | dtype | delta_eff | delta_eff / delta |
|---|---|---|---|---|
| 1e-06 | 0 | fp32 | 0.000100292 | 100.3 |
| 1e-06 | 0 | fp64 | 0.0001 | 100 |
| 1e-06 | 0.05 | fp32 | 0.000100292 | 100.3 |
| 1e-06 | 0.05 | fp64 | 0.0001 | 100 |
| 3e-06 | 0 | fp32 | 0.000100292 | 33.43 |
| 3e-06 | 0 | fp64 | 0.0001 | 33.33 |
| 3e-06 | 0.05 | fp32 | 0.000100292 | 33.43 |
| 3e-06 | 0.05 | fp64 | 0.0001 | 33.33 |
| 1e-05 | 0 | fp32 | 0.000100292 | 10.03 |
| 1e-05 | 0 | fp64 | 0.0001 | 10 |
| 1e-05 | 0.05 | fp32 | 0.000105572 | 10.56 |
| 1e-05 | 0.05 | fp64 | 0.000105439 | 10.54 |
| 3e-05 | 0 | fp32 | 0.000100292 | 3.343 |
| 3e-05 | 0 | fp64 | 0.0001 | 3.333 |
| 3e-05 | 0.05 | fp32 | 0.000125449 | 4.182 |
| 3e-05 | 0.05 | fp64 | 0.000125435 | 4.181 |
| 0.0001 | 0 | fp32 | 0.000100292 | 1.003 |
| 0.0001 | 0 | fp64 | 0.0001 | 1 |
| 0.0001 | 0.05 | fp32 | 0.000195343 | 1.953 |
| 0.0001 | 0.05 | fp64 | 0.000195422 | 1.954 |
| 0.0003 | 0 | fp32 | 0.000299755 | 0.9992 |
| 0.0003 | 0 | fp64 | 0.0003 | 1 |
| 0.0003 | 0.05 | fp32 | 0.000395193 | 1.317 |
| 0.0003 | 0.05 | fp64 | 0.000395384 | 1.318 |
| 0.001 | 0 | fp32 | 0.00100006 | 1 |
| 0.001 | 0 | fp64 | 0.001 | 1 |
| 0.001 | 0.05 | fp32 | 0.00109514 | 1.095 |
| 0.001 | 0.05 | fp64 | 0.00109525 | 1.095 |

Pure BGK control and the production GEMM fast path (both without the clamp) at the same deltas:

| delta (nominal) | operator | dtype | delta_eff | delta_eff / delta |
|---|---|---|---|---|
| 1e-06 | pure_bgk | fp32 | 1.24177e-06 | 1.242 |
| 1e-06 | pure_bgk | fp64 | 1e-06 | 1 |
| 3e-06 | pure_bgk | fp32 | 2.79398e-06 | 0.9313 |
| 3e-06 | pure_bgk | fp64 | 3e-06 | 1 |
| 1e-05 | pure_bgk | fp32 | 9.9343e-06 | 0.9934 |
| 1e-05 | pure_bgk | fp64 | 1e-05 | 1 |
| 3e-05 | pure_bgk | fp32 | 2.98041e-05 | 0.9935 |
| 3e-05 | pure_bgk | fp64 | 3e-05 | 1 |
| 0.0001 | pure_bgk | fp32 | 0.000100292 | 1.003 |
| 0.0001 | pure_bgk | fp64 | 0.0001 | 1 |
| 0.0003 | pure_bgk | fp32 | 0.000299755 | 0.9992 |
| 0.0003 | pure_bgk | fp64 | 0.0003 | 1 |
| 0.001 | pure_bgk | fp32 | 0.00100006 | 1 |
| 0.001 | pure_bgk | fp64 | 0.001 | 1 |
| 1e-06 | gemm | fp32 | 1.24177e-06 | 1.242 |
| 1e-06 | gemm | fp64 | 1e-06 | 1 |
| 3e-06 | gemm | fp32 | 2.79398e-06 | 0.9313 |
| 3e-06 | gemm | fp64 | 3e-06 | 1 |
| 1e-05 | gemm | fp32 | 9.9343e-06 | 0.9934 |
| 1e-05 | gemm | fp64 | 1e-05 | 1 |
| 3e-05 | gemm | fp32 | 3.01146e-05 | 1.004 |
| 3e-05 | gemm | fp64 | 3e-05 | 1 |
| 0.0001 | gemm | fp32 | 9.99819e-05 | 0.9998 |
| 0.0001 | gemm | fp64 | 0.0001 | 1 |
| 0.0003 | gemm | fp32 | 0.000299755 | 0.9992 |
| 0.0003 | gemm | fp64 | 0.0003 | 1 |
| 0.001 | gemm | fp32 | 0.00100037 | 1 |
| 0.001 | gemm | fp64 | 0.001 | 1 |

## Probe: viscosity recovery over 4000 collisions (C_s = 0)

| operator | dtype | eps | e (vs nominal delta) | e (vs operator delta_eff) | decision |
|---|---|---|---|---|---|
| smagorinsky_bgk | fp32 | 0.03 | 13.44 | 0.0004881 | PASS_1PCT |
| smagorinsky_bgk | fp32 | 0.003 | 13.44 | -0.002784 | PASS_1PCT |
| smagorinsky_bgk | fp32 | 0.0003 | 13.32 | -0.001362 | PASS_1PCT |
| smagorinsky_bgk | fp32 | 0.0001 | 13.09 | -0.04752 | PASS_5PCT |
| smagorinsky_bgk | fp32 | 3e-05 | 0.2127 | -0.9324 | FAIL_STALL |
| smagorinsky_bgk | fp32 | 1e-05 | -1 | -1 | FAIL_STALL |
| smagorinsky_bgk | fp64 | 0.03 | 13.43 | 1.11e-12 | PASS_1PCT |
| smagorinsky_bgk | fp64 | 0.003 | 13.43 | 6.661e-12 | PASS_1PCT |
| smagorinsky_bgk | fp64 | 0.0003 | 13.43 | 1.11e-11 | PASS_1PCT |
| smagorinsky_bgk | fp64 | 0.0001 | 13.43 | 3.708e-10 | PASS_1PCT |
| smagorinsky_bgk | fp64 | 3e-05 | 13.43 | 3.619e-10 | PASS_1PCT |
| smagorinsky_bgk | fp64 | 1e-05 | 13.43 | -1.302e-09 | PASS_1PCT |
| pure_bgk | fp32 | 0.03 | -0.00205 | -0.005748 | PASS_1PCT |
| pure_bgk | fp32 | 0.003 | -0.04872 | -0.07697 | FAIL |
| pure_bgk | fp32 | 0.0003 | -0.1703 | -0.3828 | FAIL_STALL |
| pure_bgk | fp32 | 0.0001 | -1 | n/a | FAIL_STALL |
| pure_bgk | fp32 | 3e-05 | -1 | n/a | FAIL_STALL |
| pure_bgk | fp32 | 1e-05 | -1 | n/a | FAIL_STALL |
| pure_bgk | fp64 | 0.03 | 0 | 1.602e-11 | PASS_1PCT |
| pure_bgk | fp64 | 0.003 | 0 | 1.923e-10 | PASS_1PCT |
| pure_bgk | fp64 | 0.0003 | -1.602e-11 | 0 | PASS_1PCT |
| pure_bgk | fp64 | 0.0001 | -4.807e-11 | 4.15e-09 | PASS_1PCT |
| pure_bgk | fp64 | 3e-05 | -8.012e-11 | 1.602e-09 | PASS_1PCT |
| pure_bgk | fp64 | 1e-05 | -1.362e-09 | -2.471e-08 | PASS_1PCT |

- predeclared control gate (fp64 |e| <= 0.05 at the **nominal** delta): max |e| = 13.43 -> valid = False
- re-derived control gate (|e| <= 0.05 at the **operator** delta_eff): fp64 max |e| = 1.302e-09 -> fp64 control valid = True
- fp32 max |e| at the operator delta_eff = 1 -> fp32 stall detected = True (the low-amplitude rows carry the stall)
- fp32 stall amplitude ladder (|e| >= 0.20 at the operator delta_eff): [1e-05, 3e-05]; largest stalled amplitude = 3e-05
- pure-BGK fp32 stall at the nominal delta (X17 mechanism): max |e| = 1 (stalled = True); fp64 control 1.362e-09

## Mechanism reading

The two results have to be read together.  (1) The runner's own collision operator clamps `tau_eff >= 0.5001`, so at the SP1 micro configuration the effective collision viscosity is an order of magnitude above the nominal one, in both precisions.  (2) Even at that clamped `delta_eff`, the fp32 stress relaxation stalls once the deviation amplitude drops below the ladder value reported above, while fp64 stays exact to ~1e-9.  The grid-scale mode lives where the stress amplitude is small (the far field, next to the inlet plane), so the fp32 arm relaxes nothing there and the mode is pumped; the fp64 arm relaxes it and the force alternation decays.  The mode's *growth rate* is nearly identical in both precisions, so fp64 postpones the instability by roughly ln(amplitude ratio)/rate steps rather than removing it.

## Scope and limits

- Container micro arms only; no remote job was submitted (the remote queue gate was closed at preregistration time).
- The arms cover fewer than two flow-through times, so the SP1 stability gate is **not** evaluated and no C_T accuracy claim is made; no experimental reference is compared.
- The growth rates are mechanism diagnostics on a coarse stepped geometry; they are not an accuracy statement about the SUBOFF main anchor.
- Independent review pending; the executor does not self-approve.
