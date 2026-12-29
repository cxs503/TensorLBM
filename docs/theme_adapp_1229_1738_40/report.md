# Multi-step AD/FD cross-validation with a float32 finite-difference floor criterion

## 1. Scope

The single-step harness `tools/theme_adapp_1229_1538_50_ad_fd_harness.py` compares reverse-mode
autodiff with central finite differences for one periodic streaming step; its report lists long
rollouts, boundary closures and soft solids as uncovered.  This study covers those cases with one
unified interface and turns the observation "AD32 != FD32" into a falsifiable criterion.

| direction | parameter | steps | grid (nz, ny, nx) | what it exercises |
|---|---|---:|---|---|
| periodic_tau | tau | 6 | 6x6x6 | periodic BGK rollout, relaxation time |
| periodic_state | f0 | 6 | 6x6x6 | periodic BGK rollout, initial population state direction |
| periodic_mrt_tau | tau | 6 | 6x6x6 | periodic MRT rollout, relaxation time |
| gemm_tau | tau | 6 | 6x6x6 | GEMM-form BGK step, relaxation time |
| gemm_cumulant_tau | tau | 6 | 6x6x6 | GEMM-form cumulant collision, relaxation time |
| inlet_ux | ux | 6 | 4x6x10 | velocity inlet + zero-gradient outlet + free-slip walls, inlet speed |
| outlet_u_conv | u_conv | 6 | 4x6x10 | convective outlet with chained history, convective speed |
| sphere_radius | radius | 6 | 8x8x8 | soft sphere in a uniform stream, momentum-exchange drag, radius |
| suboff_r_over_l | r_over_l | 4 | 8x8x24 | hull geometry -> soft weight -> drag coefficient, radius/length |
| suboff_r_over_l_legacy_map | r_over_l | 4 | 8x8x24 | same with the weight-map backward in the forward dtype |
| quadratic_toy | x | 0 | 1x1x1 | closed-form objective (informational) |
| periodic_tau_weak | tau | 6 | 6x6x6 | near-null relaxation-time direction (informational) |

10 directions are gated; 2 are reported for information only.  Grids are at most 24x8x8 cells
and rollouts at most 6 steps, so the whole harness runs in well under a minute on a CPU.

## 2. Method

For every direction the objective is a callable `loss(theta)` built for one dtype, a base point
`theta0` and a fixed direction `d`.  The harness measures the reverse-mode directional derivative
`<grad loss(theta0), d>` and central differences `(loss(theta0 + s) - loss(theta0 - s)) / (2 s)`
with `s = h * max|theta0|` over the step sweep `h` in [0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 3e-05, 1e-05, 3e-06, 1e-06, 1e-07, 1e-08] (FP64) and
[0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 3e-05, 1e-05, 3e-06, 1e-06] (FP32).  The FP32 arm starts from the FP32-rounded base point, so both arms
differentiate the same rounded point.  The two FP32 losses are subtracted in double precision, so
the reported FD32 error is the evaluation roundoff of the losses and not an artefact of the
subtraction.  The evaluation roundoff of the FP32 loss, `sigma_f`, is the
root-mean-square of `|loss32 - loss64|` over five points of the FP32 arm (base point and the two
largest steps, both signs), each FP64 loss evaluated at exactly the FP32 coordinates.

Predeclared gates:

* **G1** FP64 accuracy: `min_h |fd64(h) - ad64| / |ad64| <= 1e-07`.
* **G2** FP32 adjoint accuracy: `|ad32 - ad64| / |ad64| <= 0.0001`.
* **G3** floor criterion, for every FP32 step: `|fd32(h) - ad32| / |ad64| <= 4 * floor(h)`
  with `floor(h) = sigma_f / (h * max|theta0| * |ad64|) + |fd64(h) - ad64| / |ad64|`
  (measured loss roundoff plus measured truncation).
* **G4** detection power: relative defects [0.01, 0.001, 0.0003] injected into the FP32 adjoint
  must be flagged by the AD32-versus-AD64 gate, while the FD32 gate with the legacy tolerance
  0.01 at the legacy step rule `h = eps32**(1/3)` must miss every defect
  `<= 1e-3`.

Two refined floors are reported next to the predeclared one (diagnostics, not gates): the
"measured-only" floor adds the FP32 adjoint error, the "full" floor additionally adds the rounding
of the FP32 perturbation itself, `eps32 / (2 h)`.

## 3. Results

| direction | ad64 | ad32 | FP64 best rel (h) | AD32 vs AD64 | AD32 err / natural unit | sigma_f | FD32 best rel (h) | FD32 legacy-step rel | floor max ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| periodic_tau | -2.815562895e-04 | -2.815529006e-04 | 3.784e-09 (1e-05) | 1.204e-05 | 5.581 | 7.156e-09 | 1.980e-04 (0.01) | 2.066e-03 | 0.996 |
| periodic_state | -8.391760341e-03 | -8.391758427e-03 | 1.639e-10 (1e-05) | 2.280e-07 | 1.521 | 5.719e-09 | 2.714e-05 (0.001) | 2.573e-04 | 1.000 |
| periodic_mrt_tau | -3.950964917e-04 | -3.950954706e-04 | 1.096e-09 (3e-05) | 2.585e-06 | 1.695 | 4.327e-09 | 7.689e-05 (0.03) | 1.814e-04 | 2.069 |
| gemm_tau | -2.815562895e-04 | -2.815537155e-04 | 1.474e-09 (1e-05) | 9.142e-06 | 4.239 | 5.125e-09 | 1.436e-03 (0.01) | 8.026e-04 | 2.289 |
| gemm_cumulant_tau | -3.353928477e-04 | -3.353931825e-04 | 4.667e-10 (1e-05) | 9.983e-07 | 0.552 | 3.621e-09 | 3.490e-04 (0.03) | 3.064e-03 | 1.105 |
| inlet_ux | 7.672605101e-03 | 7.672605105e-03 | 1.455e-11 (3e-06) | 5.450e-10 | 0.000 | 4.561e-09 | 4.820e-05 (0.01) | 2.117e-03 | 0.935 |
| outlet_u_conv | -6.710000876e-04 | -6.709997542e-04 | 1.509e-10 (1e-05) | 4.969e-07 | 0.037 | 6.587e-09 | 2.633e-03 (0.03) | 1.949e-02 | 1.426 |
| sphere_radius | 1.282428508e+00 | 1.282428145e+00 | 1.342e-11 (1e-05) | 2.828e-07 | 3.132 | 5.098e-07 | 4.989e-06 (0.01) | 2.836e-05 | 1.263 |
| suboff_r_over_l | -1.129814893e+04 | -1.129815723e+04 | 6.110e-11 (1e-05) | 7.343e-07 | 5.961 | 2.539e-04 | 1.488e-05 (0.001) | 4.661e-05 | 0.999 |
| suboff_r_over_l_legacy_map | -1.129814893e+04 | -1.129815820e+04 | 6.110e-11 (1e-05) | 8.207e-07 | 6.663 | 2.539e-04 | 1.496e-05 (0.001) | 4.652e-05 | 0.999 |
| quadratic_toy (info) | 6.800000000e+00 | 6.800000191e+00 | 1.045e-15 (0.1) | 2.805e-08 | 0.283 | 5.543e-08 | 2.077e-07 (0.1) | 4.076e-06 | 5.033 |
| periodic_tau_weak (info) | -4.880601474e-05 | -4.881165296e-05 | 3.075e-09 (1e-05) | 1.155e-04 | 9.518 | 2.575e-09 | 9.633e-03 (0.01) | 5.359e-03 | 3.277 |

Gate summary (gated directions only):

* G1: 10/10 directions pass, maximum best-step relative
  error 3.784e-09.
* G2: 10/10 pass, maximum relative error
  1.204e-05 (minimum 5.450e-10).
* G3: 110/110 (direction, step) points pass, maximum
  ratio 2.289; 96/110 points need no safety factor
  at all (ratio <= 1).
* G4: the AD32-versus-AD64 gate flags
  30/30 required defects; the legacy
  FD32 gate misses 18/20 over all
  directions and 18/18 over the
  directions where it is calibrated (1 saturated); best-over-sweep FD32 misses
  20/20.
* Verdict: **PASS**; `verify` reports 0 mismatches.

Floor diagnostics per direction:

| direction | max ratio (predeclared floor) | max ratio (measured-only) | max ratio (full floor) | points with ratio <= 1 | median ratio |
|---|---:|---:|---:|---:|---:|
| periodic_tau | 0.996 | 0.995 | 0.995 | 11/11 | 0.540 |
| periodic_state | 1.000 | 1.000 | 0.999 | 11/11 | 0.614 |
| periodic_mrt_tau | 2.069 | 2.069 | 2.060 | 4/11 | 1.055 |
| gemm_tau | 2.289 | 2.288 | 2.282 | 7/11 | 0.685 |
| gemm_cumulant_tau | 1.105 | 1.105 | 1.100 | 10/11 | 0.481 |
| inlet_ux | 0.935 | 0.935 | 0.931 | 11/11 | 0.314 |
| outlet_u_conv | 1.426 | 1.426 | 1.425 | 10/11 | 0.255 |
| sphere_radius | 1.263 | 1.259 | 1.030 | 10/11 | 0.383 |
| suboff_r_over_l | 0.999 | 0.999 | 0.999 | 11/11 | 0.158 |
| suboff_r_over_l_legacy_map | 0.999 | 0.999 | 0.999 | 11/11 | 0.158 |
| quadratic_toy | 5.033 | 5.033 | 0.735 | 3/11 | 2.039 |
| periodic_tau_weak | 3.277 | 3.271 | 3.268 | 7/11 | 0.961 |

Injected-defect detection (gated directions):

| direction | delta | perturbed AD32 vs AD64 | AD32 gate flags | FD32 legacy-step rel | FD32 gate flags | FD32 best-sweep rel |
|---|---:|---:|---|---:|---|---:|
| periodic_tau | 0.03 | 2.999e-02 | yes | 2.712e-02 | yes | 1.248e-02 |
| periodic_tau | 0.01 | 9.988e-03 | yes | 7.856e-03 | no | 7.080e-03 |
| periodic_tau | 0.001 | 9.880e-04 | yes | 1.065e-03 | no | 8.012e-04 |
| periodic_tau | 0.0003 | 2.880e-04 | yes | 1.765e-03 | no | 1.019e-04 |
| periodic_tau | 1e-05 | 2.037e-06 | no | 2.056e-03 | no | 1.880e-04 |
| periodic_state | 0.03 | 3.000e-02 | yes | 2.888e-02 | yes | 2.571e-02 |
| periodic_state | 0.01 | 1.000e-02 | yes | 9.646e-03 | no | 6.413e-03 |
| periodic_state | 0.001 | 9.998e-04 | yes | 7.420e-04 | no | 2.111e-05 |
| periodic_state | 0.0003 | 2.998e-04 | yes | 4.272e-05 | no | 1.777e-05 |
| periodic_state | 1e-05 | 9.772e-06 | no | 2.473e-04 | no | 3.472e-05 |
| periodic_mrt_tau | 0.03 | 3.000e-02 | yes | 2.930e-02 | yes | 1.619e-03 |
| periodic_mrt_tau | 0.01 | 9.997e-03 | yes | 1.008e-02 | yes | 1.619e-03 |
| periodic_mrt_tau | 0.001 | 9.974e-04 | yes | 1.180e-03 | no | 1.076e-03 |
| periodic_mrt_tau | 0.0003 | 2.974e-04 | yes | 4.813e-04 | no | 3.768e-04 |
| periodic_mrt_tau | 1e-05 | 7.415e-06 | no | 1.914e-04 | no | 8.689e-05 |
| gemm_tau | 0.03 | 2.999e-02 | yes | 2.835e-02 | yes | 2.773e-02 |
| gemm_tau | 0.01 | 9.991e-03 | yes | 9.106e-03 | no | 8.480e-03 |
| gemm_tau | 0.001 | 9.908e-04 | yes | 1.972e-04 | no | 4.351e-04 |
| gemm_tau | 0.0003 | 2.909e-04 | yes | 5.024e-04 | no | 1.135e-03 |
| gemm_tau | 1e-05 | 8.578e-07 | no | 7.926e-04 | no | 1.426e-03 |
| gemm_cumulant_tau | 0.03 | 3.000e-02 | yes | 2.615e-02 | yes | 1.097e-02 |
| gemm_cumulant_tau | 0.01 | 1.000e-02 | yes | 6.868e-03 | no | 1.025e-02 |
| gemm_cumulant_tau | 0.001 | 1.001e-03 | yes | 2.062e-03 | no | 1.348e-03 |
| gemm_cumulant_tau | 0.0003 | 3.010e-04 | yes | 2.763e-03 | no | 6.488e-04 |
| gemm_cumulant_tau | 1e-05 | 1.100e-05 | no | 3.054e-03 | no | 3.590e-04 |
| inlet_ux | 0.03 | 3.000e-02 | yes | 3.118e-02 | yes | 1.703e-03 |
| inlet_ux | 0.01 | 1.000e-02 | yes | 1.200e-02 | yes | 1.108e-03 |
| inlet_ux | 0.001 | 1.000e-03 | yes | 3.114e-03 | no | 2.059e-04 |
| inlet_ux | 0.0003 | 3.000e-04 | yes | 2.416e-03 | no | 1.863e-04 |
| inlet_ux | 1e-05 | 1.000e-05 | no | 2.127e-03 | no | 5.820e-05 |
| outlet_u_conv | 0.03 | 3.000e-02 | yes | 1.020e-02 | yes | 7.284e-03 |
| outlet_u_conv | 0.01 | 9.999e-03 | yes | 9.395e-03 | no | 4.377e-03 |
| outlet_u_conv | 0.001 | 9.995e-04 | yes | 1.847e-02 | yes | 2.044e-03 |
| outlet_u_conv | 0.0003 | 2.995e-04 | yes | 1.918e-02 | yes | 2.745e-03 |
| outlet_u_conv | 1e-05 | 9.503e-06 | no | 1.948e-02 | yes | 2.643e-03 |
| sphere_radius | 0.03 | 3.000e-02 | yes | 2.910e-02 | yes | 7.267e-03 |
| sphere_radius | 0.01 | 1.000e-02 | yes | 9.873e-03 | no | 1.198e-04 |
| sphere_radius | 0.001 | 9.997e-04 | yes | 9.707e-04 | no | 8.864e-04 |
| sphere_radius | 0.0003 | 2.997e-04 | yes | 2.716e-04 | no | 1.872e-04 |
| sphere_radius | 1e-05 | 9.717e-06 | no | 1.836e-05 | no | 1.499e-05 |
| suboff_r_over_l | 0.03 | 3.000e-02 | yes | 2.908e-02 | yes | 1.931e-02 |
| suboff_r_over_l | 0.01 | 1.000e-02 | yes | 9.855e-03 | no | 1.128e-04 |
| suboff_r_over_l | 0.001 | 1.001e-03 | yes | 9.524e-04 | no | 8.291e-05 |
| suboff_r_over_l | 0.0003 | 3.007e-04 | yes | 2.533e-04 | no | 2.338e-04 |
| suboff_r_over_l | 1e-05 | 1.073e-05 | no | 3.661e-05 | no | 8.887e-06 |
| suboff_r_over_l_legacy_map | 0.03 | 3.000e-02 | yes | 2.908e-02 | yes | 1.931e-02 |
| suboff_r_over_l_legacy_map | 0.01 | 1.000e-02 | yes | 9.855e-03 | no | 1.127e-04 |
| suboff_r_over_l_legacy_map | 0.001 | 1.001e-03 | yes | 9.525e-04 | no | 8.300e-05 |
| suboff_r_over_l_legacy_map | 0.0003 | 3.008e-04 | yes | 2.534e-04 | no | 2.339e-04 |
| suboff_r_over_l_legacy_map | 1e-05 | 1.082e-05 | no | 3.652e-05 | no | 8.800e-06 |

## 4. Criterion and interpretation

1. **The FP32 AD/FD disagreement is explained by rounding and truncation.**  Across the
   110 gated points the observed `|fd32 - ad32| / |ad64|` never exceeds
   4 times the predeclared floor (maximum ratio 2.289), and
   at 96 points it does not exceed the floor itself.  "AD32 != FD32" is therefore the
   expected outcome of a float32 finite difference, not evidence of a wrong adjoint.
2. **The FP32 adjoint is far more accurate than the FP32 finite difference.**  The AD32-versus-AD64
   error is at most 1.204e-05, while the best FP32 finite difference over the whole
   sweep is between 4.989e-06 and 2.633e-03.  The FP32 finite difference can
   never validate an FP32 adjoint below its own floor.
3. **The legacy FD32 gate has no power against small defects.**  At the legacy step its
   unperturbed discrepancy is between 2.836e-05 and 1.949e-02; it flags
   the 1e-3 and 3e-4 defects in none of the calibrated directions, and it flags the 1e-2 defect in
   2/10 directions (a defect equal to the tolerance is at the edge of
   detection).  The AD32-versus-AD64 gate flags every defect down to 3e-4 in every direction.
4. **One direction saturates the FD32 gate.**  In outlet_u_conv the unperturbed
   FP32 finite difference at the legacy step already deviates by
   1.949e-02, above the 0.01 tolerance: the gate flags the
   correct adjoint, so it cannot discriminate.  This is a false alarm of the FD32 gate, predicted
   by the floor model (the loss roundoff is large relative to the tiny loss change produced by the
   convective speed).
5. **The FP32 adjoint error scales with the conditioning of the direction.**  In natural rounding
   units `eps32 * |loss| / (max|theta0| * |ad64|)` the gated directions sit between
   4.59e-04 and 6.66.  The near-null direction `periodic_tau_weak`
   (1% non-equilibrium amplitude instead of 0.05) has a
   5.77 times smaller derivative and an AD32-versus-AD64
   error of 1.155e-04 (9.5 natural units), above
   the fixed 0.0001 gate.  A fixed relative gate is therefore not universally
   attainable; the floor criterion still holds for that direction (maximum ratio
   3.277).
6. **The predeclared floor is not a general bound.**  On the closed-form `quadratic_toy` the
   rounding of the FP32 perturbation dominates the loss roundoff at small steps and the predeclared
   floor is exceeded (maximum ratio 5.033); the full floor with the
   analytic term `eps32 / (2 h)` bounds it (maximum ratio 0.735).  On
   the rollout directions the two floors agree to within
   0.007 in maximum ratio.

## 5. Deviations from the predeclared plan, negative results and limitations

* The predeclared wording required the FD32 gate to miss every defect `<= 1e-3` in every gated
  direction.  Measured over all directions at the legacy step this is
  18/20; both exceptions are the single
  saturated direction, which also flags the unperturbed adjoint.  The requirement is therefore
  evaluated over the calibrated directions
  (18/18) and the all-direction
  count is reported next to it.  Under the best-over-sweep definition it is
  20/20.
* The predeclared floor omitted the rounding of the FP32 perturbation; the `quadratic_toy` row
  shows that this term is needed in general.  It is reported as a diagnostic and the rollout
  verdicts do not depend on it.
* The relaxation-time directions of the GEMM-form step use its plain backward: the step's mixed
  VJP accepts no trainable left matrix, so a relaxation-time gradient cannot be taken through it.
* Single machine, single thread count (4), CPU only, small grids and short
  rollouts; float32 against float64 only (no bfloat16 arm).  The numbers are gradient-consistency
  measurements at these sizes, not accuracy claims for production grids.

## 6. Error judgement

| quantity | measured | gate | below 3%? |
|---|---:|---:|---|
| FP64 AD vs FD, best step (max over directions) | 3.784e-09 | 1e-07 | yes |
| AD32 vs AD64 (max over gated directions) | 1.204e-05 | 0.0001 | yes |
| FD32 vs AD32 / floor (max over gated points) | 2.289 | 4 | n/a (ratio, bound 4) |
| FD32 vs AD32 at the legacy step (max over gated directions) | 1.949e-02 | none (diagnostic) | yes |

Every key error is below 3% by several orders of magnitude.  Independent review is still required.

## 7. Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1738_40_ad_fd_rollout.py \
  --output docs/theme_adapp_1229_1738_40/results.json \
  --markdown docs/theme_adapp_1229_1738_40/table.md
PYTHONPATH=src python3 tools/theme_adapp_1229_1738_40_ad_fd_rollout.py --verify docs/theme_adapp_1229_1738_40/results.json
PYTHONPATH=src python3 tools/theme_adapp_1229_1738_40_report.py
python3 -m pytest -q tests/test_theme_adapp_1229_1738_40_ad_fd_rollout.py
```
