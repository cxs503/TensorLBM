# MRT GEMM relaxation-rate order defect: reproduction and fix

## 1. Case introduction
The public differentiable kernel `tensorlbm.gemm_collision.collide_mrt_gemm` is used by the AD/FD application harness for D3Q19 MRT collision.  The audit uses a deterministic physical perturbation of a channel equilibrium on a `19 x 4 x 5 x 6` population grid: density 1, velocity `(0.05, 0.01, 0)`, plus seeded `1e-3` population noise.  Twelve cases cover FP32/FP64, `tau={0.55, 0.8, 1.3}`, and `s_pi={default, 1.7}`; the other rates are `s_e=1.19`, `s_eps=1.4`, `s_q=1.2`.

## 2. Method
The eager reference is `tensorlbm.solver3d.collide_mrt3d`.  The audit compares three paths on identical states: eager, fixed public GEMM, and a task-local reproduction of the pre-fix GEMM rate order.  The objective is a seeded weighted sum of output populations, not `sum(f_col)`.  State, `tau`, `s_e`, `s_eps`, `s_q`, and active `s_pi` gradients are compared.  A second `sum(f_col)` objective documents why the original m35967 test was blind: mass conservation makes its state gradient independent of the collision-rate ordering.

The production fix replaces the duplicated 19-entry rate list with the eager kernel's shared `_mrt3d_s_vec` constructor, preserving autograd and the canonical moment order: shear moments 9-13 use `s_nu`, third-order moments 14-15 use `s_pi`, and 16-18 use one.

## 3. Numerical results
Source commit: `c96ff8fce3395c5cbe61b6f2864a5bd97b103072`.

| dtype | fixed forward max rel | legacy forward rel range | fixed weighted-gradient max rel | legacy weighted-gradient max rel |
|---|---:|---:|---:|---:|
| float32 | 0.000e+00 | 5.522e-04 to 2.045e-03 | 0.000e+00 | 1.653e+02 |
| float64 | 0.000e+00 | 5.680e-04 to 1.865e-03 | 0.000e+00 | 4.373e+01 |

- Fixed forward passes: 12/12.
- Fixed weighted-gradient passes: 12/12.
- Legacy forward detections: 12/12.
- Legacy weighted-gradient detections: 12/12.
- Legacy `sum(f_col)` false accepts: 12/12; maximum relative difference 1.192e-07.

## 4. Result figure
No field cloud is committed because this is a kernel-level algebraic correctness audit, not a flow-field prediction.  The comparison table above is the primary result.  The publication report includes a compact before/after error chart generated from `results.json`.

## 5. Notes and limitations
The pre-fix implementation placed `s_pi` on moment indices 9-10 and `s_nu` on 14-18.  This changes the collision operator whenever `s_nu != s_pi`; the weighted state gradient reached relative error 1.653e+02.  The original m35967 test used `sum(f_col)`, so it accepted the defective kernel in all 12 reproduced cases.  The fix is local and reuses the canonical rate-vector constructor to prevent future order drift.  This audit does not establish SUBOFF drag accuracy, grid convergence, or engineering acceptance.

## 6. Error judgment
- Fixed GEMM vs eager forward: maximum relative error 0.000e+00; **<3%**.
- Fixed GEMM vs eager weighted gradients: maximum relative error 0.000e+00; **<3%**.
- Legacy reproduction vs eager forward: minimum relative error 5.522e-04; **not <3%** and correctly rejected.
- Experimental/reference `C_T` error: **not assessed**, because this is an AD/kernel consistency audit without an experimental reference.

Disposition: implementation complete; **pending independent review**.  The executor does not self-approve engineering usability.
