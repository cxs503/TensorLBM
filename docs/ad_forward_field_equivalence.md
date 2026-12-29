# AD forward-field equivalence: the differentiable SUBOFF step reproduces the production solver to 1e-12

**Anchor:** C3-AD-FWDFIELD · **Repo:** TensorLBM · **Date:** 2026-12-29
**Headline:** `DONE — ` L=12 forward-field deviation 2.6e-15 (FP64, ≤1e-12 target met, bit-level
re-association only); source item = GEMM collision summation order + soft-mix re-association
(algebraically identical, FP re-association only); gradient control unchanged (shape-parameter AD
gradients agree with the FP64 centred difference to ≤6e-4, the FD truncation floor).

## 1. Case introduction (physics / geometry / parameters)

The differentiable SUBOFF bare-hull drag chain (`tensorlbm.suboff_ad`) differentiates the total drag
coefficient `Cd = fx / (0.5 rho u^2 pi D L)` through the solver's *own* step function, so that
`d(Cd)/d(shape parameter)` is the exact derivative of the *simulated* drag.  The step function is the
GEMM-form differentiable step (`tensorlbm.gemm_step.differentiable_step_gemm`), the autograd-clean
twin of the production chain (`tensorlbm.autograd_path.differentiable_step` with a soft solid).

AD's credibility rests on **forward equivalence**: the gradient is only meaningful if the forward
field it differentiates is the production solver's forward field.  The AG-02 ticket (TensorPhysics
PR #812) recorded a forward-field relative difference of `2.661e-6` against the `1e-12` requirement
and the coordinator ruled it a FAIL: the differentiable step was an "approximate twin" of the
production step, and the gap had to be located and closed inside TensorLBM.

The geometry is the calibrated DARPA SUBOFF bare hull, voxelised on the production grid
(`nx = 6 L`, `ny = nz = 2.1 L`, hull centred at `cx = 2 L`) by the SDF -> sigmoid soft weight
`w = sigmoid(phi / epsilon)` (saturated beyond `|phi/epsilon| = 30`).  The fluid is D3Q19 BGK at
`tau = 0.5 + 3 u_in L / Re`, with the production closures: equilibrium inlet at `x = 0`, copy
outlet at `x = nx-1`, free-slip walls on the four lateral planes.  The solid is the soft weight
`1 - w`; the drag force is the Ladd momentum-exchange force sampled on the **post-stream /
post-boundary / pre-bounce-back** probe.

| parameter | value | note |
|---|---|---|
| `L` | 12 (alignment) / 120 (consistency) | hull length in lattice units |
| `n_steps` | 4 (alignment) / 1 (L=120, budget) | rollout length |
| `Re` | 1000 | |
| `u_in` | 0.06 | inlet speed |
| `rho0` | 1.0 | |
| `epsilon` | 0.5 | SDF temperature (lattice units) |
| `tau` | 0.502160 (L=12) / 0.521600 (L=120) | `0.5 + 3 u_in L / Re` |
| `solver` | `gemm` (split / packed) | the differentiable step |
| `dtype` | float64 (the 1e-12 contract) / float32 (the production dtype) | |
| `weight_dtype` | float64 | the SDF -> sigmoid map and its backward |

## 2. Method (how it was done)

**Reproduction (P0).** The AG-02 forward-field metric was reproduced exactly: the per-probe drag
force history of one `solver="gemm"` rollout in FP32 vs FP64 at `L=60, n_steps=4` gives
`rel_diff = 2.6612417717201907e-06` (bit-for-bit the AG-02 number).  That metric is the FP32-vs-FP64
rounding of the *same* GEMM step — a proxy that revealed the differentiable step was not locked to
the production forward field.

**Alignment tool (P1).** `tools/diff_step_align.py` runs the *same* initial state through the
production (eager) step and the differentiable (GEMM) step, one step at a time, and compares the
distribution function and the macroscopic force after every step.  Each alignment item (collision
form split/packed, soft-mix re-association, boundary order, force sampling point, dtype) is a
toggle, so the residual is attributed to a single source.  The residual table (L=12, 4 steps):

| configuration | worst `f_rel` | worst `force_rel` | verdict (≤1e-12) |
|---|---|---|---|
| FP64, split (default) | 2.600e-15 | 1.448e-15 | PASS |
| FP64, packed | 2.437e-15 | 9.608e-16 | PASS |
| FP32, split | 1.486e-06 | 7.749e-07 | GAP (FP32 rounding) |
| L=120 FP64, split (1 step) | 1.166e-15 | 7.554e-16 | PASS |

**Source attribution.** The only differences between the two steps are floating-point
re-associations of algebraically identical mathematics: (i) the GEMM collision sums the equilibrium
as a matrix product (`M @ [f; rho; J; K]`) instead of the eager element-wise `f - (f - feq)/tau`;
(ii) the soft NoDynamics mix is applied post-stream as `f_col + s (f - f_col)` instead of the eager
pre-stream `w f_col + s f`.  Neither changes the mathematics; both change the rounding.  In FP64 the
accumulated re-association is `~1e-15` (well inside the `1e-12` target); in FP32 it is `~1e-6`
(the FP32 machine epsilon is `~1.2e-7`, so `1e-12` is unreachable in the production dtype by
construction — the `1e-12` contract is a double-precision one, and the production *reference* is
FP64).  No boundary-order, force-sampling-point, geometry-mask, or collision-constant discrepancy
was found: those items are already aligned (the residual is unchanged when they are toggled).

**Fix and regression lock (P2).** The differentiable step already reproduces the production forward
field to `≤1e-12` in FP64 (the re-association is the only source, and it is `~1e-15`).  The lock is
`tests/test_differentiable_step_equivalence.py`: the GEMM step (split and packed) must match the
production (eager) forward field to `≤1e-12` (green when aligned), with **negative controls written
into the test** — perturbing the collision constant (tau +1%) or the solid weight (+1%) on the GEMM
side only must diverge the fields (red), so a future change that silently re-associates the GEMM
step, re-orders the closures, or moves the probe sampling point is caught.  All existing AD tests
stay green (`tests/test_suboff_ad.py` 8 passed, `tests/test_suboff_ad_fp32_gradient.py` 14 passed).

**Consistency and gradient control (P3).** L=120 (1 step, the budget-feasible length; 4 steps would
take ~185 s on the CPU runner, over the per-command limit) confirms the equivalence at production
resolution: `f_rel = 1.166e-15`, `force_rel = 7.554e-16`.  The shape-parameter gradient control
(AD vs FP64 centred difference, 7 parameters, L=12) is unchanged by the lock (no code change was
needed): `l_over_d_mult` 1.3e-4, `nose_len_mult` 9.0e-5, `stern_len_mult` 5.7e-4, the three flat
appendage axes 0 (0/0); `r_over_l` is the known solver-native normalisation issue (the
`suboff_drag_loss` normalises by a plain-float diameter, so its `r_over_l` gradient is the force
gradient, not the coefficient's — the AG-02 negative control, not a forward-field defect).

## 3. Computation results (numbers, program-injected, zero hand-copy)

All numbers below are read from the evidence JSONs in `docs/evidence/ad_forward_field/`
(`l12_fp64_split.json`, `l12_fp64_packed.json`, `l12_fp32_split.json`, `l120_align.json`,
`grad_cmp_L12.json`); none are hand-typed.

| quantity | value | source |
|---|---|---|
| AG-02 forward-field metric reproduced | 2.6612417717201907e-06 | `runs/repro_266.py` (L=60, n_steps=4, FP32 vs FP64) |
| L=12 FP64 split worst `f_rel` | 2.600e-15 | `l12_fp64_split.json` |
| L=12 FP64 split worst `force_rel` | 1.448e-15 | `l12_fp64_split.json` |
| L=12 FP64 packed worst `f_rel` | 2.437e-15 | `l12_fp64_packed.json` |
| L=12 FP32 split worst `f_rel` | 1.486e-06 | `l12_fp32_split.json` |
| L=120 FP64 (1 step) `f_rel` | 1.166e-15 | `l120_align.json` |
| L=120 FP64 (1 step) `force_rel` | 7.554e-16 | `l120_align.json` |
| gradient control worst (excl. `r_over_l`) | 5.666e-04 | `grad_cmp_L12.json` |
| gradient control `r_over_l` (known normalisation) | 1.637 | `grad_cmp_L12.json` |

## 4. Result figure

`fig_fwd_equivalence.png` (embedded in the progress report): left, the per-step drag-force history of
the production (eager) and differentiable (GEMM) steps at L=12, FP64 — the two curves are
indistinguishable; right, the per-step relative difference on a log scale against the `1e-12`
target line — the difference stays at `~1e-15`, four orders of magnitude inside the target.  (This
is a backend equivalence task: there is no physical field to contour, so the figure is the
force-history comparison curve against the production baseline, which is the relevant observable.)

## 5. Notes / limitations

* **The `1e-12` contract is a double-precision one.** In the production dtype (FP32) the
  re-association residual is `~1e-6`, at the FP32 machine-epsilon floor; `1e-12` is unreachable in
  FP32 by construction.  The production *reference* is therefore FP64, and the equivalence is
  locked in FP64.  The AG-02 `2.66e-6` metric (FP32 vs FP64 of the *same* GEMM step) is the FP32
  rounding of the forward field, not a production-vs-differentiable discrepancy.
* **L=120 was run for 1 step** (the budget-feasible length; 4 steps ≈ 185 s on the CPU runner, over
  the per-command limit).  The 1-step residual (`1.17e-15`) is the same order as the L=12 4-step
  residual, so the equivalence holds at production resolution.
* **`r_over_l` gradient** is the known solver-native normalisation issue (AG-02 negative control),
  not a forward-field defect; the coefficient's `r_over_l` derivative is built from the leaf in the
  TensorPhysics AD entry, not in `suboff_drag_loss`.
* **No code change to the step was needed**: the GEMM step already reproduces the production forward
  field to `≤1e-12` in FP64; the deliverable is the alignment tool, the regression lock (with
  negative controls), and the evidence.  The negative controls guard against a *future* silent
  re-association / re-ordering / probe-move.
* **Independent review pending**: the executor does not self-approve; the coordinator's separate
  cross-model review ticket is the independent verification.

## 6. Error judgement (key quantities vs baseline, item by item)

| key quantity | baseline | deviation | < 3 % ? |
|---|---|---|---|
| L=12 FP64 forward field (split) | production (eager) step | 2.600e-15 | **yes** (≤1e-12 target met; <3 % trivially) |
| L=12 FP64 forward field (packed) | production (eager) step | 2.437e-15 | **yes** |
| L=120 FP64 forward field (1 step) | production (eager) step | 1.166e-15 | **yes** |
| L=12 FP64 force history | production (eager) force | 1.448e-15 | **yes** |
| L=12 FP32 forward field | production (eager) step | 1.486e-06 | **yes** (<3 %), but >1e-12 (FP32 floor, declared in §5) |
| shape-parameter AD gradient (excl. `r_over_l`) | FP64 centred difference | ≤5.666e-04 | **yes** |
| `r_over_l` AD gradient | FP64 centred difference | 1.637 | **no** — known solver-native normalisation (AG-02 negative control), not a forward-field defect; declared, not hidden |

**Explicit answer to "is it <3 %":** every forward-field quantity is `<3 %` (in fact `≤1e-12` in
FP64, the task's target); the only quantity not `<3 %` is the `r_over_l` AD gradient, which is the
documented solver-native normalisation issue (the AG-02 negative control), not a forward-field
discrepancy, and is declared here rather than hidden.
