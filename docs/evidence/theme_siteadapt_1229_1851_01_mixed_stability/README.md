# BF16 mixed-precision GEMM collision — error bounds & long-term stability

SITE_ADAPT T07. One-click reproduction and the measured evidence for the
BF16 mixed-precision GEMM collision route in `tensorlbm.gemm_collision`.

## Reproduce

```bash
PYTHONPATH=src python benchmarks/theme_siteadapt_1229_1851_01_mixed_stability.py \
    --out docs/evidence/theme_siteadapt_1229_1851_01_mixed_stability/results.json
PYTHONPATH=src python -m pytest tests/test_theme_siteadapt_1229_1851_01_mixed_stability.py -v
```

CPU only, small grids (D2Q9 32^2 x 500 steps, D3Q19 16^3 x 300 steps),
single-threaded, ~15 s for the test.

## What is measured

A periodic shear-wave decay problem with a known analytic solution. Four
collision routes are run from the same initial state:

| route | collision |
|---|---|
| `direct` | non-GEMM BGK (baseline) |
| `gemm_fp32` | FP32 two-GEMM BGK |
| `mixed_bf16` | FP32 state, BF16 equilibrium GEMM |
| `mixed_bf16_conservative` | BF16 GEMM + mass/momentum restore |

Two quantities per route (see `results.json` for the full numbers):

* `single_step_op_rel_err` — max over **every** step of
  `max|route(f) - fp64_ref(f)| / max|fp64_ref(f)|` for the *same* input `f`
  (isolates GEMM operand precision from trajectory divergence).
* long-term behaviour after `steps` steps: final amplitude vs the analytic
  decay, mass drift, and the effective viscosity `nu_eff`.

## Pre-declared bounds (first principles, declared before measuring)

BF16 has an 8-bit mantissa, unit roundoff `u = 2**-9 = 1.95e-3`. The
equilibrium GEMM sums `q` products (10 for D2Q9, 19 for D3Q19); worst-case
operand-rounding accumulation is of order `u*q`, propagated at the same order
by the `/tau` relaxation. Hence:

* single-step operator error bound `10*u ~ 2e-2`;
* long-term stability gate (conservative route vs the FP32 GEMM reference
  route): amplitude agreement `<= 1e-2`, mass drift `<= 1e-6`, `nu_eff`
  within 10% of target, all finite.

## Key results (from `results.json`)

* **Single-step operator error** (same input, vs FP64 reference):
  `mixed_bf16` = 3.19e-3, `mixed_bf16_conservative` = 9.1e-4,
  `gemm_fp32` = 3e-7..4e-7.  Both BF16 routes are within the 2e-2 bound
  (6x margin); the conservation restore cuts the single-step error ~8x.
* **Long-term stability**: the conservative route tracks the FP32 GEMM
  reference to ~1e-5 in amplitude, mass drift ~5e-9, `nu_eff` = 0.10031
  (target 0.1) — it passes the stability gate on both lattices.
* **Negative result**: the *plain* `mixed_bf16` route is **not** long-term
  stable. Its systematic BF16 bias cancels the viscous decay: `nu_eff` =
  -1.8e-4 (D2Q9) / 9.0e-4 (D3Q19) vs target 0.1, final amplitude 590x /
  9696x the analytic value, mass drift ~2e-3. It fails the stability gate.
  Use `mixed_bf16_conservative` (or `gemm_fp32`) for production.

No production accuracy claim is made; this is a numerical-stability
characterisation of the experimental mixed-precision route.
