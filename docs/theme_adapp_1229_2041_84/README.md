# Precomputed BandPlan fail-closed contract

## Problem and scope

`differentiable_step_gemm` accepts a precomputed `BandPlan` so a rollout can reuse the soft-solid
geometry box and weights. Before this change, the step trusted the plan without checking its source
grid or internal structure. A plan from another grid with the same local box shape, a broadcastable
weight, or a relocated destination box could therefore be accepted and silently apply the soft-solid
operators at the wrong place or with the wrong weights.

The fix adds optional source-grid metadata to `BandPlan` and a metadata-only validator for precomputed
plans. It checks grid shape, canonical boxes, population-axis consistency, tensor shapes, dtype and
device. It does not scan field values, so valid plan reuse keeps its purpose.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2041_84_band_plan_audit.py --check
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1229_2041_84_band_plan_contract.py
```

The audit uses a deterministic FP64 D3Q19 state on a `4x5x6`
grid, one step, relaxation time `0.9`, and a `2x2x2` interior solid band.

Post-fix base commit: `7ecb3dad3fd8`. The audited `src/tensorlbm/gemm_step.py` SHA-256 is
`30f3b22bd57b12bf78f1963934a96868dc90ab89efde0dea170830243c0f82b8`.

## Pre-fix counterexamples

All 12 predeclared invalid calls were accepted by source commit
`7d471e31944c`. The largest absolute difference from the valid auto-plan output was
`1.8275480992474784e+00`.

| Invalid call | Pre-fix status | Absolute difference from auto |
|---|---:|---:|
| `cross_grid_same_box` | accepted | 0.000000e+00 |
| `empty_with_stale_weights` | accepted | 1.827548e+00 |
| `w_bb_broadcast` | accepted | 1.160972e+00 |
| `s_bb_broadcast` | accepted | 1.741458e+00 |
| `dtype_mismatch` | accepted | 6.503299e-08 |
| `negative_bb` | accepted | 0.000000e+00 |
| `w_bb_scalar` | accepted | 1.160972e+00 |
| `s_bb_scalar` | accepted | 0.000000e+00 |
| `s_shift_dtype` | accepted | 2.723259e-08 |
| `dst_relocated` | accepted | 1.827548e+00 |
| `bb4_relocated` | accepted | 5.641522e-01 |
| `w_bb_dtype` | accepted | 6.919931e-08 |

## Post-fix gates

| Invalid call | Post-fix status | Exception |
|---|---:|---|
| `cross_grid_same_box` | rejected | ValueError |
| `empty_with_stale_weights` | rejected | ValueError |
| `w_bb_broadcast` | rejected | ValueError |
| `s_bb_broadcast` | rejected | ValueError |
| `dtype_mismatch` | rejected | ValueError |
| `negative_bb` | rejected | ValueError |
| `w_bb_scalar` | rejected | ValueError |
| `s_bb_scalar` | rejected | ValueError |
| `s_shift_dtype` | rejected | ValueError |
| `dst_relocated` | rejected | ValueError |
| `bb4_relocated` | rejected | ValueError |
| `w_bb_dtype` | rejected | ValueError |

The audit rejects **12/12** invalid
calls. Valid auto and precomputed plans remain bitwise identical for the forward state, the weight
gradient, manually constructed plans without shape metadata, and empty/full plans.

## Gradient check

For a scalar solid-strength direction, the precomputed-plan AD gradient is
`2.7925222222158479e+00` and the centred finite-difference reference is
`2.7925221957048052e+00`. The relative error is
`9.4935835193155144e-09`, below the predeclared `1e-6` gate.

## Tests and limitations

- New regression file: `tests/test_theme_adapp_1229_2041_84_band_plan_contract.py` (22 tests).
- Existing direct coverage: `tests/test_gemm_step.py` and `tests/test_stream_autograd.py`.
- The validator is metadata-only; it does not prove that arbitrary tensor values equal the supplied
  weight field. Value-domain checks remain the responsibility of the weight contract.
- A manually constructed legacy `BandPlan` without `shape` metadata cannot be checked for cross-grid
  reuse; structurally valid manual plans remain accepted for compatibility.
- This audit is FP64 CPU-only. No performance or remote-hardware claim is made.

Status: **待独立复核**.
