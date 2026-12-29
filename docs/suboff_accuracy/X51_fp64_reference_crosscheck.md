# X51 — SUBOFF fast path vs an independent float64 D3Q19 reference

Tool: `tools/suboff_accuracy/x51_fp64_reference.py` · schema `x51-suboff-fast-path-fp64-reference/1`

## What was checked

The production SUBOFF fast path (`tensorlbm.suboff_fast_cpu`, float32 GEMM BGK with soft
NoDynamics geometry, production closures and the momentum-exchange force) is compared step by
step against a from-scratch NumPy float64 reference of the same step.  The reference re-derives
the D3Q19 weights and equilibrium from the lattice table, implements collision, soft mix,
streaming, free-slip lateral walls, equilibrium inlet, copy outlet, soft bounce-back and the
force independently, and produces the drag through two routes:

1. `fx_probe = 2 sum_q c_xq sum_band s f_q` (momentum-exchange formula);
2. `fx_balance = P_before + dP_walls + dP_inlet + dP_outlet - P_after` (global x-momentum
   bookkeeping of the whole step, measured on the fields).

Common settings (from the fast path's own rules): `u_in = 0.06`, `Re = 1000`, `eps = 0.5`, `rho0 = 1`,
`tau = 0.5 + 3 u_in L / Re`.  Only the relative post-collision weights and the force are in scope; no C_T and no
reference-value comparison is claimed here.

## Cross-check cases (production float32 fast path vs float64 reference)

| L | grid (nz,ny,nx) | steps | init | tau | fx_ref(1) | fx_fast(1) | fx_ref(last) | fx_fast(last) | force rel (sig steps) | force rel to peak | field rel | momentum-balance closure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | [42, 42, 120] | 60 | uniform | 0.5036 | 14.275597 | 14.275594 | 0.3780458 | 0.37804508 | 6.868e-06 | 2.833e-07 | 3.355e-06 | 2.502e-13 |
| 20 | [42, 42, 120] | 60 | rest | 0.5036 | 9.3093701 | 9.3093662 | 0.3795763 | 0.37957573 | 7.288e-06 | 4.642e-07 | 2.580e-06 | 3.837e-13 |
| 30 | [63, 63, 180] | 30 | uniform | 0.5054 | 36.585131 | 36.585129 | 1.0261225 | 1.0261192 | 7.345e-06 | 2.407e-07 | 2.678e-06 | 3.877e-13 |

Definitions: *force rel (sig steps)* = max over steps with `|fx_ref| >= 1%` of the peak force of
`|fx_fast - fx_ref| / |fx_ref|`; *force rel to peak* = `max |fx_fast - fx_ref| / max |fx_ref|`;
*field rel* = `max |f_fast - f_ref| / max |f_ref|` at the final step; *closure* =
`max |fx_balance - fx_probe| / max |fx_ref|` of the float64 reference.

Momentum budget diagnostics of the reference (float64):

| L | init | max collision momentum err | max |dP_stream| | max |dP_walls| | dP_bounce last | dP_total last | max closure abs |
|---|---|---|---|---|---|---|---|
| 20 | uniform | 1.804e-16 | 1.819e-12 | 1.828e-01 | -0.3780458 | -0.085051223 | 3.571e-12 |
| 20 | rest | 2.082e-16 | 3.638e-12 | 8.647e-02 | -0.3795763 | -0.049517956 | 3.572e-12 |
| 30 | uniform | 1.874e-16 | 1.455e-11 | 3.927e-04 | -1.0261225 | -1.0265152 | 1.418e-11 |

The bounce-back is the only x-momentum sink on the band (`fx_probe = -dP_bounce` to the printed
precision), collision and soft mix conserve momentum per cell to `1e-16`, and the global
bookkeeping closes against the momentum-exchange formula at the `1e-13` relative level.

## fp32 drift against the float64 reference as a function of the step count

L = 20, init = uniform, Re = 1000, tau = 0.5036; log-log slope of the field drift vs steps: 0.809.

| steps | field max rel diff | fx_ref | fx_fast | |fx_fast - fx_ref| / peak |
|---|---|---|---|---|
| 1 | 6.194e-08 | 14.275597 | 14.275594 | 2.172e-07 |
| 5 | 1.198e-06 | 2.67754 | 2.6775408 | 5.302e-08 |
| 20 | 1.431e-06 | 0.91119806 | 0.91119909 | 7.239e-08 |
| 60 | 3.355e-06 | 0.3780458 | 0.37804508 | 5.025e-08 |
| 100 | 3.378e-06 | 0.28241187 | 0.28241158 | 2.036e-08 |

The module docstring states about `1e-7` relative after one step, `~1e-6` after 100 steps and
`force ~1e-6` relative.  Measured here: field drift 6.19e-08 at 1 step and 3.38e-06 at 100 steps
(sub-diffusive growth, slope 0.81), and force differences never exceeding 2.17e-07 of the peak force.
The one-step and force figures are reproduced; the 100-step max-norm field figure is about
3x the docstring's `~1e-6`, same order of magnitude, recorded as measured.

## Body-free control (fluid weight identically 1)

L = 12, 5 steps: float64 reference force max |fx| = 0, production fast path max |fx| = 0,
reference field drift from the uniform equilibrium = 0 (the downstream of the band plan is
empty, so the fast path reports an exact zero force and `bbox_cells = 0`).

## Verdict against the pre-declared bounds

- force relative difference <= 1e-4 (significant steps): PASS
- final-field relative difference <= 1e-5: PASS
- float64 momentum-balance closure <= 1e-9: PASS
- body-free control force exactly zero: PASS

## Limits

- Micro scale only (L <= 30, <= 100 steps, single process, `P = 1`); it validates the operator
  and force accounting, not the geometry, wall model, resolution or any C_T accuracy.
- The comparison uses the production weight field `w` (soft SDF bands) as given; the geometry
  generation is not independently re-derived here.
- The reference is an independent re-implementation inside the same repository: a shared misreading
  of the boundary *specification* would not be caught, only implementation differences.

## Reproduce

```
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x51_fp64_reference.py --out docs/suboff_accuracy/X51_evidence.json   # ~100 s
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x51_fp64_reference.py --drift --skip-cases --out docs/suboff_accuracy/X51_evidence.json   # ~60 s, merges
python3 tools/suboff_accuracy/x51_fp64_reference.py --md docs/suboff_accuracy/X51_fp64_reference_crosscheck.md --out docs/suboff_accuracy/X51_evidence.json
```
