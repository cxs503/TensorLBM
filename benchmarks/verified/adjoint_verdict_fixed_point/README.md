# CASE-ADJOINT-VERDICT-FIXED-POINT — horizon-free flow-response adjoint

Anchor: `GAP-DIFFLBM-ADJOINT-VERDICT`.

## What this certifies

The frozen-field surrogate in `tensorlbm.adjoint` is **not** a shape derivative:
it differentiates the objective on a frozen flow field, so the flow response
`∂J/∂f · ∂f/∂y_c` is absent. For a lift objective that term *is* the signal, so
the surrogate comes out anti-parallel to the true gradient (measured
`cos = -1.000`) and its optimisation step moves the disk the wrong way.

The admissible replacement is the **flow-response** total derivative. This case
certifies the horizon-free fixed-point discrete adjoint
(`tensorlbm.fixed_point_adjoint.fixed_point_adjoint`):

* `(I - S_f)^T λ = (∂J/∂f)^T` solved matrix-free by GMRES (no time horizon, no
  stored tape);
* `dJ/dp = dJ/dp|_f + λ^T dS/dp` — the flow response is carried entirely by `λ`.

## Numbers (quick mode, 24×16, Re ≈ 7.5, `y_c = 8.0`)

| quantity | value |
|---|---|
| `dC_L/dy_c` FD reference (Richardson `h²`) | `-4.773656e-03` |
| `dC_L/dy_c` fixed-point adjoint | `-4.772268e-03` |
| rel. error vs FD | `2.91e-04` (≪ 3 % bar) |
| cos(adjoint, FD) | `1.00000` |
| cos(frozen surrogate, adjoint) | `-1.0000` (anti-parallel) |
| frozen amplitude ratio | `0.523` |
| mirror `C_L` oddness / `g` evenness | `6.2e-11` / `6.5e-12` |
| adjoint optimisation step | `y_c 8.0→6.0`, `ΔC_L = +9.6e-3` (improves) |
| frozen optimisation step | `y_c 8.0→10.0`, `ΔC_L = -1.0e-2` (wrong way) |

Verdict: **PASS** — the adjoint reproduces the converged FD lifting gradient to
`2.9e-4`; the frozen surrogate stays anti-parallel and its step moves the wrong
way.

## Files

* `run.py` — entry / repro (writes `result.json` here).
* `result.json` — the machine-checkable run artifact (committed).
* `benchmarks/adjoint_verdict_fixed_point.py` — the full benchmark.
* `benchmarks/adjoint_shape_opt_driver.py` — the L3 integration caller (the
  adjoint in a real optimisation loop; see
  `benchmarks/verified/adjoint_shape_opt_driver/`).
