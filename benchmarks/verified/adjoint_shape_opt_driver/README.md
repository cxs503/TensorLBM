# CASE-ADJOINT-SHAPE-OPT-DRIVER — the adjoint in a real optimisation loop

Anchor: `GAP-DIFFLBM-ADJOINT-VERDICT` (L3 integration evidence).

## What this certifies

The flow-response adjoint is not just a number that matches finite differences —
it is **usable in the optimisation path**. This driver is the integration
caller: the main lift-maximisation loop consumes
`fixed_point_adjoint(steady)` and the step actually improves the converged
objective, while the frozen-field surrogate (negative control) moves the disk
the wrong way.

## Protocol

For each iteration at the current geometry: run to steady state →
`g = fixed_point_adjoint(steady)` → step `y_c += step_size·sign(g)` → re-solve →
re-measure `C_L`. The frozen-field derivative
(`tensorlbm.shape_gradient.frozen_field_gradient`, the theoretical ceiling of any
frozen-field method) is stepped the same way as the negative control.

## Numbers (24×16, `y_c0 = 8.0`, `step = 2.0`, 1 step)

| route | step | `C_L` before → after | `ΔC_L` | improves? |
|---|---|---|---|---|
| fixed-point adjoint | `8.0 → 6.0` | `-6.36e-3 → +1.91e-2` | `+2.54e-2` | **yes** |
| frozen-field control | `8.0 → 10.0` | `-6.36e-3 → -3.13e-2` | `-2.50e-2` | no (wrong way) |

Every adjoint step is flagged `optimization_path_eligible = True` by the single
gate `tensorlbm.adjoint.optimization_path_eligible`; the frozen contract is
rejected by the same gate.

## Files

* `run.py` — entry / repro (writes `result.json` here).
* `result.json` — the machine-checkable run artifact (committed).
* `benchmarks/adjoint_shape_opt_driver.py` — the driver (the call site
  `fixed_point_adjoint(steady)` is the gate grep anchor).
* `tests/test_adjoint_shape_opt_driver.py` — asserts the call site, the gate
  behaviour, and that one adjoint step improves lift.
