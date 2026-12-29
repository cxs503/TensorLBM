# theme_adapp_1229_2056_93 — differentiable Guo body force for the GEMM LBM step

## What was added

`differentiable_step_gemm` accepted no volumetric force: the differentiable LBM chain was driven
only by the inlet equilibrium plane and the momentum-exchange probe. A pressure-gradient-driven
periodic channel, an actuator / buoyancy / wind source or a differentiable control input needs a
body force inside the collision.

This change adds an optional `force` to `differentiable_step_gemm`
(`src/tensorlbm/theme_adapp_1229_2056_93_forced_step.py` plus a small hook in
`src/tensorlbm/gemm_step.py`):

- `force`: a finite real floating-point tensor shaped `(3,)`, `(3, 1, 1, 1)` or `(3, nz, ny, nx)`
  in lattice units (per cell); cast to the state dtype/device while keeping its autograd graph.
- BGK collision with the standard Guo (2002) second-order forcing (`c_s^2 = 1/3` D3Q19 form,
  same algebra as `tensorlbm.rotating_frame.guo_forcing_delta`):
  `u* = (J + F/2) / rho`, `f_col = (1 - 1/tau) f + (1/tau) feq(rho, u*) + S`,
  `S_q = (1 - 1/(2 tau)) w_q [3 (c_q - u*) . F + 9 (c_q . u*) (c_q . F)]`.
- `force=None` is the unchanged force-free path; `force=0` reproduces it bit for bit in both the
  `split` and `packed` collision forms. A force with the `mrt` / `cumulant` collisions raises
  `ValueError`. Invalid force inputs (non-tensor, bool / integer / complex dtype, NaN / Inf, wrong
  rank or shape) are rejected at the call boundary.

Streaming, the soft-solid band and the plane closures keep their original phase order, so the
force composes with `weight` / `soft` / `inlet` / `outlet` / `walls`.

## Why it matters

The theme's AD application target is sensitivity of drag / geometry objectives through the
differentiable solver. Without a body-force term, `d(objective)/d(volume force)` (blowing-suction
control, propulsion body force, buoyancy or wind source) could not be evaluated at all. The
exact discrete properties of Guo forcing provide a reference-free verification surface:

- per cell and per step `sum_q c_q (f_col - f) = F` and `sum_q (f_col - f) = 0`;
- in a periodic box with a uniform constant force, `rho` stays constant and `J_n = n F` exactly.

## Verification (`tools/theme_adapp_1229_2056_93_forced_step_evidence.py`)

`results.json` / `results.md` / `ad_errors_and_ramp.png` are produced by the one-click script;
`--check` recomputes every measurement in a fresh process and fails on any divergence or threshold
breach (18 checks). Predeclared limits: balance and ramp `1e-12`, analytic gradient `1e-12`,
central-FD gradient `1e-6`, Newton calibration `1e-10`, at least 15 invalid-force cases rejected.

Key numbers (FP64, `tau = 0.9`):

| quantity | value | limit |
|---|---|---|
| per-cell momentum balance, uniform force (`6^3`) | 2.255e-16 | 1e-12 |
| per-cell momentum balance, spatial force (`6^3`) | 3.192e-16 | 1e-12 |
| 5-step uniform-force ramp max abs err | 4.918e-17 | 1e-12 |
| 5-step density drift | 9.992e-16 | 1e-12 |
| zero force bitwise identical (split / packed) | True / True | True |
| split vs packed relative diff | 4.367e-17 | 1e-13 |
| AD uniform force vs analytic | 3.656e-16 | 1e-12 |
| AD non-uniform force vs central FD | 3.948e-11 | 1e-6 |
| AD input state vs central FD | 9.907e-11 | 1e-6 |
| AD tau vs central FD | 7.922e-11 | 1e-6 |
| AD soft-band force vs central FD | 4.838e-12 | 1e-6 |
| AD soft-band weight vs central FD | 4.861e-08 | 1e-6 |
| AD plane-boundary force vs central FD | 9.741e-11 | 1e-6 |
| Newton calibration recovered force vs analytic `2.5e-3` | relative 5.898e-15 | 1e-10 |
| invalid force inputs rejected | 18 / 18 | 18 / 18 |
| non-BGK collisions reject a force | 2 / 2 | 2 / 2 |

The soft-band weight gradient (4.861e-08) is the least accurate direction: the central difference
perturbs a full weight field by `1e-6` and the objective (~1e-3) times curvature leaves a
round-off floor near `1e-8`; the AD value itself is double-backward-clean (`_SoftStreamStep`).

## Tests

`tests/test_theme_adapp_1229_2056_93_forced_step.py`: 54 passed (16 invariant / gradient / contract
tests, 1 archived-evidence reproduction test, 18 parametrized invalid-force cases and 19
evidence-gate mutation cases; the archived evidence matches a fresh recomputation and every
single-field mutation is rejected). Log in
`pytest.txt`; site-gate output in `site_gate.txt`. Existing GEMM/autograd suites
(`test_gemm_step.py`, `test_stream_autograd.py`, `test_differentiable_step_equivalence.py`,
`test_theme_adapp_1229_1825_76_tau_validation.py`) ran 174 passed after the change.

## Notes and limits

- Supported collision is BGK only; MRT and cumulant force terms (Guo-style forcing on the
  relaxation matrix) are not implemented and raise.
- `rho = sum_q f` is used as a divisor in `u* = (J + F/2)/rho`; the existing step inherits the
  same convention and no extra positivity guard is added for the force path.
- Verification is on small periodic boxes (`4^3` to `6^3`, `<= 5` steps, FP64) on the CPU runner;
  no large-grid or mixed-precision force claim is made.
- The central-difference step is `1e-6`; the gradient checks are FP64 directional / full
  differences, not a proof of correctness on all states.
