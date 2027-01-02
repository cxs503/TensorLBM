# Zero-shared audit of the merged T11 wall-model parameter AD gradient probe (m37998)

Task key: `theme-adapp-0102-0357-85` · scenario: infra-for:suboff · serves: pending-card
(SUBOFF main-anchor C_T vs experiment: wall-model parameter gradients are the
prerequisite for wall-model parameter optimization in the high-Re SUBOFF drag chain).

## Audit target
Merged probe `tests/test-theme-adapp-0101-1738-66_wall_param_ad.py` (merge
`cad891815`): 5 tests asserting that the wall-law inversion
`differentiable_solve_u_tau_hardened` (module
`tensorlbm/theme_adapp_1229_1948_43_wall_law_hardened.py`) produces correct
gradients w.r.t. `nu_floor` (active/inactive), `kappa`, `b` (Spalding) and `b`
(log law), "AD vs central FD, fp64, relative error < 1e-6".

Key structural fact found during the audit: the "AD" is a **hand-written
implicit-function-theorem backward** (`torch.autograd.Function`), not torch
autograd through the bisection. The audit target is therefore the hand-derived
Spalding/log-law partials and the IFT chain rule.

## Method (two independent layers, zero-shared with the merged test)
- Layer 1: own central finite difference (own implementation, absolute h sweep
  1e-5..1e-8), no `gradcheck_kit` import.
- Layer 2: own analytic IFT reference — own Spalding form
  `y+ = u+ + a·B(κu+)`, `a = e^{−κb}`, `B(t) = e^t − 1 − t − t²/2 − t³/6`,
  own partials (∂Y/∂u+, ∂Y/∂κ, ∂Y/∂b), own 200-iteration bisection inversion;
  `dx/dp = −(∂F/∂p)/(∂F/∂x)` at the module's forward root. Floor-free.
- Diagnostic (non-independent, labeled): the merged kit's own sweep, to
  quantify the merged test's margin.

## Results
| direction | \|g\| | L1 FD min rel err | L1 FD order | L2 analytic rel err | merged-kit best rel err (margin) |
|---|---|---|---|---|---|
| D1 nu_floor active (spalding) | 2.207e+03 | 4.20e-11 | 2.02 | 0.0 | 1.74e-12 (5.8e5×) |
| D2 kappa (spalding) | 3.419e-06 | 4.52e-06 | −1.06 (floor) | 1.36e-11 | 7.10e-07 (1.41×) |
| D3 b (spalding) | 3.052e-07 | 2.88e-05 | −1.20 (floor) | 1.20e-11 | 5.39e-07 (1.86×) |
| D4 b (log) | 7.317e-01 | 4.74e-11 | −0.94 (floor) | 0.0 | 4.48e-11 (2.2e4×) |
| D5 nu_floor inactive | 0 | 0.0 (exact) | — | — | — |

- Merged 5/5 tests re-run on current main: **5 passed** (74.6 s, exit 0).
- Layer 2 (floor-free): all 4 non-zero directions confirmed to ≤ 1.4e-11.
- Layer 1 predeclared gates: A1 (min rel ≤ 1e-5) fails only for D3 (2.9e-5);
  A2 (FD order ≥ 1.5) fails for D2/D3/D4. Root cause quantified: fp64
  roundoff floor `eps·|f|/h ≈ 8e-12` (absolute) dominates once `|g| < 1e-5`;
  this is a limitation of the FD reference, not a defect of the audited code.

## Verdict
**SUPPORTED** — the merged claim "gradients correct, rel err < 1e-6" holds on
current main. The hand-written IFT backward is analytically and numerically
correct in all 4 non-zero directions (≤ 1.4e-11 via the floor-free reference)
and exactly zero in the inactive-floor direction. Caveat (F2): for the two
small-gradient directions the merged test's 1e-6 tolerance is met only at
FD-floor-limited steps with 1.4×/1.9× margin; the true gradients are
nonetheless confirmed by Layer 2. No standard was relaxed; the predeclared
A1/A2 outcomes are reported as measured.

## Reproduce
```
PYTHONPATH=$PWD/src python3 -m pytest tests/test-theme-adapp-0101-1738-66_wall_param_ad.py -v
python3 tools/theme-adapp-0102-0357-85_verify_wall_param_ad.py
python3 tools/theme-adapp-0102-0357-85_analytic_ift_reference.py
python3 tools/theme-adapp-0102-0357-85_merged_kit_margin.py   # diagnostic
```

## Safety statement
This is a numerical-methods audit of a wall-law inversion used in ship
resistance simulation; it does not replace any professional review or sign-off
required for safety-related engineering use.
