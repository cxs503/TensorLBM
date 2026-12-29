# Independent adversarial review — WMLES implicit friction-velocity change

## Reviewed artifacts

- `src/tensorlbm/wall_model_les/laws.py` — production `solve_u_tau` bracket and zero clamp.
- `src/tensorlbm/theme_adapp_1229_1732_31_implicit_wall_ad.py` — custom-backward probe.
- `tests/test_theme_adapp_1229_1732_31_implicit_wall_ad.py` — probe contract tests.
- `docs/theme_adapp_1229_1732_31/results.json` — frozen evidence of the reviewed work.
- Frozen evidence schema `tensorlbm.implicit_wall_parameter_ad_probe.v1`, generated 2026-12-29T17:46:22.141346+00:00.
- This audit: `tools/theme_adapp_1229_1809_62_wall_law_audit.py`, evidence in `docs/theme_adapp_1229_1809_62/audit.json` and `table.md`.

## Independence limitations

The reviewer is a different agent session from the implementer and re-derived every published number from the frozen evidence file and from the production source, but it shares the same model family and the same repository snapshot. This is an independent recomputation, not an independent sign-off by a second reviewer.

## Scope and checks performed

- Recomputed the 12 published forward rows and the 48 published gradient rows from the frozen parameters, including the central-difference reference and the pass rule.
- Re-implemented the pre-change solver and ran a 216-point (u, y, nu, law) regression grid.
- Probed zero and near-zero velocity, the velocity and wall-distance gradient directions, invalid coefficients, the iteration knob, extreme y+, and naive autograd through the production bisection.
- Scanned the central-difference step over 5 scales from 0.01 down to 1e-08 to check that the reviewed reference sits on its accuracy plateau.

## Severity-ranked findings

### F1 (medium) — Log-law inversion is discontinuous at zero velocity and its parameter gradients do not vanish as u -> 0

Introduced by the reviewed change: partly: the zero clamp introduces the forward jump, the non-vanishing root itself is pre-existing.

For the pure log law the root of u = u_tau (ln(y u_tau / nu) / kappa + B) tends to exp(-kappa B) nu / y as u -> 0+, not to zero. The reviewed clamp returns exactly zero at u = 0, so the production map jumps by that limit; the probe returns zero gradients at u = 0 while the one-sided limit of du_tau/du is kappa and du_tau/dnu stays at exp(-kappa B) / y.

Evidence (from `audit.json`):

- `u_tau_at_zero` = 0.000000e+00
- `u_tau_at_1e-300` = 7.906657e-05
- `forward_jump` = 7.906657e-05
- `analytic_root_limit` = 7.906657e-05
- `root_limit_rel_error` = 1.714065e-16
- `legacy_root_at_zero` = 7.906657e-05
- `du_tau_du_at_zero` = 0.000000e+00
- `du_tau_du_at_1e-12` = 4.100000e-01
- `du_tau_du_limit` = 4.100000e-01
- `one_sided_fd_at_1e-12` = 4.100019e-01
- `du_tau_dnu_at_1e-12` = 7.906657e-02
- `viscous_reference_du_tau_dnu` = 1.290994e-05
- `spurious_grad_nu_ratio` = 6.124470e+03

Recommendation: Document the sub-log-region validity limit of the pure log law in the probe and either reject or fall back to a composite law when the root y+ falls below the log region, and state that the u = 0 convention is a convention, not a limit.

### F2 (medium) — The published 48/48 gradient claim is scope-limited

Introduced by the reviewed change: no (claim scope, not a code defect).

Of the published gradient rows, the expected-zero rows only assert that a hard maximum passes no gradient, and the non-zero log-law rows at the inactive-floor baseline are evaluated entirely below the log region, where the pure log law differs from the composite law by the reported relative amount at the same states.

Evidence (from `audit.json`):

- `gradient_rows` = 48
- `expected_zero_rows` = 16
- `nonzero_rows` = 32
- `log_nonzero_rows` = 12
- `log_nonzero_rows_entirely_below_log_region` = 6
- `max_log_vs_spalding_rel` = 2.879436e-01
- `log_region_y_plus` = 3.000000e+01

Recommendation: Report the zero-mask rows separately from derivative-accuracy rows, and add y+ at the root to every row so the validity range is visible.

### F3 (medium) — Production solver and probe accept different input domains

Introduced by the reviewed change: no (pre-existing production behaviour).

The production solver folds the sign of u, propagates NaN and infinity, and returns finite values for invalid wall coefficients, while the probe raises for the same inputs. The probe's forward-parity claim therefore holds only on the probe's restricted domain, and a rollout that production tolerates can raise inside the probe.

Evidence (from `audit.json`):

- `production_negative_u` = 4.630434e-03
- `production_positive_u` = 4.630434e-03
- `probe_negative_u_outcome` = raises ValueError
- `production_nan_outcome` = nan
- `probe_nan_outcome` = raises ValueError
- `production_inf_outcome` = inf
- `probe_inf_outcome` = raises ValueError
- `production_kappa_zero` = 6.666667e-04
- `probe_kappa_zero_outcome` = raises ValueError
- `production_kappa_negative` = 4.325184e+22
- `production_b_nan` = 1.479706e-26
- `probe_b_nan_outcome` = raises ValueError

Recommendation: Validate kappa and b in the production solver, and document the domain on which the probe mirrors the production forward.

### F4 (medium) — The Reichardt branch keeps an invalid lower bracket and silently returns the viscous endpoint

Introduced by the reviewed change: no (pre-existing); the reviewed docstring asserts the opposite.

For the Reichardt law u+ exceeds y+ over an intermediate range of y+, so the viscous estimate sqrt(u nu / y) is an upper bound there and the production bisection collapses onto its lower endpoint. The reviewed docstring states that the composite laws retain the viscous estimate as a valid lower bracket; the audit grid falsifies that statement for Reichardt, while Spalding and the fixed log law agree with an independent wide-bracket reference.

Evidence (from `audit.json`):

- `reichardt_points` = 66
- `reichardt_material_error_points` = 28
- `reichardt_collapsed_points` = 28
- `reichardt_max_rel_err` = 7.403343e-03
- `reichardt_max_abs_residual` = 2.026329e-03
- `reichardt_affected_y_plus_min` = 7.070989e-02
- `reichardt_affected_y_plus_max` = 3.869968e+00
- `spalding_max_rel_err` = 1.789716e-12
- `log_max_rel_err` = 0.000000e+00

Recommendation: Use a proven lower bound for the Reichardt law as well, and add a residual assertion to the production solver tests.

### F5 (low) — The public iterations knob has no convergence guard

Introduced by the reviewed change: no (pre-existing solver parameter).

The probe forwards the iteration count to the production bisection and then differentiates at whatever root comes back, so a small count silently returns an inconsistent forward and backward pair.

Evidence (from `audit.json`):

- `max_rel_err_at_iterations_1` = 1.712745e+00
- `max_rel_err_at_iterations_10` = 2.341050e-03
- `grad_kappa_reference` = 1.289459e-03
- `grad_kappa_iterations_1` = 4.257411e-03
- `grad_kappa_rel_err_iterations_1` = 2.301704e+00

Recommendation: Check the model residual after the forward solve and raise when it exceeds a declared tolerance.

### F6 (low) — Spalding inverse saturates silently at extreme y+

Introduced by the reviewed change: no (pre-existing, out of the reviewed scope).

Above the largest exact target the inverse returns the bisection ceiling, the production solver then collapses to u_tau = u / 60 with a vanishing residual in its own saturated model, so the failure is invisible to a residual check.

Evidence (from `audit.json`):

- `largest_exact_target` = 1.560000e+06
- `saturated_u_plus` = 6.000000e+01
- `saturated_ratio` = 1.572156e-01
- `reach` = {'y': 1000.0, 'nu': 0.0001, 'u': 10.0, 'root': 0.16666666666666663, 'y_plus': 1666666.6666666663, 'residual': -1.7763568394002505e-15, 'implied_u_plus': 60.000000000000014}, {'y': 100000.0, 'nu': 0.0001, 'u': 10.0, 'root': 0.16666666666666663, 'y_plus': 166666666.66666663, 'residual': -1.7763568394002505e-15, 'implied_u_plus': 60.000000000000014}, {'y': 10000000.0, 'nu': 0.0001, 'u': 10.0, 'root': 0.16666666666666663, 'y_plus': 16666666666.666662, 'residual': -1.7763568394002505e-15, 'implied_u_plus': 60.000000000000014}

Recommendation: Raise or clamp explicitly when the requested y+ exceeds the invertible range.

### P1 (positive) — Untested u and y directions agree with central differences

Introduced by the reviewed change: n/a.

The custom backward returns gradients for the velocity and the wall distance that the published table never exercised; this audit adds those rows and they agree with central differences at the same parameter point.

Evidence (from `audit.json`):

- `same_point_rows` = 12
- `same_point_pass` = 12
- `max_rel_err_u_fp64` = 4.505749e-11
- `max_rel_err_y_fp64` = 1.019928e-10
- `max_rel_err_u_fp32` = 5.518423e-08
- `max_rel_err_y_fp32` = 5.623418e-08

Recommendation: Add these rows to the probe's contract tests.

### P2 (positive) — The implicit backward is necessary: naive autograd through the production bisection is wrong

Introduced by the reviewed change: n/a.

Differentiating the production bisection directly returns gradients that differ from central differences by the reported relative error, which supports the design of the custom implicit backward.

Evidence (from `audit.json`):

- `max_rel_err` = 4.007788e-01
- `rows` = {'law': 'log', 'grad_production_autograd': [0.054952162547370134, 0.045359063534742554, 0.040680690379132675], 'grad_fd': [0.086671279919074, 0.07428217611588767, 0.06788927135389922], 'rel_errors': [0.3659703352866184, 0.38936813773498163, 0.40077880395756843], 'max_rel_err': 0.40077880395756843}, {'law': 'spalding', 'grad_production_autograd': [0.07717389568125611, 0.0526992115922315, 0.04406768563208261], 'grad_fd': [0.08584034216427283, 0.07117723981042712, 0.06626148232533047], 'rel_errors': [0.10096006451642192, 0.2596058552903968, 0.3349426531733897], 'max_rel_err': 0.3349426531733897}, {'law': 'reichardt', 'grad_production_autograd': [0.07735454714146839, 0.05215553620018246, 0.04261161027579828], 'grad_fd': [0.08671633298842213, 0.06708445808231711, 0.06097774401560285], 'rel_errors': [0.10795873769482012, 0.22253920369776056, 0.30119405098202856], 'max_rel_err': 0.30119405098202856}

Recommendation: State in the probe docstring that the production path must not be differentiated directly.

## Reproduction

- Full audit (a few minutes on one CPU core; blocks can be run in subsets with `--blocks`): `PYTHONPATH=src python3 tools/theme_adapp_1229_1809_62_wall_law_audit.py`
- Contract tests: `PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_1809_62_wall_law_audit.py`
- The two `xfail` tests in that module encode the invariants that F1 and F4 violate; they are expected to fail until the findings are fixed.

## Checks not run

- No WMLES rollout was executed; the audit is restricted to the wall-law inversion and its derivatives.
- No accelerator or multi-process execution path was exercised.
- Second-order derivatives of the probe were not tested; the reviewed work does not claim them either.

## Overstated claims

- The published gradient table reports 48 passing rows, of which 16 only assert that a hard maximum passes no gradient; the derivative-accuracy content is 32 rows.
- 6 of the 12 non-zero log-law rows are evaluated entirely below y+ = 30.
- The probe docstring states that the velocity derivative is singular at zero velocity; for the pure log law the one-sided limit is finite and equals kappa.
- The reviewed docstring states that the composite laws retain the viscous estimate as a valid lower bracket; the audit falsifies that statement for the Reichardt law.

## Disposition and remediation

- Merged production bracket fix: **approve with notes**.
- Probe contract and documentation: **request changes**.

The bracket fix removes a real endpoint collapse for the pure log law and leaves the composite laws bitwise unchanged away from exactly zero velocity, so the merged production change is sound within its stated scope, but its docstring claim that the composite laws keep a valid lower bracket is wrong for Reichardt and needs a follow-up fix. The probe needs the u and y directions added to its contract tests, an explicit statement of the sub-log-region validity limit and of the zero-velocity convention, a residual guard on the iteration knob, and a documented input domain.
