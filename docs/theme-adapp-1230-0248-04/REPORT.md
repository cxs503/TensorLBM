# DONE — implementation complete, pending independent verification — project_volume 23/23 rejected, 208/208 preserved

## 1. Case introduction

`tensorlbm.suboff_shape_opt.project_volume` projects scaled SUBOFF hull parameters onto a box and the linearised volume band `|gv . (x - 1)| <= tol`. It is called by the differentiable shape-optimisation loop before candidate geometries are evaluated. A projection that silently accepts malformed values or returns a non-finite/infeasible point can corrupt optimisation evidence and the downstream `C_T` error budget.

This task is a pure projection-contract change; it does not solve a flow field and does not change the drag model. Scenario: `infra-for:suboff`. Serves: pending SUBOFF shape-optimisation volume-feasibility metric.

## 2. Method

The predeclared audit compared the historical implementation with the repaired helper on:

- 23 malformed or arithmetic-overflow inputs;
- 208 previously committed feasible projection cases;
- 8 existing control semantics;
- 10 finite extreme-scale cases, including two mixed-dynamic-range counterexamples registered before the active-set fix.

The repair adds finite-real/key/bounds validation, compares volume displacement directly instead of forming `1 + displacement`, and replaces global bisection with an exact sorted-breakpoint active-set solve. A final absolute feasibility gate fails closed when no representable float point satisfies the band. The independent numerical reference for the moderate-scale regression remains the previously committed SLSQP projection comparison; it is an algorithm reference, not a physical experiment.

## 3. Results

| Quantity | Result |
|---|---:|
| Historical bad accepts | 20/23 |
| Repaired contract rejections | 23/23 |
| Existing feasible regressions preserved | 208/208 |
| Maximum coordinate difference vs stored repair | 4.441e-16 |
| Maximum displacement residual | 8.084e-15 |
| Existing control semantics preserved | 8/8 |
| Finite extreme-scale cases | 10/10 |
| Combined pytest | 96 passed, 0 failed, 0 skipped |

The two mixed-dynamic-range cases use gradients `(1e200, -1e-200)` and `(1e300, -1e-300)`. Both return finite box-contained points with displacement magnitude below `0.1`.

## 4. Figures and raw evidence

No field cloud or convergence curve is produced because this task computes no PDE field. The evidence is the machine-readable case table in `results.json`, the summary in `results.md`, and the pytest/audit logs. The external progress report includes a contract-summary figure generated from the same JSON.

## 5. Reproduction and checks

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-0248-04_project_volume_contract_audit.py \
  --output docs/theme-adapp-1230-0248-04/results.json \
  --markdown docs/theme-adapp-1230-0248-04/results.md
PYTHONPATH=src python3 tools/theme-adapp-1230-0248-04_project_volume_contract_audit.py \
  --check --output docs/theme-adapp-1230-0248-04/results.json
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme-adapp-1230-0248-04_project_volume_contract.py \
  tests/test_suboff_shape_opt.py \
  tests/test_theme-adapp-1230-0156-82_volume_projection.py
```

Observed exit codes: audit generation `0`; audit `--check` `0` with `{"errors": [], "passed": true}`; pytest `0` with `96 passed`. Every added/modified file passed `site_gate` with `[]`.

## 6. Error judgement and limitations

- Coordinate difference against the stored repaired projection: `4.441e-16`, below the predeclared `1e-12` gate.
- Displacement residual: `8.084e-15`, below the predeclared `1e-12` gate.
- No physical reference value is computed in this task, so the question “is the engineering error below 3%?” is not applicable and is not claimed.
- Zero-tolerance and infeasible-box fallback semantics are preserved.
- Finite inputs can still define a band with no representable float point; such cases now raise `ValueError` instead of returning an infeasible candidate.
- This is not an engineering acceptance verdict and does not replace professional review for safety-relevant ship applications.

## 7. Independence and disposition

The executor performed implementation and self-checks only. Independent review has not run. Disposition: **implementation complete, pending independent verification**.
