# Adversarial review — implicit WMLES wall-parameter gradients

## Reviewed artifacts

- Source change in `src/tensorlbm/wall_model_les/laws.py`.
- New probe `src/tensorlbm/theme_adapp_1229_1732_31_implicit_wall_ad.py`.
- Contract tests `tests/test_theme_adapp_1229_1732_31_implicit_wall_ad.py`.
- One-click experiment `tools/theme_adapp_1229_1732_31_implicit_wall_probe.py`.
- Raw evidence `docs/theme_adapp_1229_1732_31/results.json` and `pytest.txt`.

## Independence limitations

This is a self-review by the implementer using the same model and context. It is
not an independent reviewer sign-off. The disposition below therefore remains
pending independent review.

## Scope and checks performed

- Reconstructed the forward path from `differentiable_solve_u_tau` through the
  production `solve_u_tau` bisection and each wall-law evaluation.
- Re-derived the implicit derivatives for the log and Reichardt laws and the
  nested Spalding inverse map.
- Compared custom backward gradients with central differences of the same
  discrete forward objective for both dtypes, both viscosity-floor regimes,
  and all three laws.
- Reproduced the old log-law bracket failure with a faithful legacy solver and
  checked the fixed root residual independently through `law_u_plus`.
- Cross-checked the fixed vectorized log solver against the separate scalar
  Newton path over five additional parameter sets.
- Ran the new contract tests together with the existing WMLES and LES wall
  tests; raw output is in `pytest.txt`.
- Ran the strict site-information scan on every added or modified text file.

## Severity-ranked findings

### High — none open

No open blocking correctness or security issue was found in the stated scope.

### Medium — fixed: log-law lower bracket was not a lower bound

The pre-fix solver used `sqrt(u nu / y)` as the lower bisection bound for every
law. For the pure log law below the log region, the log law lies above the
viscous line, so that value can be above the root. The negative control in
`results.json` shows two of three roots collapsing onto the endpoint; the
largest absolute residual is `0.014015975489229615`. The fix uses a zero lower
bound only for the log law. The fixed maximum absolute residual is
`1.3877787807814457e-17`, and the scalar-path cross-check passes.

### Low — second-order derivatives are not claimed

The custom backward uses a detached Spalding inverse evaluation and analytic
first-order partials. Double-backward behavior was not tested and is not part
of the capability claim.

### Low — FP32 reference convention

FP32 AD is evaluated with FP32-rounded tensor parameters and compared with an
FP64 central-difference reference at the unrounded baseline. This is a slight
parameter-location mismatch, not a same-point derivative check. The observed
maximum relative difference is `1.338630376948768e-07`, well inside the
predeclared FP32 threshold, so it does not change the disposition.

### Low — hard-maximum kink is rejected

`nu_floor == nu` has no unique derivative. The probe fails closed instead of
silently choosing a subgradient.

## Checks not run

- Full repository test suite.
- Long-time rollout or production wall-model integration.
- Experimental or resolved-flow physical validation.
- Accelerator execution.
- Second-order AD / double backward.
- Concurrency or distributed execution.

## Overstated claims

No physical accuracy, production performance, accelerator, or second-order
claim is made. The evidence supports local first-order derivatives of the
stated discrete inversion only.

## Disposition

**Approve with notes, pending independent review.** The log-bracket defect is
fixed and covered by a negative control plus an independent scalar-path check.
The gradient evidence is internally consistent and below all predeclared
thresholds. The unrun checks above remain explicitly out of scope.
