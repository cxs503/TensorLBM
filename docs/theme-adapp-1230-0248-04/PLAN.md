# project_volume contract hardening plan

Task key: `theme-adapp-1230-0248-04`

## Decision and hypothesis

The box-active projection repair is numerically useful on its intended moderate-scale inputs, but its public helper still has an incomplete input and floating-point contract. We hypothesize that malformed values can be silently converted or propagated, and that a nonzero subnormal-scale gradient can be mistaken for a zero gradient when its squared norm underflows.

The decision is to harden the helper without changing its optimisation semantics: reject invalid inputs before projection, and compare the linearised volume displacement directly against `[-tol, tol]` instead of forming `1 + displacement`, which loses small displacements to rounding.

## Predeclared invalid-input inventory

The audit will require `TypeError` or `ValueError` for all of the following:

1. NaN candidate value; 2. infinite candidate value; 3. NaN gradient; 4. infinite gradient; 5. NaN lower bound; 6. infinite upper bound; 7. NaN tolerance; 8. infinite tolerance; 9. negative tolerance; 10. Boolean candidate; 11. Boolean gradient; 12. Boolean lower bound; 13. Boolean tolerance; 14. string candidate; 15. string gradient; 16. missing gradient key; 17. extra gradient key; 18. missing lower-bound key; 19. extra upper-bound key; 20. lower bound above upper bound; 21. empty parameter map; 22. finite inputs whose displacement arithmetic overflows; 23. finite inputs whose multiplier breakpoint overflows.

The historical implementation must silently accept or return non-finite/arithmetically invalid results for at least 12 of these 23 cases. The repaired implementation must reject 23/23 with `TypeError` or `ValueError`.

## Predeclared valid regression and extreme-scale gates

- Recompute the existing 208 feasible projection cases from the committed box-active audit. Every coordinate must remain within `1e-12` of the stored repaired result, and every linearised-band residual must be `<= 1e-12`.
- Recompute the eight existing control cases and preserve their expected semantics.
- Eight additional finite extreme-scale cases must return finite, box-contained coordinates. Feasible cases must have displacement residual `<= 1e-12`; infeasible cases must retain the documented box-projection fallback.
- New pytest coverage: at least 30 passed, zero failed, zero skipped.
- Evidence tool: one command writes JSON; `--check` recomputes the verdict from raw rows.

## Variables and controls

Changed: validation, zero-gradient detection, and displacement-form band comparison. Unchanged: box projection, Euclidean hyperplane projection, infeasible-box fallback, zero-tolerance fallback, and optimiser call semantics.

The independent numerical reference remains the previously committed SLSQP comparison for the 208 moderate-scale cases. The new extreme-scale cases use direct displacement residuals and explicit expected feasibility, not a physical reference.

## Engineering link and limits

Scenario: `infra-for:suboff`. Serves the pending SUBOFF shape-optimisation volume-feasibility metric and protects the `C_T` error budget from invalid candidate points. This task does not compute drag and does not establish engineering acceptance; independent review remains required.

## Adversarial follow-up registered before the numerical fix

A post-implementation deterministic probe found two additional finite, feasible failures not covered by the first eight extreme cases: gradients `(1e200, -1e-200)` and `(1e300, -1e-300)` with candidate `(2, 2)`, box `[0, 3]^2`, and tolerance `0.1`. The historical bisection bracket is dominated by the tiny-gradient breakpoint, so the current candidate returns `(3, 2)` with displacement `2e200` or `2e300` instead of a feasible point.

Before changing the solver, we register two additional gates: both cases must return finite box-contained points with `|displacement| <= 0.1 + 1e-12`. The fix will replace global bisection with a sorted breakpoint active-set solve, which is the exact piecewise-linear projection and does not rely on bracket aspect ratio. No predeclared threshold is relaxed.
