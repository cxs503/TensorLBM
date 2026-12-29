# X19 adversarial review — X12 analytic normalization

## Reviewed artifacts

- Earlier X12 implementation and evidence at commit `02998076c`, repository path
  `tools/suboff_accuracy/x12_sensitivity.py` and
  `docs/suboff_accuracy/X12_sensitivity.json`.
- X19 corrected integrator, raw-force extract, evidence JSON and tests in this change.

## Independence and limits

The review reconstructs the analytic and normalization path from source and raw
force summaries.  It does not rerun the X12 solver, inspect an external primary
source, or independently reproduce the earlier force histories.  It shares the
repository's production profile and inverse-frame constants, but uses a separate
derivative-free frustum integrator.  No remote computation was used.

## Checks performed

- Read the X12 call path and the mother-area helper implementation.
- Integrated mother and variant geometry at L=40/60/120 and three perturbation steps.
- Checked 4000/8000-panel convergence and mother-helper parity.
- Reauthenticated the extracted X12 payload by canonical SHA-256.
- Recomputed every X12 C_T elasticity from raw `fx0`, `fx1`, speed and variant area.
- Added positive, negative, invalid-input and tamper tests.

## Severity-ranked findings

### F1 — major, confirmed: mother-only zeros were generalized to variants

`suboff_analytic_wetted_area` reads `config.r_over_l` but neither the hull-form
inverse-frame map nor the other three multipliers.  X12 therefore obtains exact
zeros by construction.  The variant-aware integral gives, at L=60 and
`h_rel=0.001`:

| axis | area elasticity | volume elasticity |
|---|---:|---:|
| l_over_d_mult | -0.839072563 | -1.737282575 |
| nose_len_mult | -0.051732640 | -0.082890987 |
| stern_len_mult | -0.129801276 | -0.179828862 |

Reproduction: run the X19 CLI and inspect `analytic_scan.rows`.

### F2 — major, confirmed: corrected normalization flips three diagnostic elasticities

| row | published | variant-aware | sign flip |
|---|---:|---:|---|
| l_over_d_p1pct | -0.303443929 | 0.533337233 | yes |
| nose_len_p1pct | -0.009156554 | 0.042563308 | yes |
| stern_len_p1pct | -0.015331904 | 0.114577950 | yes |

The largest relative elasticity change is 847.317%.
Reproduction: run the X19 CLI and inspect `x12_recompute.rows`.

### F3 — minor, confirmed: physical optimization ranking is not supported

The underlying force rows are explicitly non-stationary start-up transients.  A
normalization correction does not turn them into steady C_T values.  Any claim
that the corrected table identifies the physically best parameter to optimize
remains unsupported.

## Checks not run

- New CFD runs, long-window stationarity, grid convergence and experimental comparison.
- Independent reproduction of the earlier X12 force histories.
- Soft-weight phase aliasing and AD gradients.
- External primary-source verification of the experimental anchor.

## Overstated claims

- "The three hull-form multipliers have exactly zero analytic wetted-area elasticity."
- Any optimization priority derived from those zeros without a variant-aware denominator.
- Any implication that the short force rows are valid steady C_T values.

## Disposition

**Request changes** to the earlier X12 analytic claim and derived ranking.  The
raw force diagnostics may be retained if relabeled non-stationary and recomputed
with variant-aware area.  X19's correction is **pending independent review**.
