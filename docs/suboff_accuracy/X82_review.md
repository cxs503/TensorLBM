# X82 adversarial review

## Reviewed artifacts

- `tools/suboff_accuracy/x82_uncertainty_sensitivity.py`
- `tools/suboff_accuracy/x82_test_uncertainty_sensitivity.py`
- `docs/suboff_accuracy/X82_uncertainty_sensitivity.json`
- `docs/suboff_accuracy/X82_uncertainty_sensitivity.md`
- Archived input: `docs/suboff_accuracy/X56_sensitivity_robustness.json`, SHA-256 `a78783d27799a100951be1016e4417adf03080429513131b4a18461c4721ff26`.

## Independence limitations

This is an executor self-review, not an independent human or model review. The author of X82 also authored this review. The X56 data were produced by another lane, but X82 shares the repository context and does not independently rerun the solver. All numerical claims below are bound to the archived JSON and the X82 recomputation.

## Scope and checks performed

- Reconstructed the point-estimate path from archived C_T window means and validated the used windows against dense force histories.
- Replayed 36 predeclared bootstrap groups: 2 lengths x 3 step sizes x 2 tail windows x 3 block lengths, 2000 replicates each.
- Verified paired resampling uses identical indices for base/plus/minus and all seven parameters.
- Ran 24 X82 tests and 74 combined X19/X56/X82 tests; all passed with one third-party deprecation warning.
- Ran the evidence `--check`; stable payload matched exactly and the source hash matched.
- Ran strict site scans on all X82 repository files; every result was `[]`.
- No solver, remote job, GPU job, or physical C_T validation was run.

## Severity-ranked findings

### HIGH - temporal bootstrap must not be presented as physical precision

H4 was falsified: the maximum number of primary groups with a CI95 crossing zero is **0/12**, not the predeclared >=6/12. All 100 source runs are non-stationary 60-step transients. Narrow bootstrap intervals therefore cannot support a claim that the sensitivity magnitudes are physically precise. Remediation: keep the diagnostic-only scope statement in every downstream use.

### MEDIUM - point reproduction uses archived window means, with raw-force lineage validation

The 126 point elasticities reproduce with maximum relative difference **0.000e+00** because the published full-precision C_T window means are the point-estimate source. Dense force histories independently reproduce those used windows with maximum relative difference **4.621e-16**. This is transparent and sufficient for the audit, but downstream text must not say the point elasticities were obtained solely from raw fx without using archived summaries.

### MEDIUM - external validity is absent

The result is a stable ordering inside the archived micro-flow only. It does not establish a validated SUBOFF optimization ranking, grid convergence, stationarity, or agreement with the experimental C_T. Remediation: require stationary production runs and independent physical validation before using the ranking for design decisions.

### LOW - bootstrap resolution is limited by short tails

`tail20` contains 12 samples; at block length 10 only two circular blocks are drawn before truncation. Rank probabilities are correspondingly discrete. The predeclared block-length 3/5/10 check mitigates but does not remove this limitation.

### LOW - single deterministic realization per perturbation

The bootstrap resamples time, not independent solver realizations. It cannot measure ensemble, model-form, geometric, or numerical-method uncertainty. No claim of those uncertainty components is made.

## Checks not run

- New solver runs or remote compute: not run.
- Stationary production C_T validation: not run.
- Grid-convergence or experimental-error assessment: not run.
- Independent external review: not run.

## Overstated claims check

The supported claim is: under the declared paired temporal resampling, `eps` ranks first and `u_in` second in every primary group; minimum top-1 probability for `eps` is **1.000000**, and minimum rank-2 probability for `u_in` is **1.000000**. The unsupported claim would be that these are physically optimal SUBOFF parameters; the evidence explicitly rejects that interpretation.

## Disposition

Approve with notes by the executor for the scoped diagnostic audit; request no code changes. H4 remains falsified and must be reported as such. Independent review pending.
