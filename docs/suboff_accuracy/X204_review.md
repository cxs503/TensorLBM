# X204 adversarial review — X184 stair-step scientific inference

## Reviewed object and independence

- Target commit: `41374212886700eebb3110ecbaf7b117be8fde30`.
- Target source SHA-256: `6038c118e915c502f209363f37e5b4d261c6095706976b716dbf6aa6408945e1`.
- Target result SHA-256: `c8bf1e062724803cc6afe998ab0c36b85fa78df16b21fd49edad0eb4510fcdcc`.
- Reviewed artifacts: the X184 estimator source, archived four-point result, stored fit, and scientific wording.
- Independence limitation: this is a same-executor static adversarial review. The archived numerical values were inspected during task selection, so the archived outcome is not blind; the eight synthetic controls were fixed before implementation. Different-model review remains pending.

## Scope and checks performed

- Reconstructed the X184 execution path from raw archived `L` and `C_T` values without calling the target fit function.
- Replayed all six stored fit quantities; maximum relative identity error 3.117e-14.
- Derived the old model limit and the algebraic bound on `L_for_2pct`.
- Fitted the competing non-zero-asymptote model and performed four leave-one-out refits.
- Ran eight known-parameter synthetic controls; 8/8 recovered within the predeclared 1e-08 relative tolerance.
- Exercised a fail-closed engineering extrapolation gate with canonical, corrected, legal, and invalid controls.
- Ran 45 targeted pytest cases; all passed. One-click `--check` passed; `py_compile` passed; strict site scan returned `[]` for every added file.

## Severity-ranked findings

### HIGH X204-F1 — `ct_smooth` is not a smooth-geometry asymptote

X184 implements `C_T=exp(a)*L^-p`. For the replayed `p=1.24246229171`, the limit at infinite `L` is 0; `exp(a)=26.5588913843` is exactly `C_T(1)`. The field name and finding wording therefore assert an asymptote that the fitted model does not contain.

Reproduction: `PYTHONPATH=. python3 tools/suboff_accuracy/x204_x184_scientific_audit.py --check`.

### HIGH X204-F2 — `L_for_2pct` is an unavoidable out-of-domain extrapolation

For every positive `p`, `(1.02)^(-1/p)<1.02`. X184 reports `0.984188129281` while the smallest observed `L` is 12, so the estimate lies 12.1927908323 times below the observed domain. It cannot support the statement that stair-step error is below 2% on the studied grids.

Reproduction: inspect `old_model_replay.fit.l_for_2pct_upper_bound_for_positive_p` and `old_model_replay.extrapolation_factor_min_L_over_l2` in the evidence JSON.

### HIGH X204-F3 — the data do not identify a geometry-only error law

The four archived points are transient, use a soft wall, and have no independent smooth-geometry reference. The competing fit gives model-dependent `C_INF=0.173197753036`, `p=1.87590316004`, and `L_for_2pct=259.455548678`. Leave-one-out estimates span 126.275141331–358.398419752 (2.83823416054x). This is a diagnostic of model sensitivity, not a validated resolution requirement.

Reproduction: inspect `asymptotic_model.full_fit` and `asymptotic_model.leave_one_out` in the evidence JSON.

## Overstated claims

- X184's phrase “stair-step error drops below 2% at very coarse grids” is not supported by its fitted model or observed domain.
- The corrected `L_for_2pct` must not be promoted to an engineering requirement; it is out of domain and based on four non-stationary points.
- Arithmetic replay accuracy is not physical accuracy. No statement about the main experimental anchor or the 3% criterion is made.

## Checks not run

- Solver rerun, smooth-geometry reference run, stationarity acquisition, grid/time convergence, remote production, and main-anchor comparison: **not_run**.
- Primary-source re-transcription and different-model independent review: **not_run**.
- Field-level comparison and pressure/friction decomposition: **not_run** and not used.

## Error judgment and disposition

Old-fit arithmetic identity error is 3.117e-14; synthetic parameter recovery error is at most 9.368e-14. Physical `C_T` error against the experimental reference and the question whether it is below 3% are **not evaluated**.

Disposition: **REQUEST_CHANGES** to X184's scientific wording and resolution estimate before reuse in H5/SP1. Rename `ct_smooth` to the `L=1` scale or fit a non-zero asymptote; report extrapolation domain and model sensitivity; require stationarity and an independent smooth reference before engineering use. X204 remains pending independent review.

## Resource accounting and limits

- Solver steps: 0. Remote jobs: 0. GPU jobs: 0. Remote node-hours: 0.
- Local work is deterministic standard-library arithmetic and pytest only.
- No existing source, test assertion, or acceptance threshold was modified.
