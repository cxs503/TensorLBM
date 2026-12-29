# X58 adversarial review — X17 viscosity stall floor

## Reviewed object and independence

- Reviewed X17 commit `a8ab59af1`, `tools/suboff_accuracy/x17_fp32_viscosity_recovery.py`, and `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` (SHA-256 `1462c468c18b29bc7317d6b4a4e2a87b0eb2ffffd91b0ba11dc31658cd13d6ab`).
- Reviewed artifact: `docs/suboff_accuracy/X58_viscosity_floor_audit.json` (payload SHA-256 `515be6b3b03d7ea641cc7dc04db803b892aaa7b2cb05f6dadb75b66e58d728e4`).
- Independence limitation: this is an executor-authored adversarial audit, not an external reviewer. It reuses the production collision kernel as the system under test, independently reconstructs the stress mode, and independently recomputes decay metrics from raw traces. It does not independently reimplement the GEMM summation order.

## Scope and checks performed

- Reconstructed the intended X17 execution path: one-cell equilibrium plus pure stress deviation; packed BGK GEMM collision; background subtraction; log-linear fit of stress decay; conversion from fitted decay coefficient to effective viscosity; bisection under an assumed monotone PASS predicate.
- Reproduced both published anchor points at 1200 steps with relative difference `0.0`.
- Scanned 61 logarithmic amplitudes at 600 steps; 54 lie below the published X17 floor.
- Repeated the predeclared max-range below-floor counterexample at 120/600/1200/2400/4800 steps.
- Recomputed every selected-window metric from the stored raw trace with both log-linear and endpoint estimators.
- Checked the fp64 arm against the closed-form trace `eps*(1-1/tau)^n`; maximum relative error `1.9436326933889918e-14`.
- Ran 16 targeted tests and the evidence `--check`; both passed.

## Severity-ranked findings

### X58-F1 — high — the bisection monotonicity premise is false

X17 `stall_floor()` states that error is small at large amplitude and grows monotonically toward `-100%` as amplitude decreases. The dense scan finds **9/54** below-floor amplitudes for which the production fp32 operator passes the frozen `|e| <= 5%` gate. Both estimators agree on all nine PASS classifications. There are **9** adjacent below-floor decision changes.

Example: at `eps=0.0020133394232152817`, log-fit `e=0.0017410493105074476` and endpoint `e=0.0038163507013078135`, both PASS, while the neighbouring `eps=0.0018431746876702965` has log-fit `e=0.08881688468393967`, FAIL.

**Affected scope:** every X17 floor value obtained by bisection, and any downstream argument that treats the floor as a physical stall boundary.

**Reproduction:** run the X58 CLI and inspect `below_floor_both_estimator_passes` and `adjacent_below_floor_disagreements` in the JSON.

### X58-F2 — high — the selected counterexample is strongly window-dependent

For `eps=0.005318295896944989`, the log-fit error spans `0.198772559316571` (**19.877256 percentage points**) over five windows:

| steps | log-fit e | endpoint e | class |
|---:|---:|---:|:---:|
| 120 | 0.07696167944558208 | 0.05859797289881152 | FAIL |
| 600 | 0.0020662742782864285 | 0.012748596040384808 | PASS |
| 1200 | -0.013009796826869868 | -0.006420809153027007 | PASS |
| 2400 | -0.09114647416866706 | -0.07230853950376925 | FAIL |
| 4800 | -0.12181087987098893 | -0.1027171644466155 | FAIL |

**Affected scope:** the numerical meaning of `eps_floor`; a single 500/1000-step window cannot establish a dtype-wide viscosity stall.

### X58-F3 — medium — X17 narrative overstates the operator evidence

The X17 findings say that below the floor “the fp32 stress relaxation stalls” and that the main-anchor configuration is “effectively inviscid.” The new evidence supports only a narrower statement: the particular pure-stress probe is window- and amplitude-sensitive, with non-monotone rounding islands. No hull stress distribution or C_T was measured. The shear-wave comparison remains a diagnostic extrapolation and should be labelled WITHHELD for physical diagnosis.

**Remediation:** replace the universal stall wording with the observed probe-specific behavior; retain the fp64 control and parameter-rounding results; do not use `eps_floor` as a fail-closed production gate without a monotonicity proof or a window-robust definition.

## Checks not run

- No SUBOFF solver case, hull field, wall-model run, C_T, or stationarity assessment.
- No remote compute or GPU run.
- No independent reimplementation of the CPU GEMM accumulation order.
- No external/independent human or model review.

## Overstated claims identified

- “Below the floor the fp32 stress relaxation stalls” is not universally true for the production operator.
- “The same configuration cannot recover viscosity in fp32 populations” is stronger than the one-cell evidence; the result is probe- and window-dependent.
- The X17 shear-wave amplitude/floor ratio is not a validated hull-flow diagnosis.

## Disposition

**REQUEST CHANGES** to X17 before its floor or “effectively inviscid” conclusion is reused in H3/SP1 decisions. The X58 evidence itself is **approve with notes** for the scoped operator audit; independent review remains pending.
