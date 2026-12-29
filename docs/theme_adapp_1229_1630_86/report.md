# Independent audit of the archived AD evidence

## 1. Case and scope

This audit reconstructs the numerical and accounting claims in the two archived AD evidence bundles from eight JSON files. It checks the finite-difference derivatives, optimisation trajectory, L=120 force/C_D evaluation, tail-window stability, L=240 blockage record, node-hour ledgers, and container sharded-equivalence summary. It does not rerun the solver or infer unmeasured remote results.

## 2. Method

Each checked quantity is recomputed from stored primitives with an independent implementation. Numeric checks use relative tolerance 1e-12; structural and invariant checks use exact equality. Source SHA-256 hashes bind the verdict to the audited files.

## 3. Results

| quantity | recomputed value |
|---|---:|
| source files | 8 |
| checks passed | 330 / 330 |
| maximum relative difference | 1.6890222467706059e-14 |
| finite-difference checks | 9 |
| maximum FD relative error | 0.051841297413637924 |
| loop initial J | 0.10296057909727097 |
| loop final J | 0.092028886079788208 |
| L=120 baseline mean C_D | 0.30986770326711227 |
| L=120 optimized mean C_D | 0.30891352941067413 |
| L=120 delta C_D | 0.00095417385643814523 |
| L=120 relative improvement | 0.0030792943129527377 |
| L=240 completed baseline/optimized repeats | 2 / 0 |
| node-hours including cancelled estimates | 9.9015639999999987 |
| cancelled estimated node-hours | 2.5 |
| non-cancelled node-hours | 7.4015639999999987 |
| invalid-command records with rc=0 | 6 |
| container equivalence world sizes | [2, 4] |
| maximum container relative loss/force/gradient | 5.4655054576481226e-16 / 1.2629929034427686e-15 / 5.3982156622770628e-16 |

## 4. Figures

No figure is included because this is a read-only evidence-consistency audit; the relevant curves are the already archived force histories, and the audit's contribution is numerical reconciliation rather than a new field computation.

## 5. Findings and limitations

### F1 [high] The L=240 shape comparison remains unmeasured

Evidence: `{"completed_baseline_repeats": 2, "completed_optimized_repeats": 0, "status": "blocked"}`

Impact: No L=240 direction, improvement, or validation error can be claimed from this bundle.

Remediation: Keep the L=240 conclusion explicitly blocked until both cases complete the requested window.

### F2 [high] The cross-node remote AD claims remain unmeasured

Evidence: `{"l240_multinode_ad": false, "remote_equivalence": false, "scaling_n1_n2_n4": false}`

Impact: The bundle supports container equivalence only; it does not support remote equivalence, scaling, or the first multi-node L=240 window.

Remediation: Do not promote the container result to a remote or scaling claim.

### F3 [medium] Zero repeat spread is deterministic reproducibility, not independent uncertainty

Evidence: `{"baseline_mean_cd": 0.30986770326711227, "optimized_mean_cd": 0.3089135294106741, "repeat_numeric_identical": true, "repeat_timing_distinct": true}`

Impact: The two repeats have identical force, C_D, and stability payloads while their timing records differ. A 0% spread must not be interpreted as statistical repeatability.

Remediation: Label the result as bitwise deterministic repetition; use independent seeds or perturbation studies for uncertainty.

### F4 [medium] The node-hour verdict is sensitive to cancelled-runtime estimates

Evidence: `{"budget_node_hours": 8.0, "cancelled_estimated_node_hours": 2.5, "noncancelled_node_hours": 7.401563999999999, "run_node_hours": 9.901563999999999}`

Impact: The archived total exceeds the budget, but the subtotal excluding cancelled estimates is below it. Both numbers are needed to interpret the overrun.

Remediation: Report measured/non-cancelled and estimated/cancelled node-hours separately in future headlines.

### F5 [medium] Six invalid-command records carry exit code zero

Evidence: `{"invalid_empty_command_zero_rc": 6}`

Impact: Automation that trusts only the exit code can misclassify failed launches as successful runs.

Remediation: Gate on the explicit outcome field and return a nonzero exit code for invalid commands.

### F6 [low] The largest audited gradient error is above 3% but below 15%

Evidence: `{"below_15_percent": true, "below_3_percent": false, "fd_max_rel_err": 0.051841297413637924}`

Impact: The gradient passes the historical 15% gate but does not meet a 3% accuracy claim.

Remediation: Retain the explicit 5.1841% value and avoid describing this audit as a <3% validation.

### F7 [info] The optimisation objective decreases monotonically over the recorded loop

Evidence: `{"final_J": 0.09202888607978821, "history_rows": 9, "initial_J": 0.10296057909727097}`

Impact: The stored trajectory is internally consistent; this is not an independent convergence proof.

Remediation: No action required beyond independent review.

## 6. Error judgment

- All 330 checked derivations pass at relative tolerance 1e-12: **yes**.
- Maximum audited AD-versus-FD relative error is 0.051841297413637924; it is **not <3%** and is **<15%**.
- No experimental reference is present in this bundle, so no experimental error percentage is claimed.
- The L=240 and remote multi-node conclusions remain unmeasured; arithmetic consistency does not remove those scope limitations.

## 7. Disposition

Recommended disposition: **approve_with_notes**. Review status: **pending_independent_review**.
