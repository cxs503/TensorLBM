# X173 — independent audit of X170 force observables and evidence binding

**Disposition: REQUEST_CHANGES_TO_OBSERVABLE_QUALIFICATION_AND_EVIDENCE_BINDING.** Status: **待独立复核**.

## Scope and reference qualification

This audit reuses the twelve embedded X170 artifacts at Re=1000, L=20/30 and u_in=0.03/0.06/0.09. It does not run a solver. No experimental reference is used; the result is an archive-consistency and force-observable audit, not a physical accuracy validation. It does not replace professional review or sign-off.

Target artifact SHA-256: `e58b964dac960bb09916ff9f88ef65679291ca8cf2a66fc23244ba69a726cc76`. 
Solver source commit: `6ef063a716f596c90ac050d61208d356fdae23fa`. 
Evidence-bundler SHA-256: `d30d7f6bc8f086ebf80fc7e58c9858172e35e7bc137a82e970d61357f0b49718`.

## Method

For each arm, the audit applies X170's `warmup_steps` to the embedded `ct_time_series`, then independently recomputes `ct_cv`, `ct_wall_total` and `ct_fric` means. It fits C_T versus Ma for both force observers, computes the same-window observer difference, and reconciles the all-history observer difference reported by the production artifact. A separate mutation campaign runs four coherent semantic rebindings through X170 `--check` and the X173 strict cross-field gate.

## Recomputed results

- Arms recomputed: **12**; repeat pairs: **6**.
- Maximum |C_T recompute - X170 C_T|: **0.000e+00**.
- CV/wall-total slope sign disagreements: **2/2**.
- Same-window observer difference: **16.06155309%–258.11592672%**.
- X170 reported all-history observer difference: **188.60030870%–330.92618328%**.

| L | observer | slope dC_T/dMa | R² | max span % | classification | direction |
|---:|---|---:|---:|---:|---|---|
| 20 | CV total | -3.061252311 | 0.91520052 | 90.02259029 | DETECTED_MICRO | nonincreasing |
| 20 | wall total | 0.1409479643 | 0.93975739 | 11.80068922 | DETECTED_MICRO | nondecreasing |
| 30 | CV total | -0.7052615218 | 0.94344942 | 109.16587622 | DETECTED_MICRO | nonincreasing |
| 30 | wall total | 0.01233759875 | 0.22153828 | 2.15366174 | INCONCLUSIVE_MICRO | mixed |

| run | CV C_T | wall-total C_T | same-window observer diff % | all-history diff % | status |
|---|---:|---:|---:|---:|---|
| x170_L20_u0.03 | 0.5404165611 | 0.1178728790 | 78.18851466 | 188.60030870 | 未定常 |
| x170_L20_u0.06 | 0.2974843484 | 0.1219849734 | 58.99449028 | 204.86114144 | 未定常 |
| x170_L20_u0.09 | 0.2222818888 | 0.1325206211 | 40.38172799 | 232.22604615 | 未定常 |
| x170_L30_u0.03 | 0.1089655199 | 0.1264670747 | 16.06155309 | 330.92618328 | 未定常 |
| x170_L30_u0.06 | 0.0567790240 | 0.1250266984 | 120.19874535 | 315.38262019 | 未定常 |
| x170_L30_u0.09 | 0.0356725926 | 0.1277492356 | 258.11592672 | 322.49699238 | 未定常 |

## Severity-ranked findings

| severity | finding | evidence | remediation |
|---|---|---|---|
| BLOCKING | The fixed-Re Mach trend is force-observable dependent | `{"comparisons": [{"L": 20, "Ma": [0.05196152422706631, 0.10392304845413262, 0.15588457268119893], "ct_cv": {"classification": "DETECTED_MICRO", "fit": {"intercept": 0.6715289383796159, "r2": 0.9152005160652191, "slope": -3.061252311287114}, "max_rel_span_pct": 90.0225902881891, "monotonic_direction": "nonincreasing", "values": [0.5404165610856293, 0.2974843484151566, 0.2222818888094131]}, "ct_wall_total": {"classification": "DETECTED_MICRO", "fit": {"intercept": 0.10947841570312025, "r2": 0.9397573891280828, "slope": 0.14094796431796988}, "max_rel_span_pct": 11.800689219408579, "monotonic_direction": "nondecreasing", "values": [0.11787287898019116, 0.12198497339963392, 0.1325206211055189]}, "same_window_observer_difference_pct": [78.18851466294828, 58.994490281755304, 40.38172798722998], "slope_sign_disagreement": true}, {"L": 30, "Ma": [0.05196152422706631, 0.10392304845413262, 0.15588457268119893], "ct_cv": {"classification": "DETECTED_MICRO", "fit": {"intercept": 0.14043197279445077, "r2": 0.9434494208552487, "slope": -0.7052615217581486}, "max_rel_span_pct": 109.16587621570496, "monotonic_direction": "nonincreasing", "values": [0.10896551990662656, 0.056779023973084396, 0.03567259260811918]}, "ct_wall_total": {"classification": "INCONCLUSIVE_MICRO", "fit": {"intercept": 0.12513217537709564, "r2": 0.22153827983751917, "slope": 0.012337598745672699}, "max_rel_span_pct": 2.1536617377741507, "monotonic_direction": "mixed", "values": [0.12646707473146818, 0.12502669841285896, 0.12774923560372237]}, "same_window_observer_difference_pct": [16.061553085635566, 120.19874535378906, 258.1159267202975], "slope_sign_disagreement": true}], "same_window_observer_difference_max_pct": 258.1159267202975, "same_window_observer_difference_min_pct": 16.061553085635566, "slope_sign_disagreement_count": 2}` | Report CV-only and wall-total results side by side; require observer agreement or an independently validated force observable before entering the H3 error budget. |
| HIGH | X170's observer diagnostic is all-history, not the reported sample window | `{"reason": "The production artifact uses warmup_steps=0; X170 later slices its own warmup_steps but does not recompute observer_difference_pct on that slice.", "same_window_range_pct": [16.061553085635566, 258.1159267202975], "x170_reported_range_pct": [188.6003086977069, 330.92618328074934]}` | Add a same-window observer difference computed from ct_cv and ct_wall_total after applying X170 warmup_steps. |
| HIGH | The X170 evidence gate accepts four semantic rebindings | `{"mutation_campaign": [{"expected_x170_accept": true, "expected_x173_reject": true, "mutation": "source_commit_rebind", "x170_check_accepted": true, "x170_check_rc": 0, "x173_rejection_reason": "source commit is not the frozen solver source commit", "x173_strict_accepted": false}, {"expected_x170_accept": true, "expected_x173_reject": true, "mutation": "artifact_configuration_rebind", "x170_check_accepted": true, "x170_check_rc": 0, "x173_rejection_reason": "x170_L20_u0.03: raw configuration lattice_speed is not bound", "x173_strict_accepted": false}, {"expected_x170_accept": true, "expected_x173_reject": true, "mutation": "artifact_result_reference_area_rebind", "x170_check_accepted": true, "x170_check_rc": 0, "x173_rejection_reason": "x170_L20_u0.03: raw result reference area is not bound", "x173_strict_accepted": false}, {"expected_x170_accept": true, "expected_x173_reject": true, "mutation": "stationarity_metrics_rebind", "x170_check_accepted": true, "x170_check_rc": 0, "x173_rejection_reason": "x170_L20_u0.03: stationarity record is not reproducible", "x173_strict_accepted": false}], "x170_mutations_accepted": 4, "x173_mutations_rejected": 4}` | Adopt the X173 cross-field bindings: frozen source commit, exact factorial identities, raw configuration/result binding, analytic area recomputation, full stationarity recomputation and geometry recomputation. |
| MEDIUM | Solver source commit and evidence-bundler identity are conflated | `{"note": "The current evidence-bundler file hash is recorded separately because post-processing changed after the solver source commit.", "solver_source_commit": "6ef063a716f596c90ac050d61208d356fdae23fa", "x170_tool_sha256": "d30d7f6bc8f086ebf80fc7e58c9858172e35e7bc137a82e970d61357f0b49718"}` | Carry both solver_source_commit and evidence_tool_sha256 in downstream evidence manifests. |
| LOW | All arms remain non-stationary micro diagnostics | `{"all_runs_stationary": false, "max_ct_recompute_abs_delta": 0.0}` | Keep the result diagnostic and require the frozen stationarity triple plus experimental reference for any accuracy claim. |

## X170 false-accept reproduction

| mutation | X170 --check rc | X170 accepted | X173 strict accepted | X173 rejection |
|---|---:|---|---|---|
| source_commit_rebind | 0 | True | False | source commit is not the frozen solver source commit |
| artifact_configuration_rebind | 0 | True | False | x170_L20_u0.03: raw configuration lattice_speed is not bound |
| artifact_result_reference_area_rebind | 0 | True | False | x170_L20_u0.03: raw result reference area is not bound |
| stationarity_metrics_rebind | 0 | True | False | x170_L20_u0.03: stationarity record is not reproducible |

## Limitations and checks not run

- Same repository and embedded artifacts; no independent solver or new physical run.
- Exploratory inspection preceded the formal archive-audit prereg; no blind solver prediction is claimed.
- No main-anchor experimental comparison, long-time stationarity or grid-convergence study was run.
- All arms remain non-stationary micro diagnostics; no `<3%` accuracy statement is made.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x173_x170_observable_audit.py --check
PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x173_test_x170_observable_audit.py
```
