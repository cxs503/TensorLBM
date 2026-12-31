# X310 - independent adversarial audit of the SP1-D1 stability-gate decision

Audited branch commit: `4ee9bd50db5fff36c2c410f5fa95f7beedfd5c15`. Audited results digest: `b119410d5b14007cdb5f75131180b352d936bac05cb6e1142b359856517c789c`. All numbers below are recomputed from the raw per-step series by `tools/suboff_accuracy/x310_sp1_d1_gate_audit.py` (zero shared code with the audited analysis tool).

**Disposition: request_changes.** the audited lane's own decision (FAIL, confirmation run not dispatched) is confirmed; the arm-level gate verdict of the as-is control arm is not reproducible under the pre-registered continuity requirement and must not be consumed by a dispatcher.

## 0. Summary of the recomputation

- published fields reproduced: 297/297 (max relative difference 0.000).
- the as-is control arm: gate as implemented yes, continuity reading no; 20 of 30 100-step windows after step 1000 reach the 1e-3 threshold (max 0.011, 68.104 x the late-half mean).
- the decisive arm carries a non-reproducible resume at step 1870: the re-run of the 9 dropped steps differs from the original by up to 9.242e-04 relative; 0 gate-violating blocks occur before that resume and 83 after it.
- the audited lane's own decision (FAIL, confirmation run not dispatched) is reproduced and stands; the arm-level pass flag of the control arm and the failure attribution of the fix arm do not.

## 1. Gate verdict under three readings of the same pre-registration text

| arm | as implemented (two window means + length) | continuity, whole run | continuity, after step 1000 | peak clause after step 1000 | published gate |
|---|---|---|---|---|---|
| B0 | yes | no | no | yes | yes |
| A1 | no | no | no | yes | no |
| B2 | no | no | no | yes | no |

## 2. Why the readings differ (recomputed)

| arm | late-half mean | drift bias (late half) | max 100-step window after step 1000 | windows at/above 1e-3 | max/mean | first 20-step block at/above 1e-3 | last-1000-steps max block amplitude |
|---|---|---|---|---|---|---|---|
| B0 | 1.564e-04 | 2.496e-04 | 0.011 | 20/30 | 68.104 | 1901 | 0.018 |
| A1 | 0.002 | 1.240e-05 | 0.007 | 18/30 | 3.944 | 1921 | 0.009 |
| B2 | 0.001 | 6.087e-05 | 0.013 | 23/30 | 12.266 | 1301 | 0.014 |

## 3. Integrity of the stitched history

| arm | jobs | start inferred | dropped tail steps | stitched steps | max dropped-tail vs re-run rel diff | seams with jump > 5x median | stitch errors |
|---|---|---|---|---|---|---|---|
| B0 | 14 | 2 | 38 | 4000 | 9.783e-11 | 0 | 0 |
| A1 | 15 | 2 | 57 | 4000 | 9.242e-04 | 1 | 0 |
| B2 | 6 | 3 | 52 | 4000 | 0.000 | 0 | 0 |

## 4. Resume reproducibility (dropped tail of a stopped job vs the re-run of the next job)

| arm | divergent resumes | seam step | dropped tail steps | max rel diff tail vs re-run | odd/even of the original tail | odd/even of the re-run | blocks at/above gate before the seam | blocks at/above gate from the seam |
|---|---|---|---|---|---|---|---|---|
| B0 | 0 | - | - | - | - | - | - | - |
| A1 | 1 | 1870 | 9 | 9.242e-04 | 2.832e-07 | 3.089e-04 | 0 | 83 |
| B2 | 0 | - | - | - | - | - | - | - |

## 5. Recomputation against the published table

| arm | fields | match | mismatch | missing | max rel diff |
|---|---|---|---|---|---|
| B0 | 106 | 106 | 0 | 0 | 0.000 |
| A1 | 109 | 109 | 0 | 0 | 0.000 |
| B2 | 82 | 82 | 0 | 0 | 0.000 |

## 6. Findings (severity ranked)

### F1 (high) - the decisive arm's gate failure is seeded by a non-reproducible checkpoint resume

- impact: in the arm whose gate reading decided the verdict the re-run of the dropped tail does not reproduce the original steps, so the stitched history is not a single trajectory; the odd/even alternation of that arm is at the noise floor before the divergent resume and every gate violation of the arm occurs after it
- remediation: re-run the decisive arm in one uninterrupted job (or make the checkpoint carry the full state) and assert dropped-tail vs re-run agreement inside the driver before a gate reading is accepted
- evidence: `{"divergent_resumes": {"B0": [], "A1": [{"from_job": "D1_A1_j08.json", "to_job": "D1_A1_j09.json", "seam_step": 1870, "dropped_tail_steps": 9, "dropped_tail_vs_rerun_max_rel_diff": 0.0009241957404166624, "original_tail_odd_even_rel": 2.83172856878365e-07, "rerun_tail_odd_even_rel": 0.00030888605378649714}], "B2": []}, "artifact_localisation": {"B0": [], "A1": [{"seam_step": 1870, "from_job": "D1_A1_j08.json", "to_job": "D1_A1_j09.json", "blocks_before_seam": 93, "blocks_at_or_above_gate_before_seam": 0, "blocks_at_or_above_gate_from_seam": 83, "first_block_at_or_above_gate_from_seam_step": 1921, "envelope_three_blocks_before": [3.90196908329538e-08, 4.1593348241724653e-08, 4.6275009255773095e-08], "envelope_three_blocks_from_seam": [0.00017046532964683954, 0.00010347211276102154, 7.378989825612583e-05], "original_tail_odd_even_rel": 2.83172856878365e-07, "rerun_tail_odd_even_rel": 0.0003`

### F2 (high) - arm-level stability gate is fail-open against the pre-registered continuity requirement

- impact: the pre-registration requires both criteria to hold continuously for >= 2 flow-through times; the implemented rule evaluates two long-window means plus a total-length test, so a locally strong alternation whose signed mean cancels over a long window passes the gate
- remediation: evaluate both criteria on non-overlapping sub-windows over the whole >= 2 flow-through span and require every sub-window to pass (fail-closed); do not consume an arm-level pass flag that is not backed by the sub-window reading
- evidence: `{"arms_passing_as_implemented_but_failing_continuity": ["B0"], "as_implemented_pass": {"B0": true, "A1": false, "B2": false}, "continuity_whole_run": {"B0": false, "A1": false, "B2": false}, "B0_fine_scan_max_dke_odd_even_rel": {"value": 0.010649226367292113, "start_step": 3501}, "B0_fine_windows_at_or_above_gate": 20, "B0_fine_windows_total": 30, "B0_late_half_mean": 0.00015636599068774348, "threshold": 0.001}`

### F3 (high) - per-job criterion readings contradict the arm-level gate verdict inside the same artifacts

- impact: a reader or dispatcher that trusts the arm-level flag ignores the per-job criterion trips stored next to it
- remediation: make the arm verdict the conjunction of the sub-window readings and report the per-job criterion readings in the same table; a job-level trip must never be silently overridden
- evidence: `{"per_arm": {"B0": {"n_jobs": 14, "n_jobs_own_gate_pass_false": 12, "n_jobs_with_criterion_trip": 5, "jobs_with_criterion_trip": [{"job": "D1_B0_j09.json", "own_gate_full_dke": 0.0038169350871943763, "own_gate_trips": ["odd_even_rel"]}, {"job": "D1_B0_j10.json", "own_gate_full_dke": 0.0027962699799233535, "own_gate_trips": ["odd_even_rel"]}, {"job": "D1_B0_j11.json", "own_gate_full_dke": 0.0029205028828635992, "own_gate_trips": ["odd_even_rel"]}, {"job": "D1_B0_j12.json", "own_gate_full_dke": 0.001498615998775137, "own_gate_trips": ["odd_even_rel"]}, {"job": "D1_B0_j14.json", "own_gate_full_dke": 0.0015116086255414923, "own_gate_trips": ["odd_even_rel"]}]}, "A1": {"n_jobs": 15, "n_jobs_own_gate_pass_false": 12, "n_jobs_with_criterion_trip": 5, "jobs_with_criterion_trip": [{"job": "D1_A1_j10.json", "own_gate_full_dke": 0.001920108050076029, "own_gate_trips": ["odd_even_rel"]}, {"job": "D1`

### F4 (medium) - the criterion-1 metric can cancel: sub-window maxima exceed the long-window mean by a large factor

- impact: the metric is a signed mean over adjacent-step pair differences; sub-windows with opposite alternation phase cancel, so a long window can report a value far below the local amplitude
- remediation: report the sub-window maximum next to every window mean and gate on the maximum
- evidence: `{"B0": {"late_half_mean": 0.00015636599068774348, "fine_scan_max": 0.010649226367292113, "max_over_late_half_mean": 68.10449203470456, "n_fine_windows_at_or_above_gate": 20}, "A1": {"late_half_mean": 0.0018083494394396972, "fine_scan_max": 0.0071323494608831195, "max_over_late_half_mean": 3.944121255177883, "n_fine_windows_at_or_above_gate": 18}, "B2": {"late_half_mean": 0.0010705464071122692, "fine_scan_max": 0.013131052079688166, "max_over_late_half_mean": 12.265747652274454, "n_fine_windows_at_or_above_gate": 23}}`

### F5 (medium) - falsification clause 'B0 shows no growth while A1 does' is not evaluated under its literal reading

- impact: the recorded clause set drives the mechanism attribution; under the literal reading the boundary/fp32-seed pump is excluded by the control arm itself, not only by the fix arm
- remediation: state the reading of 'while A1 does' explicitly in the pre-registration and record both
- evidence: `{"b0_late_growth_rate_per_step": 0.00015285239074117125, "a1_late_growth_rate_per_step": 0.0005501005524953678, "falsify_rate_threshold": 0.002, "implemented_reading_fires": false, "literal_reading_fires": true, "published_clauses": ["A1 dKE odd/even relative value reaches 1e-3 after step 1000"]}`

### F6 (medium) - the gate series is a region-of-interest box, not the full domain

- impact: the gate reads the kinetic energy of a small box around the hull; the full-domain kinetic-energy history is not exported, so a far-field-dominated mode cannot be gated from the archived artifacts
- remediation: export the full-domain kinetic-energy history next to the region-of-interest series and gate on both; state the region of every gate reading
- evidence: `{"B0": {"roi_shape": [230, 22, 22, 22], "roi_cells": 10648, "domain_cells": 432000, "roi_fraction_of_domain": 0.024648148148148148, "full_domain_far_field_rms": 0.0008295867119527955, "full_domain_near_wall_rms": 0.0016477122043469456, "full_domain_argmax_zyx": [50, 52, 0]}, "A1": {"roi_shape": [370, 22, 22, 22], "roi_cells": 10648, "domain_cells": 432000, "roi_fraction_of_domain": 0.024648148148148148, "full_domain_far_field_rms": 0.00018227998470042494, "full_domain_near_wall_rms": 0.00032598881194299833, "full_domain_argmax_zyx": [26, 53, 106]}, "B2": {"roi_shape": [840, 22, 22, 22], "roi_cells": 10648, "domain_cells": 432000, "roi_fraction_of_domain": 0.024648148148148148, "full_domain_far_field_rms": 0.0004920744300245173, "full_domain_near_wall_rms": 0.0009584867955755095, "full_domain_argmax_zyx": [31, 31, 0]}}`

### F7 (medium) - resumed jobs report start_step 0 and are placed by an inference rule; the audit supplies the missing evidence

- impact: the stitched history is only a single trajectory if the re-run of the dropped tail reproduces it; the audited artifacts do not carry that evidence
- remediation: write the resumed start step in the driver block and keep the dropped tail in the artifacts
- evidence: `{"B0": {"n_jobs_start_inferred": 2, "n_jobs": 14, "dropped_tail_steps_total": 38, "max_dropped_tail_vs_rerun_rel_diff": 9.782706764846164e-11, "n_seams_jump_over_median_above_5": 0, "n_seams_jump_above_5x_median_and_2x_p90": 0, "n_divergent_resumes": 0, "stitch_errors": [], "series_length_ok": true, "series_length_matches_kept_steps": true}, "A1": {"n_jobs_start_inferred": 2, "n_jobs": 15, "dropped_tail_steps_total": 57, "max_dropped_tail_vs_rerun_rel_diff": 0.0009241957404166624, "n_seams_jump_over_median_above_5": 1, "n_seams_jump_above_5x_median_and_2x_p90": 0, "n_divergent_resumes": 1, "stitch_errors": [], "series_length_ok": true, "series_length_matches_kept_steps": true}, "B2": {"n_jobs_start_inferred": 3, "n_jobs": 6, "dropped_tail_steps_total": 52, "max_dropped_tail_vs_rerun_rel_diff": 0.0, "n_seams_jump_over_median_above_5": 0, "n_seams_jump_above_5x_median_and_2x_p90": 0, "n_di`

### F10 (medium) - criterion 1 is not drift-invariant: the drift bias is of the order of the reading

- impact: a monotone drift alone can move the criterion-1 reading towards the threshold; in the audited control arm the late-half drift bias exceeds the measured late-half reading, so the reading cannot be attributed to alternation
- remediation: gate on a drift-robust estimator (per-block fit of 1 + t + (-1)^t, or the sub-window maximum of the drift-removed amplitude) and report the drift bias next to every reading
- evidence: `{"per_arm": {"B0": {"full_window_drift_bias": 0.00018208741880004956, "late_half_drift_bias": 0.0002495704234804333, "late_half_reading": 0.00015636599068774348, "late_half_drift_bias_over_threshold": 0.2495704234804333, "late_half_drift_bias_over_reading": 1.596065886083984}, "A1": {"full_window_drift_bias": 1.20872654706513e-05, "late_half_drift_bias": 1.2401011368571105e-05, "late_half_reading": 0.0018083494394396972, "late_half_drift_bias_over_threshold": 0.012401011368571104, "late_half_drift_bias_over_reading": 0.006857641061018307}, "B2": {"full_window_drift_bias": 0.00019883236561632015, "late_half_drift_bias": 6.086726470227903e-05, "late_half_reading": 0.0010705464071122692, "late_half_drift_bias_over_threshold": 0.06086726470227903, "late_half_drift_bias_over_reading": 0.056856259848150445}}, "threshold": 0.001, "definition": "drift bias = |least-squares slope per step| / mean`

### F8 (low) - the '>= 2 flow-through' span of the gate is the whole run, start-up transient included

- impact: a continuity requirement over a span that starts at step 0 cannot be separated from the ramp and the start-up discontinuity that the hypothesis names as the seed
- remediation: run the gate window past the warm-up (>= 2 flow-throughs after the ramp) before gating
- evidence: `{"B0": {"steps": 4000, "flow_through_steps": 2000.0, "flow_throughs": 2.0, "sustained_two_flow_throughs": true}, "A1": {"steps": 4000, "flow_through_steps": 2000.0, "flow_throughs": 2.0, "sustained_two_flow_throughs": true}, "B2": {"steps": 4000, "flow_through_steps": 2000.0, "flow_throughs": 2.0, "sustained_two_flow_throughs": true}}`

### F9 (informational) - the published arithmetic is reproducible from the raw series

- impact: the audit's findings are about the decision rule, the metric and the resume path, not about arithmetic errors
- remediation: none
- evidence: `{"B0": {"n_fields": 106, "n_match": 106, "n_mismatch": 0, "n_missing": 0, "max_rel_diff": 0.0, "all_match": true}, "A1": {"n_fields": 109, "n_match": 109, "n_mismatch": 0, "n_missing": 0, "max_rel_diff": 0.0, "all_match": true}, "B2": {"n_fields": 82, "n_match": 82, "n_mismatch": 0, "n_missing": 0, "max_rel_diff": 0.0, "all_match": true}}`

## 7. Falsifiability of this audit

`tools/suboff_accuracy/x310_test_sp1_d1_gate_audit.py` exercises the audit gate with pre-declared mutations of the evidence file: truncated series (internal consistency), swapped pair and reflected late window (published comparison), quiet control (fail-open finding disappears), repaired resume (artefact finding disappears), perturbed published value and published gate flag (comparison), published verdict (decision reproduction), kept-steps mismatch (internal consistency), constant control and injected coherent alternation (both readings fail), second divergent resume (artefact count).

## 8. Checks not run

- no solver step was executed; the audit is a static recomputation of the archived series.
- the full-domain kinetic-energy history is not present in the audited artifacts, so a full-domain gate reading could not be recomputed.
- the field-level amplitude maps of the audited jobs are stored as float32 summaries only; the region-of-interest coverage finding is therefore based on the recorded shapes and amplitudes.
- independence limit: the published table was read before the audit preregistration; the recomputation, the sub-window readings and the integrity tests are independent of the audited code.
