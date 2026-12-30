# X125 — adversarial audit of the X119 confirmation-budget gate

**Disposition:** `REQUEST_CHANGES`. Current zero-eligible result reproduced: `True`.

## Scope and independence

- Reviewed commit: `5812a190786faddec631f83ab621012beaf57c28`; X119 last commit: `5812a190786faddec631f83ab621012beaf57c28`.
- Independently parsed the frozen raw JSON and the literal Table 14 registry; no X119 numeric helper was reused for reconstruction.
- Same executor and working-tree context; no second model or human reviewer repeated this audit.
- No solver steps, remote jobs, GPU jobs, or physical C_T accuracy claim.

## Reproduction

- Five evidence rows reproduced: `True`; four budget rows reproduced: `True`.
- Overall maximum relative difference: `0.000e+00` (gate `<=1e-12`).

| Evidence row | Max relative difference | Source hashes | Budget |
|---|---:|---|---|
| l240_single_node_six_repeats | 0.000e+00 | True | True |
| l240_two_node_carried_over | 0.000e+00 | True | True |
| l240_fast_reference_failed_probe | 0.000e+00 | True | True |
| l120_ad_timed_loop | 0.000e+00 | True | True |
| l90_mixed_precision_pilot | 0.000e+00 | True | True |

## Predeclared counterexamples

- X119 false accepts: **9/9**.
- Strict reference rejections: **9/9**.

| Case | Mutation | X119 | Strict reference |
|---|---|---|---|
| P1 | total_steps=1 | ACCEPT | REJECT:ValueError:total steps are inconsistent with flow-through counts |
| P2 | warmup_steps=0 | ACCEPT | REJECT:ValueError:warmup_steps must be a positive integer |
| P3 | sample_steps=0 | ACCEPT | REJECT:ValueError:sample_steps must be a positive integer |
| P4 | sample_fraction=1.5 | ACCEPT | REJECT:ValueError:sample fraction must be between 0.2 and 1.0 |
| P5 | missing steps_per_flow_through | ACCEPT | REJECT:ValueError:missing protocol fields: ['steps_per_flow_through'] |
| P6 | REAL Ma with null value | ELIGIBLE | WITHHELD |
| P7 | all REAL but measured source hash differs | ELIGIBLE | WITHHELD |
| P8 | all REAL but failed probe completed zero runs | ELIGIBLE | WITHHELD |
| P9 | root-step row with a numeric budget and all dimensions REAL | ELIGIBLE | NOT_SUPPORTED |

## Cross-resolution selection counterexample

- Eligible synthetic rows: `['eligible_l120', 'eligible_l240']`.
- X119 `validated_cheapest`: `eligible_l120` at `L=120`.
- Strict comparability groups: `[[120.0, 'lattice_step'], [240.0, 'lattice_step']]`; strict choice: `None`.
- Wall time alone cannot rank different resolutions as if they were accuracy-equivalent.

## Severity-ranked findings

### F1 — HIGH — Protocol validator accepts internally inconsistent plans

- Evidence: P1-P5: 5/5 accepted by X119 and 5/5 rejected by the strict reference.
- Remediation: Validate all step-count fields and their algebraic consistency, including 0.2 <= sample_fraction <= 1.0.

### F2 — HIGH — Selection gate ignores null REAL values and provenance failures

- Evidence: P6-P8: 3/3 returned ELIGIBLE despite null Ma, source-hash mismatch, or zero completed runs with rc=255.
- Remediation: Require non-null REAL values, no withheld reasons, matching source hashes, and successful completed-run metadata.

### F3 — HIGH — A root-step row can be promoted to a lattice-budget candidate

- Evidence: P9: X119 build_payload listed a root_step row as ELIGIBLE when given a numeric budget.
- Remediation: Require step_semantics == lattice_step before eligibility.

### F4 — HIGH — Future validated_cheapest can compare different resolutions

- Evidence: Two eligible rows at L=120 and L=240 selected eligible_l120 by wall time alone.
- Remediation: Group by resolution and step semantics before selecting; return ambiguous when multiple accuracy-non-equivalent groups remain.

### F5 — MEDIUM — Protocol minimum sample fraction is mislabeled

- Evidence: X119 exports minimum_sample_fraction=0.8, while frozen protocol section 4 states a 20% minimum; 80% is only the derived minimum-plan fraction after 2 warm-up plus 8 sampled flow-throughs.
- Remediation: Keep protocol_minimum_sample_fraction=0.2 and minimum_plan_sample_fraction=0.8 as separate fields.

## Checks not run

- Remote solver execution
- Independent run-length wall-clock validation
- Main-anchor C_T accuracy or stationarity
- Same-batch Ma/lattice/GEMM/checkpoint factorial sweep
- Full repository test suite
- Independent second-model review

## Overstated claims avoided

- No archived C_T is claimed accurate or stationary.
- No current X119 row is claimed eligible; the zero-eligible snapshot is preserved.
- The confirmed selection defects are latent for the current snapshot and blocking before the gate is used to promote future candidates.

## Disposition

`REQUEST_CHANGES` — The current zero-eligible snapshot is numerically reproduced, but the public validator and future selection path fail open on predeclared counterexamples.

Status: **待独立复核**.
