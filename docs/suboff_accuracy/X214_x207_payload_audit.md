# X214 residual adversarial audit of the X207 payload gate

## Scope and independence

Reviewed target commit: `b000382d0c6eec9a083ca94fbb8f9c97897c3ec1`.  The audit reconstructs the public
`validate_audit` execution path and mutates only the frozen X207 audit payload.
It does not rerun a physical trajectory.  Independence is limited by the same
repository, executor, and source context; different-model review remains
`not_run`.

## Findings

1. **HIGH — audit-payload fail-open.** `X207.validate_audit` accepted
   **16/16** predeclared
   single-concept mutations.  The unchecked fields include source identity,
   physical parameters, force/C_T/momentum difference summaries, stationarity
   labels, mutation-row results, independence disclosures, and resource accounting.
2. **HIGH — row summaries are not bound to row contents.**  The validator checks
   mutation/control row counts and aggregate counts but not each row's result, so
   a row can be flipped while the summary remains unchanged.
3. **MEDIUM — non-scientific metadata policy is implicit.**  Positive wall times
   are treated as volatile legal controls, while negative aggregate wall time is
   rejected by the cumulative gate.

## Mutation replay

| mutation | X207 accepted | X214 accepted | first X214 rejection |
|---|---:|---:|---|
| parity_source_commit | True | False | canonical_semantic_sha256 |
| parity_Re | True | False | canonical_semantic_sha256 |
| parity_steps | True | False | canonical_semantic_sha256 |
| parity_analytic_cb | True | False | canonical_semantic_sha256 |
| parity_force_delta | True | False | canonical_semantic_sha256 |
| parity_ct_delta | True | False | canonical_semantic_sha256 |
| parity_momentum_delta | True | False | canonical_semantic_sha256 |
| parity_compared_entries | True | False | canonical_semantic_sha256 |
| parity_stationarity_label | True | False | canonical_semantic_sha256 |
| mutation_row_result | True | False | canonical_semantic_sha256 |
| legal_control_row_result | True | False | canonical_semantic_sha256 |
| parity_wall_negative | True | False | resources:parity_wall_s |
| independence_empty | True | False | canonical_semantic_sha256 |
| checks_not_run_empty | True | False | canonical_semantic_sha256 |
| parity_summary_force | True | False | canonical_semantic_sha256 |
| canonical_source_commit | True | False | canonical_evidence |

The X214 cumulative gate rejected **16/16**
mutations and accepted the canonical payload plus
**6/6** legal controls.

| legal control | X207 accepted | X214 accepted |
|---|---:|---:|
| top_level_created_utc | True | True |
| parity_L20_wall_s | True | True |
| parity_L30_wall_s | True | True |
| resources_parity_wall_s | True | True |
| reverse_dict_order | True | True |
| json_whitespace_roundtrip | True | True |

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x214_x207_payload_audit.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x214_test_x207_payload_audit.py
```

## Checks not run and disposition

Physical solver replay, long-run stationarity, grid convergence, experimental
C_T accuracy, and different-model independent review were not run.  All target
states remain diagnostic and **未定常**.  Disposition: **request changes to the
X207 payload gate before its audit artifact is reused as BFL evidence**; the
X214 companion gate is pending independent review.
