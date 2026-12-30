# Distributed fast-path failure/dump evidence audit

## 1. Case and decision

The audited path is the driver-mode distributed SUBOFF fast path. The engineering decision is whether process return code, an SRES record, or dump-file existence is sufficient evidence that a run is usable. Legal controls are real distributed CLI runs; no experimental or analytic drag reference is used, so this audit makes no physical C_T accuracy claim.

## 2. Predeclared experiment

- Alternatives: weak evidence predicates versus a strict fail-closed gate.
- Hypothesis: at least four real failure modes are accepted by one or more weak predicates.
- Metrics: naive false accepts, strict rejections, legal-control acceptances.
- Thresholds: 12/12 invalid variants rejected, 4/4 legal controls accepted, 4/4 runtime findings strictly rejected and naively accepted by at least one weak predicate.
- Controls: L=4, shape [8, 8, 24], one local worker, one node, one thread, uniform initialization, zero or one step.
- Confounders: no timing or performance claim is made; spawn/import time is recorded only as diagnostic evidence.
- Repetitions: one deterministic real run per case; negative variants mutate an actual legal observation rather than synthetic solver output.
- Stopping rule: if the strict gate does not meet the predeclared counts, report INCONCLUSIVE rather than relaxing thresholds.

## 3. Method

1. Run the real CLI for four legal controls and four failure probes.
2. Bind each observation to the audited commit and SHA-256 hashes of the two production source files.
3. Parse SRES records, sanitize paths, record artifact hashes and modification times, and reject non-finite values in the strict gate.
4. Apply weak predicates to show fail-open behavior.
5. Apply the strict reference gate to legal controls, runtime findings, and twelve predeclared invalid variants.

## 4. Results

| quantity | measured | gate |
|---|---:|---:|
| legal controls accepted | 4/4 | 4/4 |
| invalid variants rejected | 12/12 | 12/12 |
| runtime findings strictly rejected | 4/4 | 4/4 |
| runtime findings with naive false accept | 4/4 | 4/4 |

### Runtime findings

| finding | rc | SRES count | naive false accepts | strict reasons |
|---|---:|---:|---|---|
| stale_dump_survives_failure | 1 | 1 | sres_present_only, final_artifact_exists, all_artifacts_exist | nonzero_returncode, error_key_present, dead_nonempty, worker_count_mismatch, artifact_final_stale, artifact_final_not_fresh, artifact_w_stale, artifact_w_not_fresh |
| partial_dump_without_sres | 1 | 0 | error_key_absent, final_artifact_exists | nonzero_returncode, sres_count_not_one, missing_or_invalid_sres, artifact_w_missing |
| nonfinite_state_returns_zero | 0 | 1 | returncode_only, sres_present_only, error_key_absent | worker_0_nonfinite_state |
| rendezvous_timeout_without_sres | None | 0 | error_key_absent | timeout, nonzero_returncode, sres_count_not_one, missing_or_invalid_sres |

### Invalid evidence variants

| variant | strict accepted | reasons |
|---|---:|---|
| missing_sres | False | sres_count_not_one, missing_or_invalid_sres |
| nonzero_returncode | False | nonzero_returncode |
| timeout | False | timeout |
| error_key_present | False | error_key_present |
| dead_nonempty | False | dead_nonempty |
| worker_count_mismatch | False | worker_count_mismatch |
| worker_nonfinite_state | False | worker_0_nonfinite_state |
| worker_short_tuple | False | worker_0_bad_tuple |
| artifact_missing | False | artifact_final_missing |
| artifact_stale_mtime | False | artifact_final_stale, artifact_final_not_fresh |
| artifact_hash_mismatch | False | artifact_final_hash_mismatch |
| bad_source_commit | False | bad_source_commit |

### Result figure

No field cloud map or comparison curve is generated because this is a backend evidence-contract audit, not a physical field computation. The tables and strict JSON are the relevant evidence; a PNG would not add a validity check.

## 5. Severity-ranked findings and disposition

1. **High — non-finite state returns zero.** The real `u_in=1e30` zero-step probe returns rc=0 with `workers[0][9]=false`; return-code-only and error-key-only predicates accept it.
2. **High — stale dumps survive a failed run.** A failed run using a missing weight file leaves previously written final and weight arrays byte-identical; file-existence predicates accept them.
3. **High — partial dump without SRES.** When the final array saves but the weight path has no parent, the CLI exits nonzero without SRES while the final array exists; a final-file predicate accepts it.
4. **Medium — rendezvous timeout without SRES.** An unavailable peer causes a 12 s external timeout and no SRES; a missing-error-key predicate fails open.

Disposition: **request changes to the production evidence contract**. The strict reference gate rejects all observed failures and accepts all legal controls, but the production CLI was not modified in this audit. Independent review remains required.

## 6. Checks not run and limitations

- Real multi-node halo exchange, fullnode mode, SIGKILL/node loss, large grids, long rollouts, checkpointing and performance scaling were not run.
- The rendezvous probe uses an external timeout as a safety leash; it is not a latency benchmark.
- The audit executor implemented and ran the checks; no separate reviewer or cross-model reproduction was available.
- No claim of engineering usability or physical drag accuracy is made.

## 7. Error judgement

No experimental or analytic drag baseline is in scope, so the `<3%` physical-accuracy question is **not applicable**. The legal controls are checked for evidence-contract consistency only. Engineering acceptance remains pending independent verification.

## 8. Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m tensorlbm.theme_adapp_1230_0640_94_dist_audit --check \
  --output docs/theme_adapp_1230_0640_94/evidence.json \
  --report docs/theme_adapp_1230_0640_94/REPORT.md \
  --work-dir work/theme_adapp_1230_0640_94_run
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_0640_94_dist_audit.py
```

Audited commit: `648a5c18d3b17f3996b7a764825232c29a0f3252`.
