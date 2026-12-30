DONE — implementation complete, pending independent verification — 16/16 snapshot report false accepts closed

# T15 residual snapshot-report semantics audit

## 1. Case introduction

The singular `snapshot/` ratchet computes a Git-index inventory and a frozen policy digest, but its supplemental `validate_report` function is also used as an evidence gate. That validator previously checked only top-level keys, non-negative counts, finding kind/reason presence, and two count identities. It did not bind the report policy, schema type, tracked count, or finding payload to the repository audit.

This is a software evidence-integrity case for `infra-for:suboff`: a forged clean report could otherwise hide tracked snapshot drift from the artifact-hygiene gate. No physical geometry, mesh, or flow parameters apply.

| Item | Value |
|---|---|
| Reviewed baseline commit | `e379c749745b24ac290bfba723cc4d1b23972bd7` |
| Implementation commit | `076f7c4ef` |
| Reviewed snapshot tool SHA-256 | `e22fe0c910e1020ca404b5428c2854c42cfd9fcf7f763c87a683bb454277b09c` |
| Imported legacy ratchet SHA-256 | `baed514e666deb545a9e6032f8d756303a3fd995b3318e29c34aaed73f91c7ea` |
| Frozen policy SHA-256 | `992cb9e94f917759d895010df593bab37109d0dd8c1a35483f5371adc92cbe48` |
| Predeclared report mutations | 16 |
| Legitimate controls | 5 |
| Live snapshot findings | 0 |

## 2. Method

1. Reconstructed the old execution path: `load_policy` → `audit_repository` → `validate_report`.
2. Predeclared 16 single-concept mutations covering policy fields, count fields, schema numeric aliases, and finding payload semantics.
3. Ran each mutation through the old validator and through a new strict validator.
4. The strict validator requires matching snapshot-tool, legacy-tool, and policy SHA-256 values, reloads the policy, recomputes the live Git-index audit, and compares the complete report with recursive type-sensitive equality.
5. Added five controls: canonical report, compact JSON, recursively reordered keys, a genuine inventory-drift failure report, and a genuine oversize failure report. The two failure controls use temporary Git repositories and prove the strict gate accepts legitimate failing evidence rather than merely requiring `all_pass=true`.
6. Ran the new tests together with the existing T15 snapshot and policy-strictness tests.

The predeclared decision rule was: old false accepts = 16, strict rejections = 16, strict control accepts = 5, and live findings = 0. No threshold was changed after observing results.

## 3. Results

| Metric | Observed | Predeclared | Deviation |
|---|---:|---:|---:|
| Old-validator false accepts | 16/16 | 16/16 | 0 cases |
| Strict-gate rejections | 16/16 | 16/16 | 0 cases |
| Strict-gate control accepts | 5/5 | 5/5 | 0 cases |
| Live snapshot findings | 0 | 0 | 0 findings |
| Pytest | 80 passed, 1 warning in 32.47s | at least 24 passed | 0 failures |

### Mutation matrix

| Mutation | Old accepted | Strict accepted |
|---|---|---|
| `policy_max_bytes_bool` | true | false |
| `policy_entry_count_negative` | true | false |
| `policy_inventory_digest_bad` | true | false |
| `policy_snapshot_dir_wrong` | true | false |
| `policy_extra_key` | true | false |
| `counts_tracked_mismatch` | true | false |
| `schema_version_bool` | true | false |
| `schema_version_float` | true | false |
| `policy_not_object` | true | false |
| `counts_tracked_zero` | true | false |
| `policy_digest_uppercase` | true | false |
| `policy_max_bytes_zero` | true | false |
| `drift_missing_fields` | true | false |
| `oversize_missing_fields` | true | false |
| `finding_extra_key` | true | false |
| `finding_reason_whitespace` | true | false |

### Control matrix

| Control | Strict accepted |
|---|---|
| `canonical` | true |
| `compact_json` | true |
| `reordered_keys` | true |
| `legitimate_inventory_drift` | true |
| `legitimate_oversize` | true |

## 4. Figures

No figure is included. This task audits a deterministic software evidence gate; it has no field quantity, contour, or physical comparison curve. The raw mutation/control matrices and source hashes above are the appropriate evidence in place of a plot.

## 5. Notes, severity, and limitations

- **High severity, confirmed:** the old validator accepts forged clean reports with invalid policy objects, invalid digests, wrong directories, zero caps, mismatched tracked counts, and bool/float schema aliases. Reproduction: any row in the mutation matrix with `old accepted=true`.
- **High severity, confirmed:** the old validator accepts malformed finding payloads that omit required drift/oversize fields, add arbitrary keys, or use a whitespace-only reason.
- **Medium severity, confirmed:** Python equality aliases (`True == 1`, `1 == 1.0`) make type-sensitive comparison mandatory; ordinary dictionary equality is insufficient.
- **Remediation delivered:** `tools/theme-siteadapt-1230-1811-48_snapshot_report_audit.py` provides `validate_report_strict`, one-command audit generation, and exact evidence recheck.
- **Disposition:** request changes for any workflow that treats the old structural validator as a trust boundary. The supplemental strict gate is complete pending independent review.
- **Independence limitation:** this review and implementation were performed in the same agent session; no different-model reviewer has yet reproduced the findings.
- **Not run:** full repository test suite, CI workflow execution, remote compute, performance measurement, and any physics or engineering acceptance.
- **Additional checks:** the focused repository-layout pytest passed (23 tests, 300 subtests). The standalone layout checker still reports four pre-existing findings (`regression_report.md`, `src/tensorlbm/shape_gradient.py.bak`, `claims/`, `themes/`); this change adds none of them.
- **Overclaim boundary:** these results establish software gate behavior only. They do not establish SUBOFF accuracy, solver maturity, or engineering usability.

## 6. Error and acceptance statement

The reference for this audit is the reviewed implementation identified by the SHA-256 values above, not an experimental or scientific reference. The observed software deviation from the predeclared expectation is **0 cases** for all three primary metrics. A physical error criterion such as “<3%” is not applicable because no physical observable or reference dataset is involved.

The evidence supports the narrow conclusion that the old report validator false-accepts 16/16 predeclared mutations and the supplemental strict gate rejects 16/16 while accepting 5/5 legitimate controls. **待独立复核。**
