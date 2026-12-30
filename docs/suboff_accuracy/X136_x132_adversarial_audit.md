# X136 — independent adversarial audit of the X132 strict evidence gate

## Scope and independence

Reviewed X132 commit `d32d919d1a6c`. The executor independently reconstructed the X21 baseline, replayed the sixteen X132 source mutations, and applied sixteen new predeclared evidence mutations. No solver step or remote job was used. A second model or external reviewer has not repeated this audit.

## Baseline reproduction

| metric | value |
|---|---:|
| source hashes matched | 89/89 |
| rows re-executed against committed evidence | 94/94 |
| rows independently pointer/arithmetic checked | 94/94 |
| maximum re-execution row relative error | 0.000e+00 |
| maximum independent relative error | 3.687e-15 |
| X132 baseline mutations reproduced | 16/16 |
| clean synthetic control accepted | True |

## New predeclared evidence mutations

| mutation | class | X132 accepted | X136 rejected |
|---|---|---:|---:|
| re_list | source_type_or_series_context | True | True |
| re_dict | source_type_or_series_context | False | True |
| ct_list | source_type_or_series_context | True | True |
| ct_dict | source_type_or_series_context | True | True |
| series_re_string | source_type_or_series_context | True | True |
| series_tau_bool | source_type_or_series_context | True | True |
| series_y_plus_inverted | source_type_or_series_context | True | True |
| series_steps_list | source_type_or_series_context | True | True |
| generated_utc_missing | bundle_timestamp | True | True |
| generated_utc_bool | bundle_timestamp | True | True |
| generated_utc_number | bundle_timestamp | True | True |
| generated_utc_bad_string | bundle_timestamp | True | True |
| generated_utc_naive | bundle_timestamp | True | True |
| generated_utc_future | bundle_timestamp | True | True |
| symlink_results | symlink_source | True | True |
| symlink_case | symlink_source | True | True |

X132 falsely accepted **15/16** new malformed-evidence mutations; the X136 strict reference rejected **16/16**.

## Severity-ranked findings

- **X136-F1 (high, blocking=True)**: Numeric C_T fields accept list/dict containers and Reynolds fields accept lists; malformed evidence can bypass scalar type checks while X21 still builds a report. Remediation: Require real JSON scalars for every numeric alias and C_T key; recurse into all containers.
- **X136-F2 (high, blocking=True)**: Time-series elements are not recursively validated, so string/boolean Reynolds, boolean tau, and inverted y+ bounds inside a series are accepted. Remediation: Validate every series element with the same numeric contract as top-level records.
- **X136-F3 (high, blocking=True)**: strict_validate_bundle removes generated_utc before comparison without validating it; missing, non-string, malformed, naive, and far-future timestamps are accepted. Remediation: Require a timezone-aware ISO timestamp before excluding it from deterministic content comparison.
- **X136-F4 (high, blocking=True)**: Source and anchor files may be symbolic links; the strict gate follows them and accepts evidence whose bytes are outside the repository tree. Remediation: Reject symbolic links in every path component of required and scanned evidence files.

## Checks not run and limits

- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.
- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.
- The clean control is synthetic and tests only the evidence contract; it is not physical evidence.
- Same-executor limitation: independent review remains pending.

## Disposition

**request_changes_to_X132_before_use_as_a_strict_evidence_gate**. Target gate pass: **False**; strict reference pass: **True**.
