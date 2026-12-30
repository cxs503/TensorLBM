# X132 — independent adversarial audit of X21

## Scope and independence

Reviewed X21 commit `623ef73ba9b1`, its tool, and its archived evidence. The executor independently reconstructed all 94 rows from JSON pointers, replayed the target-commit snapshot, applied sixteen predeclared source mutations, and probed eleven numeric/type boundaries. No solver step or remote job was used. A second model or external reviewer has not repeated this audit.

## Baseline reproduction

| metric | value |
|---|---:|
| source files hashed | 89/89 |
| rows independently reconstructed | 94/94 |
| maximum row relative error | 3.687e-15 |
| committed evidence matches fresh replay | True |
| target-commit snapshot rows match | True |
| clean synthetic control passes strict gate | True |

The target snapshot contains 91 archived files: 89 scanned sources plus the case and normalization inputs. The current `results.json` differs from the target snapshot, but the extracted 94 rows and all predictions remain identical.

## Predeclared evidence mutations

| mutation | X21 accepted | strict rejected |
|---|---:|---:|
| duplicate_ct_key | True | True |
| bool_ct | True | True |
| string_ct | True | True |
| nan_ct | True | True |
| inf_ct | True | True |
| bool_re | True | True |
| string_re | True | True |
| nan_collision_nu | True | True |
| string_tau | True | True |
| bool_y_plus_bound | True | True |
| series_nan | True | True |
| series_sum_overflow | True | True |
| duplicate_re_key | True | True |
| underflow_ct | True | True |
| inverted_y_plus_bounds | True | True |
| nonfinite_y_plus_mean | True | True |

X21 silently accepted **16/16** malformed sources; the strict reference rejected **16/16**.

## Numeric and type boundaries

| probe | X21 defect | reference handled |
|---|---:|---:|
| bool_positive_float | True | True |
| numeric_string_positive_float | True | True |
| huge_integer_untyped_overflow | True | True |
| ratio_to_line_overflow | True | True |
| quantization_levels_overflow | True | True |
| relative_quantization_error_overflow | True | True |
| derive_ladder_overflow | True | True |
| derive_lattice_re_overflow | True | True |
| derive_tau_consistency_nonfinite | True | True |
| series_mean_overflow | True | True |
| optional_positive_huge_int | True | True |

Confirmed **11/11** numeric/type defects; the reference handled **11/11** with typed failures.

## Severity-ranked findings

- **X132-F1 (high, blocking=True)**: Duplicate JSON keys in source evidence are silently accepted, so the effective Reynolds number or C_T depends on parser last-key-wins behavior. Remediation: Parse evidence with duplicate-key rejection and bind each row to a canonical source hash.
- **X132-F2 (high, blocking=True)**: Non-finite constants and float underflow are accepted; invalid coefficients can be classified as no_positive_ct instead of causing a typed evidence failure. Remediation: Reject NaN/Infinity and unrepresentable float literals during JSON parsing.
- **X132-F3 (high, blocking=True)**: Booleans and numeric strings in coefficient or Reynolds context are ignored or coerced, allowing malformed records to disappear or become context-free. Remediation: Require real JSON numbers for numeric evidence fields and reject booleans explicitly.
- **X132-F4 (high, blocking=True)**: Series aggregation uses naive summation and accepts non-finite samples, producing NaN or infinite means that are still emitted as audit rows. Remediation: Validate every sample and use overflow-checked summation before computing a mean.
- **X132-F5 (medium, blocking=True)**: Derived Reynolds, quantization, and viscosity arithmetic can overflow to non-finite values without a typed error. Remediation: Check every intermediate and final derived value for finiteness and representability.
- **X132-F6 (medium, blocking=True)**: The X21 evidence bundle has no source-hash manifest or fail-closed validator; a saved report cannot be authenticated against the exact input snapshot by itself. Remediation: Store source hashes and re-derive the complete report before accepting archived evidence.

## Checks not run and limits

- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.
- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.
- The independent replay shares the frozen ITTC/form-factor convention but reconstructs pointers, series means, derived arithmetic, verdicts, and predictions without calling X21 derivation helpers.
- Same-executor limitation: independent review remains pending.

## Disposition

**request_changes_to_X21_before_use_as_a_strict_evidence_gate**. Target gate pass: **False**; strict reference pass: **True**.
