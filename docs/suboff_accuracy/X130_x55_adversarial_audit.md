# X130 — independent adversarial audit of X55

## Scope and independence

Reviewed X55 commit `b6b3c7c8999f` and its eight input artifacts. The executor independently replayed the area/coefficient rows, built a clean control, applied twelve predeclared mutations, and probed eight numeric/type boundaries. No solver step or remote job was used. A second model or external reviewer has not repeated this audit.

## Baseline reproduction

| metric | value |
|---|---:|
| input hashes reproduced | 8/8 |
| area/coefficient rows reproduced | 8/8 |
| maximum row relative error | 2.082e-16 |
| committed X55 evidence matches fresh replay | True |
| clean synthetic control passes strict gate | True |

## Predeclared evidence mutations

| mutation | X55 accepted | strict rejected |
|---|---:|---:|
| duplicate_x48_case_name | True | True |
| benchmark_hull_type_full | True | True |
| benchmark_reference_convention_wsa | True | True |
| benchmark_meta_wsa_changed | True | True |
| x01_area_changed | True | True |
| x48_identity_broken | True | True |
| x48_pidl_coherent_scale | True | True |
| benchmark_resolution_and_area_scaled | True | True |
| bool_wsa | True | True |
| string_x48_area | True | True |
| duplicate_json_key | True | True |
| saved_evidence_bool_int_alias | True | True |

X55 falsely accepted **12/12** mutations; the strict reference rejected **12/12**.

## Numeric and type boundaries

| probe | X55 defect | reference handled |
|---|---:|---:|
| bool_positive_float | True | True |
| numeric_string_positive_float | True | True |
| huge_integer_untyped_overflow | True | True |
| convert_ct_overflow | True | True |
| convert_ct_underflow | True | True |
| area_conventions_overflow | True | True |
| integrate_nonfinite_intermediate | True | True |
| zero_case_length | True | True |

Confirmed **8/8** numeric/type defects; the reference handled **8/8** with typed failures.

## Severity-ranked findings

- **X130-F1 (high, blocking=True)**: X55 gate_pass ignores invariant hypothesis checks; a 1% X01 area corruption or a broken C_T/C_D identity still passes while diagnostic WSA observations are mixed into the same list. Remediation: Separate diagnostic observations from invariants and fail the gate on every failed invariant or compliance check.
- **X130-F2 (high, blocking=True)**: The gate does not bind hull configuration, run identity, resolution, reference-area convention, or frozen WSA metadata. Remediation: Validate exact case/run identities and all provenance metadata against the frozen case before accepting area evidence.
- **X130-F3 (high, blocking=True)**: Standard json parsing and Python equality admit duplicate keys, numeric strings, booleans, and bool/int aliases in saved evidence. Remediation: Use duplicate-key-rejecting JSON parsing and type-sensitive recursive evidence comparison.
- **X130-F4 (medium, blocking=True)**: Coefficient conversion and area integration silently return inf, zero, or NaN at finite float boundaries. Remediation: Use overflow/underflow-safe arithmetic and reject non-finite or unrepresentable results with typed errors.
- **X130-F5 (medium, blocking=True)**: Numeric validation coerces booleans and strings, leaks OverflowError for huge integers, and accepts a zero hull length. Remediation: Require real JSON numbers, reject booleans, convert huge integers to typed ValueError, and enforce positive finite lengths.
- **X130-F6 (medium, blocking=True)**: The piDL area is not geometry-bound; coherently scaling it with C_T preserves the identity and passes the gate. Remediation: Recompute piDL area from the frozen radius ratio and case length instead of trusting the recorded value.

## Checks not run and limits

- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.
- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.
- The independent area integration shares the production radius profile; it independently reconstructs the quadrature and coefficient algebra only.
- Same-executor limitation: independent review remains pending.

## Disposition

**request_changes_to_X55_before_use_as_a_strict_evidence_gate**. Target gate pass: **False**; strict reference pass: **True**.
