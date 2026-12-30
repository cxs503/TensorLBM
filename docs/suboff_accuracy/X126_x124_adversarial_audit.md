# X126 — independent adversarial audit of X124

## Result

- Independent reconstruction: **28/28** run units, **633** field comparisons, maximum relative difference **1.371e-16**.
- X124 evidence false accepts: **11/14**; X126 strict rejections: **14/14**.
- Numeric contract defects: **8/10**; valid rejection controls: **2/2**.
- Current archived C_T evidence eligible: **0/28**.

## Method

The audit rebuilds streamwise-domain FTT, warmup, sample fraction, complete FTT blocks, and minimum extension steps from raw JSON and script constants. Extension arithmetic uses exact Decimal ceilings. Evidence mutations are applied only to temporary copies; the strict reference rejects duplicate keys, non-standard constants, boolean/integer type changes, verification inconsistencies, Markdown drift, and provenance drift.

## Severity-ranked findings

### X126-F1 — X124 evidence equality accepts boolean/integer type confusion

Severity: **high_blocking**.

Evidence: `{"mechanism": "Python equality treats True == 1 and False == 0", "mutations": ["M01", "M02", "M03", "M04", "M05"]}`

Remediation: Compare canonical typed JSON, not Python object equality.

### X126-F2 — X124 --check ignores the verification artifact

Severity: **high_blocking**.

Evidence: `{"mechanism": "check_evidence reads only the main JSON and Markdown", "mutations": ["M06", "M07", "M08", "M09", "M10"]}`

Remediation: Validate verification schema, summary, test counts, site-gate coverage, and recomputation flags.

### X126-F3 — X124 --check accepts duplicate JSON keys

Severity: **medium**.

Evidence: `{"mechanism": "json.loads keeps the last duplicate value", "mutations": ["M14"]}`

Remediation: Reject duplicate keys with object_pairs_hook before canonical comparison.

### X126-F4 — X124 extension planner undercounts protocol steps at finite boundaries

Severity: **high_blocking**.

Evidence: `{"mechanism": "fixed 1e-12 subtraction before ceil can violate warmup, block, or window constraints", "mutations": ["N01", "N02", "N03"]}`

Remediation: Use exact Decimal ceiling without a downward tolerance and assert all three constraints.

### X126-F5 — X124 extension planner leaks OverflowError for unbounded numeric inputs

Severity: **medium**.

Evidence: `{"mechanism": "unbounded int/float intermediates escape the ValueError contract", "mutations": ["N04", "N05", "N06", "N07", "N08"]}`

Remediation: Bound step counts and required work before arithmetic; raise typed ValueError.

## Evidence mutation matrix

| id | class | X124 accepted | X126 accepted | expected X124 |
|---|---|---:|---:|---:|
| M01 | bool_int_type_confusion | True | False | True |
| M02 | bool_int_type_confusion | True | False | True |
| M03 | bool_int_type_confusion | True | False | True |
| M04 | bool_int_type_confusion | True | False | True |
| M05 | bool_int_type_confusion | True | False | True |
| M06 | ignored_verification | True | False | True |
| M07 | ignored_verification | True | False | True |
| M08 | ignored_verification | True | False | True |
| M09 | ignored_verification | True | False | True |
| M10 | ignored_verification | True | False | True |
| M11 | markdown_tamper | False | False | False |
| M12 | numeric_tamper | False | False | False |
| M13 | provenance_tamper | False | False | False |
| M14 | duplicate_json_key | True | False | True |

## Numeric boundary matrix

| id | probe | X124 error | violations | X126 error | defect |
|---|---|---|---:|---|---:|
| N01 | FTT just above one step | none | 2 | none | True |
| N02 | FTT just above two steps | none | 2 | none | True |
| N03 | window fraction just above 0.2 | none | 1 | none | True |
| N04 | huge total step count | OverflowError | 0 | ValueError | True |
| N05 | finite FTT times finite warmup overflows | OverflowError | 0 | ValueError | True |
| N06 | huge block count | OverflowError | 0 | ValueError | True |
| N07 | huge integer FTT | OverflowError | 0 | ValueError | True |
| N08 | huge warmup step count | OverflowError | 0 | ValueError | True |
| N09 | boolean total step count control | ValueError | 0 | ValueError | False |
| N10 | string FTT control | ValueError | 0 | ValueError | False |

## Interpretation and limits

The current X124 conclusion that 0/28 archived runs are eligible is reproduced. The defects are latent for that snapshot but block reuse of X124 as an evidence gate or as a production extension planner. The X126 strict gate rejects all 14 predeclared evidence mutations and returns corrected Decimal plans or typed ValueError rejections for all 10 numeric probes.

No solver step, remote job, grid-convergence study, or experimental accuracy claim is made.

## Checks not run

- flow-solver execution
- remote compute
- AFF-1 experimental accuracy comparison
- future stationarity after extension
- independent human review

## Independence limitations

- The same executor performed the review; no second model or human repeated it.
- The X124 payload is the comparison target, but all 28 FTT/classification/extension rows are rebuilt from raw metadata.
- The frozen X59 statistical gate is not reimplemented; structural failure is sufficient for every current archived row.

## Disposition

**Request changes** to X124 before production use. Status: **待独立复核**.
