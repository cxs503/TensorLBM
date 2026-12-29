# X97 - adversarial audit of the X92 stationarity contract

## Scope and method

Reviewed commit: `291bd867a6a99fcf33fa56c7473a3824c5471b1d`. Run id: `x97_local_contract_audit_v1`.

X97 independently exercises X92 through three predeclared failure modes: non-positive C_T evidence, legal real object/Fraction inputs, and duplicate-key JSON evidence. It supplies a read-only strict reference gate that requires finite strictly positive real samples, normalizes accepted real inputs to float64, and loads evidence with duplicate-key and non-finite-constant rejection. No solver step or remote compute is used.

## Severity-ranked findings

### X97-F1 - high: X92 reports non-positive C_T series as stationary

Likelihood: high when zero or negative force signals reach the gate. Affected scope: any C_T series accepted by X92 without a positivity check.

X92 returned stationary=true for 4/4 predeclared zero/negative cases; X97 rejected 4/4.

Remediation: Require every finite C_T sample to be strictly positive before statistical assessment.

### X97-F2 - medium: X92 falsely rejects valid real object and Fraction inputs

Likelihood: medium for object-array or exact-rational ingestion paths. Affected scope: legal real sequences whose container dtype is object or whose elements are Fraction.

X92 rejected 5/5 legal real inputs that match the positive float control; X97 accepted and matched 5/5.

Remediation: Validate original element types, then normalize accepted real values to float64 before dtype-specific checks.

### X97-F3 - medium: X92 evidence check accepts duplicate JSON keys

Likelihood: medium when evidence is parsed by duplicate-key-permitting consumers. Affected scope: X92 JSON evidence integrity and downstream first-key/last-key semantics.

X92 check_evidence accepted 3/3 duplicate-key mutations; the strict loader rejected 3/3.

Remediation: Use an object_pairs_hook that rejects duplicate keys and reject non-finite JSON constants.

## Non-positive C_T counterexamples

| case | X92 | X97 | X92 false pass | X97 rejected |
|---|---|---|---:|---:|
| zero_constant | stationary | rejected:StationarityContractError | True | True |
| negative_constant | stationary | rejected:StationarityContractError | True | True |
| zero_post_warmup | stationary | rejected:StationarityContractError | True | True |
| negative_post_warmup | stationary | rejected:StationarityContractError | True | True |

## Legal real-input compatibility

| input | X92 | X97 | float-control match |
|---|---|---|---:|
| object_float | rejected:StationarityContractError | stationary | True |
| object_numpy_float | rejected:StationarityContractError | stationary | True |
| object_fraction | rejected:StationarityContractError | stationary | True |
| fraction_list | rejected:StationarityContractError | stationary | True |
| fraction_tuple | rejected:StationarityContractError | stationary | True |

## Duplicate-key evidence mutations

| mutation | first-key value | X92 check | strict loader rejected |
|---|---|---:|---:|
| duplicate_top_level_schema | `attacker-first` | True | True |
| duplicate_top_level_summary | `{'n_baseline_cases': 999}` | True | True |
| duplicate_nested_summary_counter | `1` | True | True |

## Regression and fail-closed checks

- X97 invalid-call rejections: **33/33**; crashes: **0**.
- X92/X97 baseline classification agreements: **13/13**; expected matches: **13/13**.
- X92/X97 archived effective-classification agreements: **4/4**; X97/X46 agreements: **4/4**; X97 physical-input rejections: **4/4**.
- All predeclared acceptance gates pass: **True**.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x97_stationarity_contract_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x97_test_stationarity_contract_audit.py
```

## Interpretation and limits

- No flow-solver step, physical C_T accuracy, grid-convergence, or experimental comparison is claimed.
- The positivity requirement is a physical-domain contract for total drag coefficient evidence; the frozen statistical protocol does not itself state the sign check.
- X97 reuses X92 for unchanged block-count, split-half, confidence-interval, and full-window-trend logic; the audit isolates the three new contract defects.
- A numeric ndarray already coerced by its caller cannot reveal whether a boolean was present before coercion; X97 closes the original-sequence and object-array paths.
- All four archived series contain non-positive samples and are rejected by X97; their 4/4 agreement is fail-closed eligibility (effective stationary=false), not a claim that invalid physical evidence was statistically reproduced.
- Same-agent implementation and execution; independent review remains pending.

Disposition: **request_changes_to_x92_before_production_use; x97_pending_independent_review**.
