# X253 — X249 delegate-result contract audit

**Disposition: REQUEST_CHANGES；待独立复核。**

## 1. Case, contract, and reference qualification

X249 wraps the X154 provenance gate after enforcing an external UTC anchor. Its `_safe_result` coerces `ok` with `bool()`, `errors` by iteration, and `n_independent_checks` with `int()`. The reviewed contract requires an exact result object: boolean `ok`, list-of-string `errors`, non-negative integer check count, and consistent success/rejection semantics. The input is a predeclared malformed delegate result, not a physical SUBOFF run; no experimental C_T reference is used and the <3% physical-error question is not applicable.

## 2. Method and execution path

1. Bind the reviewed X249 source and evidence by SHA-256.
2. Inject 14 single-concept delegate-result mutations through X249's existing `x154_module` seam.
3. Record false accepts and crashes, then apply X253's non-coercing result contract to the same raw objects.
4. Check four legal controls and provide a one-command evidence replay.

## 3. Results

- X249 false accepts: **11/14**.
- X249 crashes: **3/14**.
- X253 rejections: **14/14**.
- Legal controls: X249 contract preserved **4/4**, X253 accepted **4/4**.
- Solver steps, remote jobs, GPU jobs, and node hours are all **0**.

| mutation | X249 | X253 |
|---|---|---|
| `ok_string_false` | false accept | reject |
| `ok_string_no` | false accept | reject |
| `ok_mapping` | false accept | reject |
| `ok_list` | false accept | reject |
| `ok_integer` | false accept | reject |
| `errors_string` | false accept | reject |
| `errors_mapping` | false accept | reject |
| `errors_none` | crash | reject |
| `errors_integer` | crash | reject |
| `n_checks_string` | false accept | reject |
| `n_checks_bool` | false accept | reject |
| `n_checks_negative` | false accept | reject |
| `n_checks_float` | false accept | reject |
| `n_checks_none` | crash | reject |

| legal control | X249 preserved | X253 accepted |
|---|---:|---:|
| `canonical_accept` | True | True |
| `canonical_reject` | True | True |
| `unicode_reject` | True | True |
| `zero_checks_reject` | True | True |

## 4. Severity-ranked findings

### F1 — HIGH: truthy non-boolean values become successful gates

String `false`/`no`, a mapping, a list, and integer `1` are all converted to `True` by X249. Five predeclared cases therefore false-accept a delegate result whose `ok` field is not a boolean.

### F2 — HIGH: malformed error and check-count fields fail open or crash

String/mapping `errors` are iterated while `ok=True` survives; `None`/integer `errors` crash. String/boolean/negative/float check counts are coerced and accepted; `None` crashes. Together these account for six false accepts and three crashes.

### F3 — MEDIUM: success/rejection consistency is not enforced

X249 does not require a successful result to have empty errors and at least one check, nor a rejection to carry a reason. X253 enforces these invariants without changing the predeclared physical threshold.

## 5. Error criterion and verification

The predeclared gate criterion is exact: X249 11/14 false accepts and 3/14 crashes; X253 14/14 rejections and 4/4 legal-control accepts. There is no experimental C_T baseline, so physical error <3% is **not_applicable**. Evidence-gate error is 11/14 false accepts before remediation and 0/14 in the strict proxy.

```bash
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x253_x249_delegate_result_audit.py --build docs/suboff_accuracy/X253_x249_delegate_result_audit.json
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x253_x249_delegate_result_audit.py --check
PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x253_test_x249_delegate_result_audit.py
```

## 6. Limitations, checks not run, and disposition

- Not run: production driver integration, full repository suite, solver steps, remote/GPU work, physical C_T, stationarity, grid convergence, and independent model review.
- The injected delegate isolates the wrapper contract; it does not claim that production X154 currently emits malformed results.
- Filesystem races, permissions, and resource exhaustion are outside this result-contract audit.
- Remediation: route X249 callers through the X253 strict proxy or port its exact type/consistency checks into X249. Integration remains pending independent verification.

**处置：REQUEST_CHANGES_TO_X249_RESULT_CONTRACT.**
