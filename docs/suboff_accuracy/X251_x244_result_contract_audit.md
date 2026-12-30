# X251 — adversarial audit of the X244 gate-result type contract

## 1 Case and contract

X244 wraps X240 and X154 but converts `ok` with `bool()`, converts `n_independent_checks` with `int()`, and iterates `errors` without a type check. The required contract is: object result, Boolean `ok`, list-of-string `errors`, and non-negative integer `n_independent_checks`.

## 2 Method

Fourteen preregistered variants inject malformed results at the X240 or X154 boundary while the real archive snapshot stays fixed. Each variant is observed through X244 and through X251's strict delegating proxy. Four legal controls use real modules or valid result objects.

## 3 Results

- X244 false accepts: **8/14**; crashes: **4/14**; correct rejections: **2/14**.
- X251 strict rejections: **14/14**; legal controls accepted: **4/4**.
- Prediction match: **False**; target gate pass: **False**; strict gate pass: **True**.

| id | layer | expected | X244 status | classification | X251 status | description |
|---|---|---|---|---|---|---|
| M01 | x240 | false_accept | accept | false_accept | reject | ok is the string false |
| M02 | x240 | false_accept | accept | false_accept | reject | ok is a non-empty mapping |
| M03 | x240 | false_accept | accept | false_accept | reject | ok is integer one |
| M04 | x240 | correct_reject | reject | correct_reject | reject | ok is integer zero |
| M05 | x240 | crash | crash | crash | reject | check count is a non-integer string |
| M06 | x240 | crash | crash | crash | reject | check count is null |
| M07 | x240 | crash | crash | crash | reject | errors is null |
| M08 | x240 | crash | crash | crash | reject | errors is an integer |
| M09 | x240 | correct_reject | accept | false_accept | reject | errors is a string |
| M10 | x240 | correct_reject | reject | correct_reject | reject | result is a list |
| M11 | x154 | false_accept | accept | false_accept | reject | X154 ok is the string false |
| M12 | x154 | false_accept | accept | false_accept | reject | X154 ok is a non-empty mapping |
| M13 | x154 | false_accept | accept | false_accept | reject | X154 check count is a non-integer string |
| M14 | x154 | false_accept | accept | false_accept | reject | X154 check count is null |

## 4 Severity-ranked findings

- **X251-F1 high_blocking — X244 truth-values non-boolean ok results and false-accepts rejected semantics** Evidence: `M01, M02, M03, M11, M12`. Remediation: Require type(ok) is bool before evaluating the core gate result.
- **X251-F2 high_blocking — X244 crashes on malformed check-count and errors fields instead of returning fail-closed** Evidence: `M05, M06, M07, M08`. Remediation: Validate result types before int conversion or iteration and return a structured rejection.
- **X251-F3 medium — X240 normalizes malformed X154 check counts to zero, allowing a second false-accept path** Evidence: `M13, M14`. Remediation: Enforce the same result contract at both the X240 and X154 module boundaries.
- **X251-F4 medium — X244 ignores a non-empty errors field when ok is true, adding a string-error false accept** Evidence: `M04, M09, M10`. Remediation: Validate errors as a list of strings and reject any non-empty error list even when ok is true.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact preregistered counts, 14/14 strict rejections, and 4/4 legal-control acceptances.

## 6 Checks performed and not run

- Performed: source review; 14 malformed-result probes; four legal controls; strict proxy implementation; deterministic evidence generation.
- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.

## 7 Independence and overstated claims

- Same-executor independence limitation remains; status is **待独立复核**.
- The findings concern the Python result boundary only. They do not establish that any archived datum was fabricated.
- No solver field cloud or physical comparison curve exists because no solver was executed.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x251_x244_result_contract_audit.py --write
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x251_test_x244_result_contract_audit.py
python3 tools/suboff_accuracy/x251_x244_result_contract_audit.py --check
```

**REQUEST_CHANGES** to the X244 result contract before reuse as a production evidence gate. X251 strict proxy and evidence: **pending independent review**.