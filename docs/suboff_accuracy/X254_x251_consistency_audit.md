# X254 — residual audit of X251 ok/errors consistency

## 1 Case and contract

X251 requires an object result, Boolean `ok`, list-of-string `errors`, and a non-negative integer check count, but does not relate `ok` to `errors`. The required bidirectional contract is: `ok=true` implies empty `errors`; `ok=false` implies at least one error.

## 2 Method

Twelve preregistered variants are injected at the outer X240 or inner X154 boundary while the real X244 archive snapshot remains fixed. X251 and X254 are observed through the same final `validate_strict` path. Six legal controls cover real modules, valid success/failure results, zero checks, and allowed extra keys.

## 3 Results

- X251 final false accepts: **9/12**; crashes: **0/12**; correct final rejections: **3/12**.
- X251 type-only contract accepts: **12/12** inconsistent variants.
- X254 contract rejections: **12/12**; final rejections: **12/12**.
- X254 legal controls accepted by the result contract: **6/6**; expected final outcomes matched: **6/6**.
- Prediction mismatches: **1**; target gate pass: **False**; strict gate pass: **True**.

| id | layer | expected X251 final | X251 final | classification | X251 contract | X254 contract | X254 final | description |
|---|---|---|---|---|---|---|---|---|
| M01 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with one error |
| M02 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with empty-string error |
| M03 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with warning and zero checks |
| M04 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with two errors |
| M05 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with numeric-looking error |
| M06 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with whitespace error |
| M07 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with error and allowed extra key |
| M08 | x240 | false_accept | accept | false_accept | accept | reject | reject | outer ok=true with large check count and error |
| M09 | x154 | correct_reject | reject | correct_reject | accept | reject | reject | inner ok=true with one error |
| M10 | x154 | correct_reject | reject | correct_reject | accept | reject | reject | inner ok=true with empty-string error |
| M11 | x240 | correct_reject | reject | correct_reject | accept | reject | reject | outer ok=false with empty errors |
| M12 | x154 | correct_reject | accept | false_accept | accept | reject | reject | inner ok=false with empty errors |

## 4 Severity-ranked findings

- **X254-F1 high_blocking — X251 accepts ok=true with non-empty errors; X244 then discards the errors** Evidence: `M01, M02, M03, M04, M05, M06, M07, M08`. Remediation: Require errors to be empty whenever ok is true before X244 can truth-value the result.
- **X254-F2 high_blocking — X251 accepts ok=false with empty errors; X240 converts M12 into success** Evidence: `M11, M12`. Remediation: Require at least one error whenever ok is false before X240 can reduce the inner result to its error list.
- **X254-F3 medium — X251 does not enforce consistency at the inner X154 boundary** Evidence: `M09, M10`. Remediation: Apply the same bidirectional contract at both delegated module boundaries for defense in depth.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are 12/12 X254 contract and final rejections and 6/6 legal-control contract acceptances. The one per-case prediction mismatch is reported as a falsified prediction, not hidden.

## 6 Checks performed and not run

- Performed: source review; 12 consistency probes; six legal controls; strict proxy extension; deterministic evidence generation.
- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.

## 7 Independence and overstated claims

- Same-executor independence limitation remains; status is **待独立复核**.
- The findings concern the Python result boundary only. They do not establish that any archived datum was fabricated.
- No solver field cloud or physical comparison curve exists because no solver was executed.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x254_x251_consistency_audit.py --write
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x254_test_x251_consistency_audit.py
python3 tools/suboff_accuracy/x254_x251_consistency_audit.py --check
```

**REQUEST_CHANGES** to the X251 result contract before reuse as a production evidence gate. X254 strict extension and evidence: **pending independent review**.