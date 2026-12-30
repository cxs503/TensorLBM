# X261 — residual audit of the X254 exact result-container contract

## 1 Case and contract

X254 extends X251 with bidirectional `ok`/`errors` consistency, but inherits `isinstance(result, dict)` and `isinstance(errors, list)`. A subverted container can therefore return different values during contract checks and downstream consumption. The required boundary contract is exact built-in `dict` and `list` containers, or a one-time copy into those types before validation.

## 2 Method

Six preregistered variants are injected at the outer X240 or inner X154 boundary while the real X244 archive snapshot remains fixed. Three mechanisms are tested at both boundaries: a dict subclass masking `errors` during item access, a list subclass with a false truth value, and a dict subclass whose `get(errors)` changes after repeated contract reads. X254 and X261 are observed through the same final `validate_strict` path. Six legal controls cover real modules, valid success/failure results, zero checks, and allowed extra keys.

## 3 Results

- X254 contract acceptances: **6/6**; final false accepts: **3/6**; correct final rejections: **3/6**; crashes: **0/6**.
- X261 contract rejections: **6/6**; final rejections: **6/6**; crashes: **0/6**.
- X261 legal controls accepted by contract: **6/6**; expected final outcomes matched: **6/6**.
- Prediction mismatches: **3**; target gate pass: **False**; strict gate pass: **True**.

| id | layer | X254 contract | X254 final | classification | X261 contract | X261 final | description |
|---|---|---|---|---|---|---|---|
| M01 | x240 | accept | accept | accept | reject | reject | outer dict subclass masks errors during item access |
| M02 | x154 | accept | reject | reject | reject | reject | inner dict subclass masks errors during item access |
| M03 | x240 | accept | accept | accept | reject | reject | outer list subclass reports false while containing an error |
| M04 | x154 | accept | reject | reject | reject | reject | inner list subclass reports false while containing an error |
| M05 | x240 | accept | accept | accept | reject | reject | outer dict subclass changes get(errors) after contract reads |
| M06 | x154 | accept | reject | reject | reject | reject | inner dict subclass changes get(errors) after contract reads |

## 4 Severity-ranked findings

- **X261-F1 high_blocking — X254 final-false-accepts outer dict subclasses that mask non-empty errors during consistency reads** Evidence: `M01, M05`. Remediation: Require type(result) is dict before any consistency check or downstream consumption.
- **X261-F2 high_blocking — X254 final-false-accepts an outer list subclass that reports false while iteration yields real errors** Evidence: `M03`. Remediation: Require type(errors) is list before evaluating truthiness or iterating errors.
- **X261-F3 medium — Inner subclasses pass X254 consistency but X240 rejects them; repeated reads remain non-atomic** Evidence: `M02, M04, M06`. Remediation: Reject subclasses at the boundary or copy into exact built-in containers once and validate the copy.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The preregistered prediction of 6/6 X254 final false accepts was falsified: only the three outer-boundary cases false-accepted; the three inner-boundary cases were correctly rejected by X240 error propagation. X261 rejected 6/6 at contract and final levels and accepted 6/6 legal controls. The prediction mismatch is retained rather than hidden.

## 6 Checks performed and not run

- Performed: source review; six container-subclass probes; six legal controls; exact-container strict proxy; deterministic evidence generation.
- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.

## 7 Independence and overstated claims

- Same-executor independence limitation remains; status is **待独立复核**.
- The findings concern the Python result boundary only. They do not establish that any archived datum was fabricated or that production modules emit these subclasses.
- No solver field cloud or physical comparison curve exists because no solver was executed.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x261_x254_container_contract_audit.py --write
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x261_test_x254_container_contract_audit.py
python3 tools/suboff_accuracy/x261_x254_container_contract_audit.py --check
```

**REQUEST_CHANGES** to the X254 result-container contract before reuse as a production evidence gate. X261 strict extension and evidence: **pending independent review**.