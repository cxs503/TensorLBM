# X123 — independent adversarial audit of X118

## 1. Case and contract

Reviewed X118 commit `d0a9a6f404e0ceb54382b791ee5d40091c55be14` (parent `433f7fef32bbf6a6c86d2321fbbb3edf9f443295`). The target claims a strict dynamic-pressure repair and a `--check` mode that replays all quantitative evidence. The frozen coefficient is `C_T = fx / (0.5*rho0*u_in^2*S_lu2)`; only total force is in scope.

## 2. Method

- Materialized the exact 11-file target snapshot and replayed the 24-case API matrix and 18 invalid cases.
- Recomputed ordinary coefficients independently with 100-digit Decimal algebra and a high-precision pi.
- Applied 12 predeclared evidence mutations and compared X118 validation with a strict reference validator.
- Probed four finite-number boundaries: denominator overflow, denominator underflow, huge integer conversion, and dynamic-pressure intermediate underflow.
- No solver step, remote job, GPU job, or physical accuracy claim was made.

## 3. Results

- API replay: **24/24**; maximum Decimal relative error **2.386e-16**.
- Original invalid inputs: **18/18 rejected**.
- X118 false accepts: **12/12**; strict reference rejections: **12/12**.
- Finite-number defects: **4/4**; reference handled: **4/4**.

| mutation | X118 accepted | strict rejected |
|---|---:|---:|
| api_correct_ct_analytical | True | True |
| api_passed_flag | True | True |
| api_summary_max_error | True | True |
| micro_ct_pidl_series | True | True |
| micro_force_step | True | True |
| micro_force_fy | True | True |
| micro_file_tail_mean | True | True |
| micro_normalization_fx | True | True |
| micro_summary_tail_error | True | True |
| micro_config_re | True | True |
| invalid_error_type | True | True |
| markdown_append | True | True |

| numeric edge | X118 behavior | reference behavior | defect |
|---|---|---|---:|
| denominator_overflow_returns_zero | accepted C_T=0.000000e+00 | C_T=3.166914e-200 | True |
| denominator_underflow_untyped | ZeroDivisionError | C_T=3.166914e+200 | True |
| huge_integer_untyped_overflow | OverflowError | ValueError | True |
| dynamic_pressure_intermediate_underflow | ValueError | C_T=8.012381e-04 | True |

## 4. Severity-ranked findings

1. **High / blocking — evidence validator is fail-open.** X118 accepts all 12 predeclared mutations, including changes to reported coefficients, the piDL series, force-history metadata, tail means, configuration, and Markdown. The strict reference rejects 12/12.
2. **High / blocking — denominator overflow silently returns zero.** With finite positive inputs, X118 returns `C_T=0` although the Decimal reference is nonzero and representable.
3. **Medium — denominator underflow escapes as `ZeroDivisionError`.** The public strict API does not convert this numerical failure to a typed validation error.
4. **Medium — huge integers escape as `OverflowError`.** This violates the advertised typed invalid-input contract.
5. **Medium — dynamic-pressure intermediate underflow falsely rejects a representable result.** Evaluation order matters; the Decimal reference computes the nonzero coefficient.

## 5. Error judgment and limitations

The ordinary 24-case normalization identity passes at `<=1e-12`; this audit does **not** dispute the core formula. The blocking issue is the claim that `--check` validates the full evidence bundle. Physical error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.

Independence limitation: the audit was designed and executed by one agent. Source hashes bind the exact reviewed snapshot but do not replace external review.

## 6. Disposition and reproduction

**Request changes to X118 before integration.** Bind every reported field to recomputation or to an immutable snapshot hash, validate Markdown, and use overflow/underflow-safe arithmetic with typed errors.

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --check
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x123_test_x118_adversarial_audit.py
```

Status: **pending independent review**.
