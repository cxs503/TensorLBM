# X11 — ITTC-1957 / (1+k) conversion and uncertainty audit

## 1. Case and frozen criteria

The object is the bare-hull AFF-1 coefficient conversion at the frozen main anchor. No flow solver is executed. The reference values are loaded from existing repository evidence.

| Item | Value | Source |
|---|---:|---|
| Re, frozen | 11647000 | rounded from the A1 case reconstruction |
| Re, exact case reconstruction | 11647265.0912 | `case.json` conventions and A1 speed |
| (1+k) | 1.075 | frozen conversion input |
| C_T reference, frozen | 0.003142 | `SP0_analysis.json` |
| C_T reference, case basis | 0.00314206627053 | `verdict.json` S0-A1 |

## 2. Method and predeclared analysis

The decision is whether a reusable conversion tool reproduces the frozen friction/form-factor arithmetic and propagates declared input uncertainty without overstating physical validation.

- Baseline/control: the existing `benchmarks/LBM-SUBOFF-BENCH/run.py::ittc57_cf` implementation and a 60-digit `Decimal` recomputation.
- Hypothesis: `C_T=(1+k)C_F` agrees with the frozen reference within 0.03%, and analytic derivatives agree with both an independent Richardson-extrapolated finite difference and a 60-digit `Decimal` recomputation within 1e-10 relative error.
- Metrics: `C_F`, `C_T`, signed/absolute reference error, implied `(1+k)`, analytic derivatives, and propagated standard uncertainty.
- Thresholds: strict algebraic error <=0.03%; derivative and uncertainty cross-check relative error <=1e-10; invalid or non-finite inputs must raise `ValueError`.
- Variables/confounders: Re and `(1+k)` are the only varied inputs; coefficient basis is held fixed; no force/area conversion is mixed into the calculation.
- Repetitions: deterministic arithmetic is evaluated at several Re values and against the existing implementation; no stochastic repetition is needed.
- Environment and safety: Python standard library only; no solver, remote job, GPU, or destructive operation.
- Analysis: compare point estimates to both frozen and case-basis references; propagate independent one-sigma inputs with first-order derivatives and a normal 95% interval.

## 3. Results

| Quantity | Value |
|---|---:|
| C_F | 0.002922094043858639 |
| C_T | 0.003141251097148037 |
| Implied (1+k), frozen reference | 1.075256289784217 |
| Implied (1+k), case reference | 1.075278968907582 |
| dC_F/dRe | -4.30141042513247e-11 |
| dC_T/dRe | -4.624016207017405e-11 |
| dC_T/d(1+k) | 0.002922094043858639 |

## 4. Uncertainty scenario

The supplied standard uncertainties are sigma_Re=116470 and sigma_(1+k)=0.01075. They are explicit input assumptions, not measured experimental uncertainties.

| Quantity | Value |
|---|---:|
| C_T standard uncertainty | 3.187084001461757e-05 |
| Relative standard uncertainty (%) | 1.01459065286 |
| 95% half-width | 6.246569858568845e-05 |
| 95% interval | [0.003078785398562349, 0.003203716795733726] |

## 5. Error judgment

Against the frozen reference, signed error=-0.0238352276245% and absolute error=0.0238352276245%. Strict <3%: **PASS**; 5% gate: **PASS**.

Against the case-basis reference, signed error=-0.025943863467% and absolute error=0.025943863467%. Strict <3%: **PASS**; 5% gate: **PASS**.

These passes apply only to the coefficient conversion. They do not mean that a SUBOFF CFD result is within 3%.

## 6. Adversarial review and limitations

- Independence limitation: this is a self-review by the implementer; no second reviewer or independent model has repeated it.
- Blocking findings: none in the exercised arithmetic path; invalid Re, non-finite values, non-positive form factors, and negative standard deviations are rejected. The main-anchor value, derivative, and uncertainty also match a 60-digit `Decimal` recomputation.
- Non-blocking findings: first-order uncertainty omits input correlation and model-form error; the reference remains an in-repository transcription; the 95% interval is a normal approximation.
- Checks not run: primary-source re-transcription, CFD solver execution, stationarity analysis, and independent external review.
- Overstated-claim guard: the output status is `algebraic_consistency_only`; `physical_validation` and `cfd_validation` are false.
- Disposition: approve with notes for coefficient-conversion use; pending independent review.

No field plot is included because this task produces no flow field. The relevant comparison is the numerical coefficient table above.

## 7. Reproduction

```bash
python3 tools/suboff_accuracy/x11_ittc_form_factor.py \
  --output docs/suboff_accuracy/X11_ittc_form_factor_result.json \
  --markdown docs/suboff_accuracy/X11_ittc_form_factor.md \
  --re-std 116470 --one-plus-k-std 0.01075
python3 tools/suboff_accuracy/x11_test_ittc_form_factor.py -v
```
