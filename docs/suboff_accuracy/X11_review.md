# X11 adversarial review

## Review identity and independence

- Reviewed base commit: `f925a55ee` (`agent/m35987` parent before this change).
- Reviewed artifacts and SHA-256:
  - `tools/suboff_accuracy/x11_ittc_form_factor.py`: `eac06b59c99fff116e3ff0c0ff150273985100501e85744cd89dced7274b51e7`
  - `tools/suboff_accuracy/x11_test_ittc_form_factor.py`: `010d57a9588d1cdff1cba75b507f8dc23662d84d6ad9a1a9ebe4e998c14e2202`
  - `docs/suboff_accuracy/X11_ittc_form_factor_result.json`: `090874bb49a154f270c6cbc00a0ce540d515d83485bd487ff69be0799965df4c`
  - `docs/suboff_accuracy/X11_ittc_form_factor.md`: `3155fddec1d6865c11c6dcdb0eb088d0b569c5af836f98080e9617bcfc26f65c`
- Independence limitation: this is an adversarial self-review by the implementer. No second reviewer or different model has reproduced the work. The review therefore cannot be treated as independent approval.

## Scope and checks performed

- Reconstructed the execution path from CLI arguments through evidence loading, formula evaluation, uncertainty propagation, comparison, and JSON/Markdown serialization.
- Checked the formula against the existing benchmark implementation at six Reynolds numbers from 1e5 through 1e9.
- Checked the main anchor against a 60-digit `Decimal` recomputation.
- Checked analytic derivatives against Richardson-extrapolated central finite differences at four Reynolds numbers.
- Checked propagated uncertainty against an independent finite-difference gradient and against 60-digit `Decimal` arithmetic.
- Exercised zero uncertainty, linear scaling, form-factor linearity, monotonicity, invalid Reynolds numbers, non-finite values, non-positive form factors, and negative standard deviations.
- Ran the CLI in a temporary directory and parsed both output files.
- Ran strict site-information scans on all four implementation/evidence files; every scan returned `[]`.
- Ran `python3 tools/suboff_accuracy/x11_test_ittc_form_factor.py -v`: 12 tests passed, 0 failed, 0 skipped.

## Severity-ranked findings

### Blocking correctness or security findings

None found in the exercised path.

### Non-blocking findings

1. **Medium — uncertainty scope is deliberately narrow.** The implementation assumes independent Re and `(1+k)` inputs and first-order propagation. It omits input correlation, model-form error, and uncertainty in the experimental reference. Evidence: `propagate_total_uncertainty` docstring and `interpretation_limits` in the result JSON. Remediation: keep the limitation visible; add covariance or model-form terms only when defensible inputs exist.
2. **Medium — reference provenance remains second-hand.** The tool loads the frozen reference from existing repository evidence but does not re-transcribe or verify the primary report. Evidence: `load_main_anchor` and the result JSON provenance fields. Remediation: independent primary-source adjudication before using the reference as a physical validation gate.
3. **Low — schema coupling to existing evidence.** The loader intentionally depends on the current `case.json`, `verdict.json`, and `SP0_analysis.json` schemas. Evidence: direct key access in `load_main_anchor`. Remediation: if those schemas change, update the loader and its source-loading test together; do not silently substitute constants.
4. **Low — self-review is not independent.** Evidence: this report's independence limitation. Remediation: request a separate reviewer to rerun the 12 tests and inspect the evidence-loading path.

## Checks not run

- Primary-source re-transcription of the experimental reference.
- CFD solver execution, stationarity analysis, or flow-through-time measurement.
- Independent external review.
- Correlation-aware or higher-order uncertainty propagation.

## Overstated-claim assessment

The implementation explicitly sets `physical_validation=false`, `cfd_validation=false`, and `status=algebraic_consistency_only`. The Markdown report states that the <3% pass applies only to coefficient conversion. No overstated CFD claim was found. The main residual risk is downstream users quoting the numerical pass without the limitation.

## Disposition

**Approve with notes** for coefficient-conversion and uncertainty-propagation use. The arithmetic is reproducible and the tests assert invariants rather than merely executing code. Physical validation and independent review remain pending.
