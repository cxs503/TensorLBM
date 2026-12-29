# X56 adversarial review

## Reviewed artifacts

- `tools/suboff_accuracy/x56_ittc_adversarial.py`
- `tools/suboff_accuracy/x56_test_ittc_adversarial.py`
- `docs/suboff_accuracy/X56_ittc_adversarial.json`
- `docs/suboff_accuracy/X56_ittc_adversarial.md`
- Existing X11 entry points: `x11_ittc_conversion.py` and `x11_ittc_form_factor.py`

## Independence and scope

This is an executor self-review, not an external independent review. The numerical reference is independently implemented with 80-digit `Decimal` arithmetic and does not call the X11 form-factor implementation for its reference values. The audit covers coefficient arithmetic, derivative checks, invalid-input behavior, and first-order covariance propagation. It does not run a flow solver or validate SUBOFF physics.

## Severity-ranked findings

### X56-F1 — high — legacy X11 conversion is fail-open for invalid inputs

The older `x11_ittc_conversion.py` entry point accepts **7/8** predeclared invalid cases:

- NaN Reynolds number returns NaN `C_T`.
- Positive-infinite Reynolds number returns zero `C_T`.
- `Re=1`, below the declared useful domain, returns a finite positive `C_T=0.02015625`.
- Zero, negative, NaN, and infinite form factors return zero, negative, NaN, and infinite `C_T`.

Evidence: `X56_ittc_adversarial.json` → `legacy_invalid_inputs`. The strict X56 API rejects **8/8** cases with `ValueError`.

Reproduction:

```bash
python3 -m pytest -q tools/suboff_accuracy/x56_test_ittc_adversarial.py -k legacy
```

Affected scope: callers of the older X11 function or CLI. The newer `x11_ittc_form_factor.py` already validates these inputs and is not affected by this specific finding.

### X56-F2 — medium — singularity uses the wrong exception contract

At `Re=100`, the older entry point raises `ZeroDivisionError` instead of `ValueError`. This is a rejection, but it is not the documented fail-closed contract and can bypass callers that only catch `ValueError`.

Evidence: `X56_ittc_adversarial.json` → `legacy_invalid_inputs.non_clean_rejection_names`.

### X56-N1 — non-blocking — covariance changes the uncertainty in the physically expected direction

At the main anchor with 1%/1% input standard uncertainties:

| Correlation | C_T standard uncertainty |
|---:|---:|
| -1 | 3.679810264779355e-05 |
| 0 | 3.187084001461757e-05 |
| +1 | 2.6026919295167203e-05 |

Because `dC_T/dRe` is negative while `dC_T/d(1+k)` is positive, positive correlation reduces the first-order variance. This is not a defect in X11's explicitly independent scenario; it is a useful extension and a guard against assuming that positive correlation always increases uncertainty.

## Checks performed

- Main-anchor `C_F`, `C_T`, and derivative versus 80-digit Decimal reference: maximum relative error **1.4612181582038087e-16**.
- Thirteen Reynolds points from 1e3 through 1e9: maximum Decimal `C_F` error **1.4762437244786795e-16**, maximum Decimal derivative error **1.9911192471994828e-16**, maximum Richardson relative error **4.8035588780543416e-11**.
- Legacy invalid inputs: **7/8** accepted; strict X56 gate: **8/8** rejected.
- Covariance at rho=-1/0/+1: maximum relative error **1.2907544237024865e-16** versus explicit Decimal variance.
- Explicit pytest suite: **94 passed, 1 third-party deprecation warning**.
- Deterministic evidence `--check`: JSON and Markdown both reproduced; overall audit PASS.
- Strict site-information scan: `[]` for all four numerical artifacts; this review is scanned separately before commit.
- Full SUBOFF regression: **465 passed, 2 failed, 21 subtests passed**. Both failures are pre-existing X52 hard-coded candidate-count assertions: the rebased parent commit already has 368 candidates versus the expected 316. X56 adds one legitimate AFF-1 reference candidate, giving 369; no existing test was modified.

## Checks not run

- Primary-source re-transcription of the experimental reference.
- CFD solver execution, stationarity analysis, grid convergence, and wall-model validation.
- Remote compute or GPU execution.
- External independent review.

## Overstated-claim guard

The X56 PASS means the audit gates passed. It does not mean the legacy X11 API is safe, and it does not mean a SUBOFF CFD result is within 3%. The main-anchor **0.023835227624523583%** error is algebraic agreement between the ITTC line, form factor, and frozen reference only.

## Disposition and remediation

**Approve X56 with notes; request changes to the legacy X11 entry point before general reuse.** Recommended remediation is either to deprecate `x11_ittc_conversion.py` in favor of the strict API or to add the same finite/domain checks and `ValueError` contract. No existing file was modified in this task because the SUBOFF lane rules restrict changes to new X56 artifacts.
