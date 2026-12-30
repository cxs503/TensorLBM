# X152 — adversarial audit of X150 mixed-basis anchor comparison

## Scope and method

The audit pins X150 commit `ec1555786bf75a95545671999a3b15d2e8aac149`, independently recomputes the analytic bare-hull area, converts the frozen WSA-basis reference to analytic basis, and recomputes all four anchor errors. No solver or remote job is used.

## Reference basis

- Frozen WSA-basis reference: `0.0031420662705313055`.
- Analytic bare-hull area: `5.9915546911922384` m².
- Converted analytic-basis reference: `0.0031454462926544112`.
- Conversion factor `S_WSA/S_analytic`: `1.0010757322831814`.

## Results

| case | X150 anchor error (%) | correct analytic-basis error (%) | drift (percentage points) | corrected invariance rel. err. |
|---|---:|---:|---:|---:|
| L12_rest | 135687.765928207897 | 135541.851609481120 | +145.914318726776 | 2.147e-16 |
| L12_uniform | 136207.265292381373 | 136060.792731936061 | +146.472560445312 | 4.278e-16 |
| L20_rest | 72918.534798991648 | 72840.070810083722 | +78.463988907926 | 1.998e-16 |
| L20_uniform | 73771.864321789559 | 73692.483365177526 | +79.380956612033 | 0.000e+00 |

- Mixed-basis cases: **4/4**.
- Anchor-error drift range: **78.463988907926 to 146.472560445312 percentage points**.
- Maximum corrected invariance relative error: **4.278e-16**.
- Maximum tail-force relative error: **2.128e-16**.
- Strict validator: **16/16 mutations rejected**, **4/4 legal controls accepted**.

## Severity-ranked findings

### X152-F1 — major

X150 migrates simulated C_T to analytic area but leaves ct_ref on the frozen WSA basis, so ct_tail_anchor_rel_err_pct is a mixed-basis diagnostic.

Remediation: Convert the reference with C_T_ref_analytic = C_T_ref_WSA * S_WSA / S_analytic, store both basis labels, and recompute the anchor error only after the conversion.

### X152-F2 — major

A consistent basis conversion leaves the physical relative error unchanged, but X150 changes it by 78.46398890792625 to 146.4725604453124 percentage points.

Remediation: Add an anchor-error invariance regression test and exclude mixed-basis anchor fields from the error budget.

### X152-F3 — info

The force-invariance and C_T/C_D identity claims are reproduced; the defect is confined to reference-basis handling rather than the force migration algebra.

Remediation: Retain the force-invariance tests and add reference-basis tests.

## Error judgment

The force migration itself is reproduced within floating-point roundoff. The reference-basis defect is not a physical-accuracy result: it changes the diagnostic relative error by up to 146.472560 percentage points while a consistent conversion leaves the physical relative error invariant. Physical C_T error versus the experiment is not evaluated.

## Limitations and checks not run

- No flow-solver step or new force history was produced.
- Stationarity and the frozen three-part statistical gate were not assessed.
- No physical C_T error against the SUBOFF experiment was evaluated.
- No different-model or human review was performed.
- No concurrency, permissions, rollback, or resource-exhaustion test was performed.

## Disposition

**Request changes** to X150 reference-basis handling. Status: **待独立复核**.
