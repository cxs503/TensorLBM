# X204 — adversarial scientific-claim audit of X184

## 1. Case and contract

The target is the X184 four-point stair-step estimator at L=12/20/30/40. The reviewed claim is that its fitted `ct_smooth` and `L_for_2pct` estimate a smooth-geometry asymptote and a sub-2% stair-step error. The frozen target commit is `41374212886700eebb3110ecbaf7b117be8fde30`.

## 2. Method

The audit independently replays the log-log fit, derives the model limit algebraically, fits `C_T=C_INF+A*L^-p` with non-negative `C_INF` and `A`, performs leave-one-out refits, and runs eight known-parameter synthetic controls. No solver steps or remote jobs are used.

## 3. Results

| quantity | value |
|---|---:|
| old p | 1.24246229171 |
| old R2 | 0.986516461955 |
| old limit at L→∞ | 0 |
| old ct_smooth = C_T(1) relative identity error | 0.000e+00 |
| old L_for_2pct | 0.984188129281 |
| min observed L / old L_for_2pct | 12.1927908323 |
| corrected C_INF | 0.173197753036 |
| corrected A | 116.982416876 |
| corrected p | 1.87590316004 |
| corrected L_for_2pct | 259.455548678 |
| leave-one-out L_for_2pct min | 126.275141331 |
| leave-one-out L_for_2pct max | 358.398419752 |
| leave-one-out spread ratio | 2.83823416054 |
| synthetic controls recovered | 8/8 |

### Leave-one-out diagnostic

| omitted L | C_INF | A | p | L_for_2pct |
|---:|---:|---:|---:|---:|
| 12 | 0.221991235043 | 521.107021941 | 2.41256270216 | 126.275141331 |
| 20 | 0.206864816204 | 194.525392154 | 2.09314667985 | 170.675118851 |
| 30 | 0.177654248375 | 115.676112047 | 1.87315496103 | 256.513915501 |
| 40 | 0.139332858221 | 92.7092872221 | 1.77031778055 | 358.398419752 |

## 4. Figure

The progress report embeds a comparison curve of the archived points, the old pure-power model, and the non-zero-asymptote model. No field cloud is produced because this is a static inference audit with no solver field output.

## 5. Findings and limitations

- **HIGH X204-F1** — The implemented model is C_T=exp(a)L^-p, so its limit at infinite L is zero and exp(a)=C_T(1).
- **HIGH X204-F2** — For every p>0, (1.02)^(-1/p)<1.02, while the smallest observed L is 12; the extrapolation factor is greater than 12.
- **HIGH X204-F3** — No independent smooth geometry or stationarity triple is present; the non-zero-asymptote fit is model-dependent and leave-one-out L_for_2pct spans more than 2x.

All archived C_T values are transient diagnostics. The corrected fit is model-dependent and is not an engineering acceptance result.

- No solver was rerun; the audit replays the archived four C_T values only.
- The archived runs are not stationary and have no independent smooth-geometry reference.
- The corrected three-parameter fit has four observations and is a diagnostic, not an identified engineering error law.
- The archived numerical values were inspected during task selection; blind status is limited to the predeclared synthetic controls.
- Different-model independent review and main-anchor accuracy evaluation were not performed.

## 6. Error judgment and disposition

The old-fit identity replay maximum relative error is 3.117e-14. This checks arithmetic identity only. Physical C_T error against the experimental anchor and the question whether it is below 3% are **not evaluated**. The old extrapolation is rejected; the corrected fit remains ineligible for engineering use because it is out of domain, not stationary, lacks an independent smooth reference, and has a leave-one-out spread above 2x. Disposition: **request changes to the X184 scientific wording before its resolution estimate is reused**. Independent review is pending.

## 7. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x204_x184_scientific_audit.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x204_x184_scientific_audit.py --check
PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x204_test_x184_scientific_audit.py
```
