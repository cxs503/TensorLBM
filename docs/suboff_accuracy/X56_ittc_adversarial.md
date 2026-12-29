# X56 — ITTC-1957 conversion adversarial audit

## 1. Case and scope

This is a coefficient-only audit of the frozen bare-hull anchor. It independently
recomputes the ITTC-1957 friction line with 80-digit Decimal arithmetic, checks
13 Reynolds-number points against Richardson finite differences, probes eight invalid
inputs in the older X11 entry point, and verifies covariance-aware first-order uncertainty.
No flow field is produced and no physical-accuracy claim is made.

## 2. Method

- Formula: `C_F=0.075/(log10(Re)-2)^2`, `C_T=(1+k)C_F`.
- Frozen inputs: Re=11647000, `(1+k)`=1.075.
- Decimal precision: 80 digits.
- Derivative check: fourth-order Richardson extrapolation of central differences.
- Invalid inputs: NaN/Inf Reynolds number, the Re=100 singularity, Re below the domain,
  zero/negative/NaN/Inf form factor.
- Uncertainty: `Var(C_T)=a^2+b^2+2*rho*a*b` with `rho=-1,0,1`.

## 3. Results

| Quantity | Float result | Decimal reference | Relative error |
|---|---:|---:|---:|
| C_F | 0.0029220940438586395 | 0.0029220940438586397501625863720672522115131130273428000435049376358100123392617874 | 1.004e-16 |
| C_T | 0.0031412510971480373 | 0.003141251097148037601657736845 | 9.706e-17 |
| dC_F/dRe | -4.3014104251324702e-11 | -4.3014104251324708049967742792463165807304551484690228677727356577106938357897866E-11 | 1.461e-16 |

Against the frozen reference `0.003142`, signed error is
-0.0238352276245% and absolute error is 0.0238352276245%.

Legacy X11 invalid-input escapes: **7/8**.
X56 strict rejections: **8/8**.

| Correlation | C_T standard uncertainty | Decimal reference | Relative error |
|---:|---:|---:|---:|
| -1 | 3.6798102647793547e-05 | 0.000036798102647793547480102405644213956879950079054026247644149563890025501609693629 | 9.879e-18 |
| 0 | 3.1870840014617569e-05 | 0.000031870840014617572823823431987757270352571824575932365830389288478141499328086467 | 1.291e-16 |
| 1 | 2.6026919295167203e-05 | 0.000026026919295167202119920265556796490102500667238319067269823333064933122281001694 | 1.896e-17 |

## 4. Figure

No field cloud is generated because this task runs no solver. The report figure
compares float and Decimal friction coefficients over the 13-point Reynolds grid
and shows the invalid-input decision matrix.

## 5. Notes and limitations

- The older X11 entry point is fail-open for non-finite and non-positive inputs;
  the strict X56 API rejects all eight cases with `ValueError`.
- The Re=100 singularity raises `ZeroDivisionError` in the older entry point rather
  than the intended `ValueError`; it is counted as a non-clean rejection.
- Covariance support is an extension, not a correction to X11's explicitly independent
  uncertainty scenario.
- The reference remains an in-repository transcription; no primary-source check was run.
- No CFD, stationarity, grid-convergence, or wall-model validation is implied;
  this is not CFD or physical validation.

## 6. Error judgment

Main-anchor absolute coefficient error: **0.0238352276245%**.
Strict <3%: **PASS**; 5% gate:
**PASS**. This judges only the algebraic conversion.
All audit checks: **PASS**.

## 7. Reproduction

```bash
python3 tools/suboff_accuracy/x56_ittc_adversarial.py \
  --output docs/suboff_accuracy/X56_ittc_adversarial.json \
  --markdown docs/suboff_accuracy/X56_ittc_adversarial.md
python3 tools/suboff_accuracy/x56_ittc_adversarial.py \
  --output docs/suboff_accuracy/X56_ittc_adversarial.json \
  --markdown docs/suboff_accuracy/X56_ittc_adversarial.md --check
python3 -m pytest -q tools/suboff_accuracy/x56_test_ittc_adversarial.py
```
