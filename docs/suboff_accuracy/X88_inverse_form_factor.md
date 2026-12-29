# X88 — Inverse ITTC form-factor uncertainty audit

## 1. Case and frozen criteria

The bare-hull AFF-1 main anchor is used only as a coefficient-conversion case. No flow solver is executed.

| Item | Value | Source |
|---|---:|---|
| Re, frozen | 11647000 | reconstructed from the benchmark case |
| Re, exact case reconstruction | 11647265.09120281 | benchmark conventions |
| C_T reference | 0.003142 | frozen normalization record |
| C_F | 0.002922094043858639 | ITTC-1957 |
| Inverted (1+k) | 1.075256289784217 | C_T/C_F |

## 2. Method and predeclared experimental design

- Decision: Whether first-order covariance propagation is adequate for inverse ITTC form-factor uncertainty at the frozen AFF-1 anchor.
- Reference/control: The exact inverse function evaluated by fixed-seed Monte Carlo is the reference for nonlinearity and interval coverage.
- Inputs: Gaussian-copula lognormal with equal arithmetic coefficients of variation for Re and C_T; CV in [0.01, 0.05, 0.1]; correlation in [-0.5, 0.0, 0.5].
- Repetitions: 200000 samples per case, seed 20261229; 1800000 exact inverse evaluations.
- Predeclared gates: gradient <= 1e-10; Monte Carlo/delta standard-deviation difference <= 2%; coverage in 94.5–95.5%; round-trip <= 1e-12.
- Stopping rule: Fixed nine-case, 200000-sample design; no threshold changes after results.
- Confounders: the CV grid is synthetic and the Monte Carlo reference shares the inverse formula; neither is a physical validation.

## 3. Results

| CV | Correlation | Delta std | MC std | Relative difference | Delta-95 coverage | MC 95% interval | Pass |
|---:|---:|---:|---:|---:|---:|---|:---:|
| 1% | -0.5 | 0.00995960656007 | 0.00997370918439 | 0.141598% | 94.954500% | [1.05576197641, 1.09488937337] | PASS |
| 1% | +0.0 | 0.0109094498105 | 0.0109087967444 | 0.005986% | 94.941500% | [1.05391577282, 1.09679407504] | PASS |
| 1% | +0.5 | 0.01178297193 | 0.0117733564908 | 0.081605% | 94.999500% | [1.05237357688, 1.0985365896] | PASS |
| 5% | -0.5 | 0.0497980328004 | 0.049838820547 | 0.081906% | 95.012500% | [0.980128097198, 1.17560527852] | PASS |
| 5% | +0.0 | 0.0545472490524 | 0.0545268633412 | 0.037373% | 95.005500% | [0.971622622755, 1.18586658829] | PASS |
| 5% | +0.5 | 0.0589148596499 | 0.058873155042 | 0.070788% | 95.044500% | [0.964521616317, 1.19530526164] | PASS |
| 10% | -0.5 | 0.0995960656007 | 0.0995133993918 | 0.083001% | 95.140500% | [0.89108624532, 1.28103113015] | PASS |
| 10% | +0.0 | 0.109094498105 | 0.108979532362 | 0.105382% | 95.128500% | [0.875734215828, 1.30350058381] | PASS |
| 10% | +0.5 | 0.1178297193 | 0.1177923525 | 0.031713% | 95.144000% | [0.862948033201, 1.32430451825] | PASS |

Analytic gradient maximum relative error: **1.861e-11**.
X56 baseline round-trip relative error: **0.000e+00**.
Maximum Monte Carlo/delta standard-deviation difference: **0.141598%**.
Coverage range: **94.941500%–95.144000%**.
Maximum sample round-trip relative error: **1.568e-16**.

## 4. Figure

No field cloud is generated because this task runs no solver and saves no flow field. The accompanying progress-report figure compares delta and Monte Carlo standard deviations and interval coverage across the nine predeclared cases.

## 5. Notes and limitations

- Positive correlation increases uncertainty because both inverse partial derivatives are positive.
- The lognormal construction matches arithmetic means and coefficients of variation before sampling.
- Monte Carlo quantiles use nearest order statistics at 2.5% and 97.5%; coverage uses the delta-method normal interval.
- The result judges only uncertainty propagation for the inverse coefficient map.
- No CFD, stationarity, grid-convergence, wall-model, or physical-accuracy claim is made.

## 6. Error judgment

Gradient gate: **PASS**.
Standard-deviation gate: **PASS**.
Coverage gate: **PASS**.
Round-trip gate: **PASS**.
Overall: **PASS**.
The physical C_T error against experiment and the <3% accuracy question are **not evaluated** because no solver result is produced.

## 7. Reproduction

```bash
python3 tools/suboff_accuracy/x88_inverse_form_factor.py \
  --output docs/suboff_accuracy/X88_inverse_form_factor.json \
  --markdown docs/suboff_accuracy/X88_inverse_form_factor.md
python3 tools/suboff_accuracy/x88_inverse_form_factor.py \
  --output docs/suboff_accuracy/X88_inverse_form_factor.json \
  --markdown docs/suboff_accuracy/X88_inverse_form_factor.md --check
python3 -m pytest -q tools/suboff_accuracy/x88_test_inverse_form_factor.py
```
