# X111 — adversarial hardening of the X98 Mach-squared gate

## 1. Case, contract, and parameters

This is a gate audit, not a SUBOFF resistance calculation. X98 correctly showed that X05's R²-only gate accepts a slope near 0.5, but its own `strict_gate` still checks only a three-point log-log slope and R². The reviewed artifact is X98 commit `66c6a94e38ffe06bfb9ff644eeea5ba77315b177`, source SHA-256 `333517d6bc7b2caeb52b163b6ef02f59b67b85316c42bc56017f4c18beaad805`.

The controlled micro case uses a periodic 20×20×20 D3Q19 lattice, BGK collision with τ=0.6, 200 steps, 50 warmup steps, and 150 retained samples per Mach point. The initial velocity is the continuously and discretely solenoidal 2D Taylor-Green field extended uniformly in z. Streaming uses the production `(sz, sy, sx)` order. The Mach ladder is 0, 0.025, 0.05, 0.1. No hull, wall model, Reynolds number, or experimental resistance value enters this task.

Predeclared X111 thresholds were: positive-Mach slope in [0.95, 1.05], R²≥0.95, adjacent observed/expected doubling-ratio error ≤0.10, coefficient of variation of `rel_fluct/Ma²` ≤0.02, and `rel_fluct(Ma=0)`≤1e-12.

## 2. Method and controlled comparisons

1. Reconstruct the X98 positive-Mach fit independently from raw `ma` and `rel_fluct` values.
2. Evaluate three predeclared counterexamples: a nonzero intercept, a local power-law drift, and a single-point outlier. Each is designed to remain inside the X98 slope/R² bands while violating at least one additional physical invariant.
3. Add the zero-Mach limit, adjacent doubling ratios, and normalized-amplitude constancy as separate X111 gates.
4. Reproduce the corrected solenoidal/production-order micro sweep and require every X111 invariant to pass.
5. Replay 20 evidence mutations and require fail-closed rejection. Tests assert invariants and recomputation, not merely code execution.

The exact command sequence and exit codes are stored in `X111_verification.json`. Reproduction commands:

```text
PYTHONPATH=src python3 tools/suboff_accuracy/x111_ma_gate_hardening.py --reproduce
PYTHONPATH=src python3 tools/suboff_accuracy/x111_ma_gate_hardening.py --check
PYTHONPATH=src:. pytest -q tests/test_m35961_ma_sweep.py tools/suboff_accuracy/x98_test_ma_gate_audit.py tools/suboff_accuracy/x111_test_ma_gate_hardening.py
```

## 3. Results

### 3.1 Synthetic gate audit

| case | X98 pass | X111 pass | slope | R² | observed doubling ratios | amplitude CV | Ma=0 rel_fluct |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact_ma_squared | True | True | 1 | 1 | 4 / 4 | 0 | 0 |
| nonzero_intercept | True | False | 0.998650339849 | 0.999999781256 | 3.98804781 / 3.997003 | 0.00161735 | 1e-08 |
| local_power_drift | True | False | 0.970042677264 | 0.999982980743 | 3.8005874 / 3.87433391 | 0.0343626 | 0 |
| single_point_outlier | True | False | 1.04816126949 | 0.999296744959 | 4.57142857 / 4 | 0.0614875 | 0 |

X98 accepts all three counterexamples. X111 rejects all three and accepts the exact Ma² positive control.

### 3.2 Production-order micro reproduction

| quantity | measured | predeclared gate | result |
|---|---:|---:|---|
| positive-Mach slope | 1.00034511788374 | [0.95, 1.05] | PASS |
| R² | 0.999999986514607 | ≥0.95 | PASS |
| first doubling ratio | 4.00079809303619 | [3.9, 4.1] | PASS |
| second doubling ratio | 4.00303061387952 | [3.9, 4.1] | PASS |
| amplitude CV | 0.000412226255881338 | ≤0.02 | PASS |
| Ma=0 rel_fluct | 0 | ≤1e-12 | PASS |
| mutation rejection | 20/20 | all | PASS |

The micro run used 8000 cells, 1 thread, 11.729012 s wall time, and 0.0146612647 s per case-step. All outputs were finite; maximum periodic mass drift was 1.87583e-14.

### 3.3 Tests and evidence integrity

- Targeted X111 pytest: 65 passed, 0 failed.
- Related X05+X98+X111 pytest: 110 passed, 0 failed.
- `--check`: PASS with 20/20 mutations rejected.
- Strict content scans: True for every added repository file at verification time.

## 4. Severity-ranked findings and disposition

1. **HIGH — missing zero-Mach invariant.** X98 accepts `rel_fluct=1e-8` at Ma=0 when the positive points are `0.004 Ma² + 1e-8`; slope=0.998650339849, R²=0.999999781256. This violates the required Ma² limit. X111 rejects it.
2. **HIGH — missing local scaling invariant.** X98 accepts a curved local exponent with slope=0.970042677264 and R²=0.999982980743, but doubling ratios are 3.8005874 and 3.87433391. X111 rejects it.
3. **HIGH — missing point-consistency invariant.** X98 accepts a 12.5% single-point outlier with slope=1.04816126949 and R²=0.999296744959; the first doubling ratio is 4.57142857. X111 rejects it.
4. **MEDIUM — evidence mutability.** Twenty mutations covering zero-Mach, missing/duplicate points, non-finite and boolean values, metadata, stored decisions, thresholds, source hash, and configuration were all rejected by the X111 evidence checker.

**Disposition:** request changes to X98 before it is used as a general physical Ma² validator. X111 is a scoped read-only reference and is pending independent review. X98's original finding about X05 remains valid; this audit does not reverse it.

## 5. Limitations, failed publication, and checks not run

- The first micro execution completed, but evidence publication failed closed because a discrete divergence of 1.6653345369377348e-16 was compared to exact zero. The tolerance was corrected to 1e-12 and the complete run was repeated. No number from the failed publication is used.
- Same-executor limitation: this is an independent reconstruction of the execution path, not a second-model or external review.
- No remote job, GPU, concurrency, retry, or persistence behavior was exercised.
- No `C_T`, stationarity triple, grid-convergence study, wall-model study, or experimental comparison was performed. The micro case is diagnostic and does not establish main-anchor accuracy.
- No field cloud is retained because the evidence consists of scalar density histories and gate decisions.

## 6. Error judgment

The relevant numerical acceptance is the predeclared gate contract, not resistance accuracy. All X111 micro invariants pass, with slope 1.00034511788374, doubling ratios 4.00079809303619 and 4.00303061387952, amplitude CV 0.000412226255881338, and zero-Mach fluctuation 0.

The question **“是否 <3%”** is **not applicable**: there is no resistance baseline in this task. No experimental-accuracy claim is made.
