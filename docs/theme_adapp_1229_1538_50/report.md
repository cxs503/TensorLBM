# Five-family D3Q19 AD/FD cross-validation

## 1. Case and scope

This study checks reverse-mode automatic differentiation against central finite differences for one periodic D3Q19 streaming step.  The population shape is `[19, 3, 4, 5]`, the relaxation time is `0.8`, and the fixed seed is `20261229`.  Five collision families are evaluated: BGK, MRT, TRT, RLBM, and the D3Q19 cumulant kernel.  Each family has two directional derivatives: one with respect to relaxation time and one along a fixed population perturbation.

## 2. Method

The harness calls the same `differentiable_step` interface for every collision family.  Reverse mode supplies the adjoint directional derivative.  The finite-difference reference is the central difference with step `h = eps**(1/3)`, evaluated separately in FP64 and FP32.  Random inputs are generated in FP64 and then cast, so both precisions differentiate the same rounded base point.  The predeclared gates are:

- FP64 AD/FD relative error <= `1e-06`;
- FP32 AD/FD relative error <= `0.01`;
- FP32-versus-FP64 adjoint relative error <= `0.001`.

The FP32 gate is diagnostic: central differences subtract nearby FP32 losses and therefore carry measurable roundoff.  The cross-dtype adjoint gate separates that roundoff from an AD implementation defect.

## 3. Results

```text
| case | target | AD64 | FD64 | rel64 | AD32 | FD32 | rel32 | AD32/64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BGK | tau | 9.202835013e-02 | 9.202835019e-02 | 6.887e-10 | 9.202824533e-02 | 9.199446440e-02 | 3.671e-04 | 1.139e-06 |
| BGK | state | 5.776411721e+00 | 5.776411721e+00 | 7.297e-11 | 5.776412964e+00 | 5.776661396e+00 | 4.301e-05 | 2.152e-07 |
| MRT | tau | -2.566001971e-01 | -2.566001972e-01 | 2.339e-10 | -2.566003203e-01 | -2.566543818e-01 | 2.106e-04 | 4.802e-07 |
| MRT | state | 6.395173465e+00 | 6.395173465e+00 | 5.988e-11 | 6.395174026e+00 | 6.395455837e+00 | 4.406e-05 | 8.780e-08 |
| TRT | tau | -2.186989049e-01 | -2.186989050e-01 | 3.792e-10 | -2.186990976e-01 | -2.186503410e-01 | 2.229e-04 | 8.810e-07 |
| TRT | state | 7.201441769e+00 | 7.201441770e+00 | 5.728e-11 | 7.201441765e+00 | 7.201727390e+00 | 3.966e-05 | 5.946e-10 |
| RLBM | tau | -5.797441504e-02 | -5.797441512e-02 | 1.318e-09 | -5.797412992e-02 | -5.805969611e-02 | 1.474e-03 | 4.918e-06 |
| RLBM | state | 6.446935442e+00 | 6.446935443e+00 | 6.733e-11 | 6.446934700e+00 | 6.447145462e+00 | 3.269e-05 | 1.151e-07 |
| CUMULANT | tau | -2.490895133e-01 | -2.490895134e-01 | 5.924e-10 | -2.490895092e-01 | -2.491698414e-01 | 3.224e-04 | 1.607e-08 |
| CUMULANT | state | 5.378268539e+00 | 5.378268539e+00 | 5.261e-11 | 5.378268719e+00 | 5.378406048e+00 | 2.553e-05 | 3.343e-08 |
```

Summary counts and maxima:

- comparisons: 10;
- FP64 pass: 10/10, maximum relative error 1.317835937e-09;
- FP32 pass: 10/10, maximum relative error 1.473762327e-03;
- cross-dtype AD pass: 10/10, maximum relative error 4.918132981e-06;
- nonzero FP32 AD/FD discrepancies: 10/10.

The complete raw values, step sizes, and Boolean classifications are in `results.json`.

## 4. Figure

The accompanying progress report contains a semilogarithmic bar chart of the three relative-error metrics for all ten comparisons, with the predeclared thresholds drawn as horizontal lines.  A figure is not stored in the repository because the accepted evidence formats here are JSON, text, and Markdown; the machine-readable source is `results.json`.

## 5. Interpretation and limitations

`AD32 != FD32` occurred in all ten comparisons, but every discrepancy was below 0.15% and the largest was the RLBM relaxation-time direction at 1.473762e-03.  The FP32 adjoints also agreed with FP64 adjoints to better than 4.918133e-06.  In this controlled sample, the FP32 mismatch is therefore consistent with finite-difference subtraction roundoff, not evidence of a wrong adjoint.

This is a one-step, periodic, synthetic-input check.  It does not cover long rollouts, boundary closures, soft solids, distributed execution, accelerator arithmetic, or every possible population state.  The result supports the five tested kernels only within the stated scope.

## 6. Error judgement

- FP64 maximum AD/FD relative error: 1.317835937e-09 versus 1e-6 gate: PASS;
- FP32 maximum AD/FD relative error: 1.473762327e-03 versus 1e-2 gate: PASS;
- cross-dtype AD maximum relative error: 4.918132981e-06 versus 1e-3 gate: PASS.

All three key errors are below 3%.  Independent review is still required.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1538_50_ad_fd_harness.py \
  --output docs/theme_adapp_1229_1538_50/results.json \
  --markdown docs/theme_adapp_1229_1538_50/table.md
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_1538_50_ad_fd_harness.py
```

The focused test file reports 5 passed.  The related existing MRT and cumulant suites report 33 passed.
