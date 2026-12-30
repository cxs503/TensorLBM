# Independent audit of broadcastable wall-law parameter-field AD

## 1. Case and contract

Reviewed base commit: `bf8e1595c5f129dab64e1f16b8a6afcc3e072e53`.
Reviewed artifacts: the field AD implementation, the original probe, and `docs/theme_adapp_1229_2117_11/results.json`; exact SHA-256 values are in `results.json`.

The reviewed closure is `R(x; theta) = x f(y x / max(nu, nu_floor); kappa, b) - u = 0`.
The archived probe covers three laws, two floor-activity cases, and six parameters on a fixed 2x3 field.
The audit adds 64 deterministic points per law over `u=1e-6..1`, `y=1e-3..10`, `nu=1e-5..1e-3`, with the floor fixed at `0.01 nu` or `100 nu` to avoid the maximum kink.

## 2. Method

The archived six-case probe was rerun and compared exactly. A separate scalar bisection with direct wall-law formulas supplied forward and central-difference references. FD used a five-point stencil with Richardson extrapolation; failed or low-sensitivity entries were refined in extended precision.
FP64 AD was compared to the scalar FP64 derivative; FP32 AD was compared to the scalar FP64 derivative at FP32-rounded inputs.
Values with `|FD| < 1e-12` were reported as low-sensitivity and required absolute agreement `<=1e-14`; all other values used the predeclared relative thresholds.

## 3. Results

- Archived reproduction exact: True (6/6 rows).
- Dynamic forward maximum relative error: 1.279e-14.
- Dynamic FP64 AD/FD maximum relative error: 8.236e-07 over 849 judged values.
- Dynamic FP32 AD/FP64-FD maximum relative error: 1.022e-05 over 849 judged values.
- Dynamic gradient failures: 0.
- Legacy failing-summary false accept: True (exit 0).
- Strict gate: legitimate errors=0; mutations rejected=24/24.

| law | forward rel err | FP64 max rel err | FP32 max rel err | FP64 judged | FP32 judged |
|---|---:|---:|---:|---:|---:|
| log | 0.000e+00 | 4.210e-07 | 8.802e-08 | 320 | 320 |
| spalding | 1.279e-14 | 8.236e-07 | 1.022e-05 | 273 | 273 |
| reichardt | 0.000e+00 | 6.759e-07 | 1.183e-06 | 256 | 256 |

## 4. Figure

The progress report embeds a two-panel PNG generated from `results.json`: forward error and AD/FD error by law. Binary figures are not committed because repository evidence is restricted to JSON/TXT/MD.

## 5. Findings and limits

High: the legacy `--check` compares serialized text but does not require `summary.pass`; a failing payload that matches a fresh failing probe exits 0.
Medium: the original FD reference calls the production forward, so it is not an independent derivative reference; the scalar audit addresses this for the tested grid.
The audit does not claim production WMLES accuracy, experimental wall-model validity, GPU/distributed correctness, or engineering acceptance.

Independence limitations:
- The auditor and original implementation share the same model family and PyTorch runtime.
- The scalar reference reimplements the wall-law formulas but is not an experimental WMLES reference.
- No production SUBOFF rollout, GPU path, distributed path, or concurrency stress was run.

Checks not run:
- production WMLES integration
- GPU and distributed execution
- concurrency and persistence stress
- experimental wall-model accuracy

Overstated claims to avoid:
- The original Overall PASS is a numerical closure gate, not production WMLES or engineering acceptance.
- The original FP32 comparison is against an FP64 FD reference, not an FP32 finite-difference derivative.

Remediation:
- Require the strict semantic gate before admitting wall-field AD evidence.
- Retain the independent scalar FD audit and its low-sensitivity disclosures.
- Keep production WMLES and engineering acceptance pending independent verification.

Reference instrumentation note: an initial two-point `h=1e-5` pilot was roundoff-dominated for tiny `kappa`/`b` sensitivities. The final reference uses a five-point Richardson stencil at `h=1e-3` with extended-precision refinement of failed entries; acceptance thresholds were not relaxed.

## 6. Error judgment

| quantity | reference | worst error | <3%? |
|---|---|---:|---|
| dynamic `u_tau` | independent scalar bisection | 1.279e-14 relative | yes |
| FP64 parameter VJP | independent scalar central difference | 8.236e-07 relative | yes |
| FP32 parameter VJP | scalar FP64 central difference at FP32-rounded inputs | 1.022e-05 relative | yes |

## 7. Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-0350-31_wall_field_audit.py --output docs/theme-adapp-1230-0350-31/results.json --markdown docs/theme-adapp-1230-0350-31/REPORT.md
PYTHONPATH=src python3 tools/theme-adapp-1230-0350-31_wall_field_audit.py --check --output docs/theme-adapp-1230-0350-31/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-0350-31_wall_field_audit.py
```

Disposition: request changes. Independent engineering verification remains pending.
