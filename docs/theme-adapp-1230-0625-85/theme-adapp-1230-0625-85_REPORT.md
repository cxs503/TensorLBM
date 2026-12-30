# Unified AD/FD cross-validation harness

**Status:** implementation complete, pending independent verification.  
**Scope:** seven scalar-direction checks spanning analytic controls, D2Q9/D3Q19 differentiable solvers, SUBOFF soft geometry, and a soft-occupancy primitive. This is numerical-gradient evidence, not experimental resistance validation.

## 1. Case introduction

The engineering motivation is the SUBOFF shape/wall-parameter optimization loop: an incorrect or noise-dominated gradient can enter the resistance error budget even when the forward solver runs. The harness therefore compares reverse-mode AD with finite differences of the *same fixed-step numerical map*. The two analytic controls bracket the comparison: a well-conditioned quadratic and an O(1)-offset/small-slope function that exposes FP32 differencing noise.

| case | physical/numerical meaning | parameter | x0 | settings |
|---|---|---:|---:|---|
| analytic_well_conditioned | analytic quadratic positive control | x | 0.7 | target=-0.2 |
| analytic_ill_conditioned | analytic small-slope roundoff stress control | x | 1 | linear=0.0001, offset=1.0 |
| d2q9_shear_wave_tau | D2Q9 decaying shear-wave relaxation time | tau | 0.65 | grid=[12, 12], steps=12, tau_target=0.9 |
| d2q9_cavity_lid | D2Q9 moving-lid cavity velocity | u_lid | 0.1 | grid=[16, 16], re=50.0, steps=20 |
| d3q19_gemm_tau | D3Q19 differentiable GEMM relaxation time | tau | 0.7 | grid=[3, 4, 5], steps=2, tau_target=0.9 |
| suboff_length | SUBOFF soft-geometry length multiplier | l_over_d_mult | 1 | L=8.0, re=1000.0, steps=2 |
| soft_occupancy_tau | soft-occupancy temperature | tau | 0.02 | samples=101, tau_target=0.01 |

The SUBOFF case uses the repository's bare-hull soft-geometry drag loss at micro scale; it is not a production-resolution C_T prediction.

## 2. Method

Four routes share one scalar-objective contract:

- `fd64`: central difference in float64 with Richardson extrapolation, relative step `1.0e-04`.
- `fd32`: the same Richardson construction in float32, relative step `1.0e-02`.
- `adjoint`: reverse-mode AD in float64.
- `adjoint32`: reverse-mode AD in float32.

For each case, both dtypes also retain an 11-point central-difference sweep from relative step `1.0e-01` to `1.0e-06`. The FP32 roundoff classifier uses the predeclared bound `safety * eps32 * |f(x)| / (h * |f'(x)|)` with safety `8.0`; it never relaxes the AD reference limits.

Predeclared limits: AD64/FD64 ≤ `1.0e-06`, AD32/FD64 ≤ `1.0e-03`, FD32/FD64 ≤ `1.0e-02` unless covered by the roundoff bound, and raw AD32/FD32 mismatch threshold `1.0e-03`.

Environment recorded in the JSON: Python 3.11.6, PyTorch 2.7.1, device `cpu`, torch threads `128`.

## 3. Computation results

All numbers below are injected from `theme-adapp-1230-0625-85_results.json`; none are hand-transcribed.

| case | FD64 grad | FD32 grad | AD64 grad | AD32 grad | AD64/FD64 | AD32/FD64 | FD32/FD64 | raw AD32/FD32 | classification |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| analytic_well_conditioned | 1.8 | 1.799987895 | 1.8 | 1.799999952 | 7.065e-13 | 2.649e-08 | 6.725e-06 | 6.698e-06 | agreement |
| analytic_ill_conditioned | 0.0001000199989 | 9.338061015e-05 | 0.00010002 | 0.0001000199991 | 1.050e-08 | 1.314e-09 | 6.638e-02 | 6.638e-02 | rounding_limited |
| d2q9_shear_wave_tau | -0.0004270819711 | -0.0004271013238 | -0.0004270819711 | -0.0004270834615 | 1.694e-11 | 3.490e-06 | 4.531e-05 | 4.182e-05 | agreement |
| d2q9_cavity_lid | -0.05044935829 | -0.05016972621 | -0.05044935847 | -0.05044495314 | 3.599e-09 | 8.732e-05 | 5.543e-03 | 5.456e-03 | rounding_limited |
| d3q19_gemm_tau | -0.0003787503141 | -0.0003787239447 | -0.0003787503141 | -0.0003787501773 | 8.842e-12 | 3.612e-07 | 6.962e-05 | 6.926e-05 | agreement |
| suboff_length | -24.00904648 | -23.99304708 | -24.00904558 | -24.00903893 | 3.721e-08 | 3.145e-07 | 6.664e-04 | 6.661e-04 | agreement |
| soft_occupancy_tau | 1.154716107 | 1.154720473 | 1.154716107 | 1.154716015 | 2.796e-12 | 7.974e-08 | 3.781e-06 | 3.861e-06 | agreement |

Summary: 7 cases; worst AD64/FD64 = `3.720672e-08`; worst AD32/FD64 = `8.731815e-05`; worst FD32/FD64 = `6.638061e-02`. Raw AD32/FD32 mismatches above `1.0e-03` occur in 2/7 cases. Classifications: {"agreement": 5, "rounding_limited": 2}.

The raw FP32 mismatch is therefore **not universal** in this seven-case sample: five cases agree directly, while two are roundoff-limited. No case remains an unexplained AD/FD disagreement.

## 4. Result figure

Figure 1 is embedded in the progress report. Panel A is the D2Q9 shear-wave velocity field after the fixed micro rollout. Panel B compares AD64/FD64, AD32/FD64, and FD32/FD64 relative errors against the predeclared limits. Panel C shows the FP32 step sweep: the small-slope analytic control loses accuracy at overly small steps, as expected from subtraction roundoff. A field cloud is included for physical context; the decision metric is the gradient-error comparison, not the field image itself.

## 5. Notes and limitations

- The FD64 Richardson value is a **numerical reference from the same forward model**, not an independent experimental or analytical reference except for the analytic controls.
- No production-resolution SUBOFF run, experimental C_T comparison, GPU run, or remote job was performed. The SUBOFF case is a micro-scale gradient contract check only.
- The executor is not an independent verifier. Engineering acceptance remains pending a separate cross-model review.
- FP32 finite differences can be roundoff-limited when the objective has an O(1) offset and an O(1e-4) slope; raw AD32/FD32 inequality alone is not evidence of an AD defect.
- The harness checks scalar directions. It does not replace full-gradient, Hessian, distributed-AD, or long-horizon stability checks.
- This software evidence does not replace legally required professional review or sign-off for ship applications.

## 6. Error judgement

| case | reference qualification | relative deviation | < 3%? |
|---|---|---:|---|
| analytic_well_conditioned | FD64 Richardson（同一数值模型） | 7.065e-13 (7.06472e-11%) | 是 |
| analytic_well_conditioned | FD64 Richardson（同一数值模型） | 2.649e-08 (2.64917e-06%) | 是 |
| analytic_well_conditioned | FD64 Richardson（同一数值模型） | 6.725e-06 (0.000672492%) | 是 |
| analytic_ill_conditioned | FD64 Richardson（同一数值模型） | 1.050e-08 (1.04997e-06%) | 是 |
| analytic_ill_conditioned | FD64 Richardson（同一数值模型） | 1.314e-09 (1.31424e-07%) | 是 |
| analytic_ill_conditioned | FD64 Richardson（同一数值模型） | 6.638e-02 (6.63806%) | 否 |
| d2q9_shear_wave_tau | FD64 Richardson（同一数值模型） | 1.694e-11 (1.69446e-09%) | 是 |
| d2q9_shear_wave_tau | FD64 Richardson（同一数值模型） | 3.490e-06 (0.000348986%) | 是 |
| d2q9_shear_wave_tau | FD64 Richardson（同一数值模型） | 4.531e-05 (0.00453119%) | 是 |
| d2q9_cavity_lid | FD64 Richardson（同一数值模型） | 3.599e-09 (3.59873e-07%) | 是 |
| d2q9_cavity_lid | FD64 Richardson（同一数值模型） | 8.732e-05 (0.00873181%) | 是 |
| d2q9_cavity_lid | FD64 Richardson（同一数值模型） | 5.543e-03 (0.554283%) | 是 |
| d3q19_gemm_tau | FD64 Richardson（同一数值模型） | 8.842e-12 (8.84164e-10%) | 是 |
| d3q19_gemm_tau | FD64 Richardson（同一数值模型） | 3.612e-07 (3.61229e-05%) | 是 |
| d3q19_gemm_tau | FD64 Richardson（同一数值模型） | 6.962e-05 (0.00696222%) | 是 |
| suboff_length | FD64 Richardson（同一数值模型） | 3.721e-08 (3.72067e-06%) | 是 |
| suboff_length | FD64 Richardson（同一数值模型） | 3.145e-07 (3.14503e-05%) | 是 |
| suboff_length | FD64 Richardson（同一数值模型） | 6.664e-04 (0.066639%) | 是 |
| soft_occupancy_tau | FD64 Richardson（同一数值模型） | 2.796e-12 (2.79614e-10%) | 是 |
| soft_occupancy_tau | FD64 Richardson（同一数值模型） | 7.974e-08 (7.97441e-06%) | 是 |
| soft_occupancy_tau | FD64 Richardson（同一数值模型） | 3.781e-06 (0.000378087%) | 是 |

**Explicit answer to “is it <3%?”:** every AD64 and AD32 gradient deviation from the FD64 numerical reference is below 3%. One raw FD32 deviation (6.638061e-02, 6.63806%) exceeds 3%; it is the predeclared roundoff-limited small-slope control, not an AD failure. No experimental baseline is available here, so no claim is made about SUBOFF engineering resistance error.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_0625_85_ad_fd_harness.py --out docs/theme-adapp-1230-0625-85/theme-adapp-1230-0625-85_results.json
PYTHONPATH=src python3 tools/theme_adapp_1230_0625_85_ad_fd_harness.py --check docs/theme-adapp-1230-0625-85/theme-adapp-1230-0625-85_results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_0625_85_ad_fd_harness.py
```

## Independence and checks not run

Independent review: **not_run / pending**. GPU: **not_run**. Remote compute: **not_run**. Production-scale SUBOFF: **not_run**. Experimental-reference comparison: **not_run**. Existing related regression suites run by the executor: 41 passed; new harness suite: 17 passed.
