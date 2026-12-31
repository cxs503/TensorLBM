# T10 verification debt and regime extension for the GEMM-vs-eager guard

Task key: `theme-siteadapt-1231-1057-30`

## Scope

The published guard bounds the D2Q9 BGK GEMM collision against the eager reference path on fp64, contiguous, grad-free inputs. This report records (a) a re-run of the published module on current main, (b) an independent re-derivation of its headline numbers, (c) the same comparison in four regimes the published claim leaves unbounded plus a spatially varying relaxation time, and (d) structural probes of the two arms and of the published evidence flow.

## Thresholds (declared before measurement)

| quantity | tolerance |
| --- | --- |
| fp64 GEMM-vs-eager max relative difference | 1.000e-10 (inherited, not relaxed) |
| fp32 GEMM-vs-eager max relative difference | 1.000e-05 (predeclared) |
| reproduction agreement, absolute quantities | 1.000e-09 (relative) |
| reproduction agreement, difference metrics | 1.000e-12 (absolute) |

## Published module re-run (isolated temporary tree)

- exit code: 0
- counts: passed=3
- green on current main: yes

## Stale-evidence probe

The published module regenerates its evidence file only in its first test; the other two tests read that file. The probe re-runs the module with the GEMM collision operator sabotaged and the regenerating test deselected.

- deselected run exit code: 0
- deselected run counts: deselected=1, passed=2
- evidence bytes unchanged by the deselected run: yes
- downstream tests pass under sabotage (hazard confirmed): yes

## Independent reproduction of the published protocol

### Agreement against published evidence

| metric | reproduced | reference | delta | kind | float32-limited | pass |
| --- | --- | --- | --- | --- | --- | --- |
| single_step.max_rel_diff | 1.084e-15 | 1.084e-15 | 0.000e+00 | abs | no | yes |
| periodic_flow.max_rel_diff | 2.496e-12 | 0.000e+00 | 2.496e-12 | abs | yes | no |
| periodic_flow.mass.eager | 5.759e+02 | 5.759e+02 | 0.000e+00 | rel | no | yes |
| periodic_flow.mass.rel_diff | 0.000e+00 | 0.000e+00 | 0.000e+00 | abs | yes | yes |
| periodic_flow.px.eager | 2.880e+01 | 2.880e+01 | 0.000e+00 | rel | no | yes |
| periodic_flow.px.rel_diff | 6.167e-16 | 0.000e+00 | 6.167e-16 | abs | yes | yes |
| periodic_flow.py.eager | 8.006e-04 | 8.006e-04 | 0.000e+00 | rel | no | yes |
| periodic_flow.py.rel_diff | 2.496e-12 | 0.000e+00 | 2.496e-12 | abs | yes | no |
| periodic_flow.ke.eager | 7.204e-01 | 7.204e-01 | 0.000e+00 | rel | no | yes |
| periodic_flow.ke.rel_diff | 1.541e-15 | 0.000e+00 | 1.541e-15 | abs | yes | yes |
| cylinder.cd_eager | 3.821e+00 | 3.821e+00 | 0.000e+00 | rel | no | yes |
| cylinder.cd_gemm | 3.821e+00 | 3.821e+00 | 0.000e+00 | rel | no | yes |
| cylinder.fx_eager | 3.821e-02 | 3.821e-02 | 0.000e+00 | rel | no | yes |
| cylinder.fx_gemm | 3.821e-02 | 3.821e-02 | 0.000e+00 | rel | no | yes |
| cylinder.cd_abs_diff | 1.306e-13 | 1.306e-13 | 0.000e+00 | abs | no | yes |

- all checks pass: no
- violations of the predeclared tolerance: 2 (all on float32-limited metrics: yes)
- max absolute delta: 2.496e-12
- max relative delta: 0.000e+00

### Agreement against fresh re-run evidence

| metric | reproduced | reference | delta | kind | float32-limited | pass |
| --- | --- | --- | --- | --- | --- | --- |
| single_step.max_rel_diff | 1.084e-15 | 1.084e-15 | 0.000e+00 | abs | no | yes |
| periodic_flow.max_rel_diff | 2.496e-12 | 0.000e+00 | 2.496e-12 | abs | yes | no |
| periodic_flow.mass.eager | 5.759e+02 | 5.759e+02 | 0.000e+00 | rel | no | yes |
| periodic_flow.mass.rel_diff | 0.000e+00 | 0.000e+00 | 0.000e+00 | abs | yes | yes |
| periodic_flow.px.eager | 2.880e+01 | 2.880e+01 | 0.000e+00 | rel | no | yes |
| periodic_flow.px.rel_diff | 6.167e-16 | 0.000e+00 | 6.167e-16 | abs | yes | yes |
| periodic_flow.py.eager | 8.006e-04 | 8.006e-04 | 0.000e+00 | rel | no | yes |
| periodic_flow.py.rel_diff | 2.496e-12 | 0.000e+00 | 2.496e-12 | abs | yes | no |
| periodic_flow.ke.eager | 7.204e-01 | 7.204e-01 | 0.000e+00 | rel | no | yes |
| periodic_flow.ke.rel_diff | 1.541e-15 | 0.000e+00 | 1.541e-15 | abs | yes | yes |
| cylinder.cd_eager | 3.821e+00 | 3.821e+00 | 0.000e+00 | rel | no | yes |
| cylinder.cd_gemm | 3.821e+00 | 3.821e+00 | 0.000e+00 | rel | no | yes |
| cylinder.fx_eager | 3.821e-02 | 3.821e-02 | 0.000e+00 | rel | no | yes |
| cylinder.fx_gemm | 3.821e-02 | 3.821e-02 | 0.000e+00 | rel | no | yes |
| cylinder.cd_abs_diff | 1.306e-13 | 1.306e-13 | 0.000e+00 | abs | no | yes |

- all checks pass: no
- violations of the predeclared tolerance: 2 (all on float32-limited metrics: yes)
- max absolute delta: 2.496e-12
- max relative delta: 0.000e+00

### Like-for-like reproduction against published evidence

| metric | reproduced with the published construction | reference | pass |
| --- | --- | --- | --- |
| periodic_flow.mass.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.px.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.py.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.ke.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.max_rel_diff | 0.000e+00 | 0.000e+00 | yes |
| cylinder.fx_rel_diff | 0.000e+00 | 0.000e+00 | yes |
| single_step.max_rel_diff | 1.084e-15 | 1.084e-15 | yes |
| cylinder.cd_abs_diff | 1.306e-13 | 1.306e-13 | yes |

- all checks pass: yes

### Like-for-like reproduction against fresh re-run evidence

| metric | reproduced with the published construction | reference | pass |
| --- | --- | --- | --- |
| periodic_flow.mass.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.px.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.py.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.ke.rel_diff | 0.000e+00 | 0.000e+00 | yes |
| periodic_flow.max_rel_diff | 0.000e+00 | 0.000e+00 | yes |
| cylinder.fx_rel_diff | 0.000e+00 | 0.000e+00 | yes |
| single_step.max_rel_diff | 1.084e-15 | 1.084e-15 | yes |
| cylinder.cd_abs_diff | 1.306e-13 | 1.306e-13 | yes |

- all checks pass: yes

### Reproduced headline numbers

- single-step max relative difference: 1.084e-15
- periodic-flow max relative difference: 2.496e-12
- cylinder C_D absolute difference: 1.306e-13
- cylinder C_D (eager arm): 3.821e+00
- cylinder C_D (GEMM arm): 3.821e+00

## Extension regimes

| regime | max relative difference | tolerance | pass |
| --- | --- | --- | --- |
| d3q19_fp64 | 3.598e-15 | 1.000e-10 | yes |
| fp32 | 7.917e-07 | 1.000e-05 | yes |
| noncontiguous | 6.581e-16 | 1.000e-10 | yes |
| grad_enabled | 4.418e-16 | 1.000e-10 | yes |
| spatial_tau | 8.715e-16 | 1.000e-10 | yes |

- D3Q19 grid [10, 12, 14], 30 periodic steps; single-step rows:
  - tau=0.6: 1.402e-15
  - tau=1.0: 8.065e-16
  - tau=2.0: 4.436e-16
- D3Q19 periodic conserved-quantity relative differences:
  - mass: 1.352e-16
  - px: 3.379e-16
  - py: 6.338e-16
  - pz: 3.598e-15
  - ke: 1.056e-15
- fp32 rows:
  - D2Q9 tau=0.6: 5.841e-07
  - D2Q9 tau=1.0: 3.510e-07
  - D2Q9 tau=2.0: 2.363e-07
  - D3Q19 tau=0.6: 7.917e-07
  - D3Q19 tau=1.0: 4.535e-07
  - D3Q19 tau=2.0: 2.380e-07
- non-contiguous rows:
  - permuted_view (contiguous=no): 6.581e-16; vs contiguous GEMM 0.000e+00
  - strided_slice (contiguous=no): 4.427e-16; vs contiguous GEMM 0.000e+00
- grad-enabled: forward 4.418e-16, output requires grad yes, gradients finite yes, gradient difference (informational, not gated) 8.977e-16
- spatial tau field in [6.016e-01, 1.200e+00]: 8.715e-16

## Metric resolution of the published scalar metrics

| metric | published value | float64 recomputation |
| --- | --- | --- |
| periodic_flow.mass.rel_diff | 0.000e+00 | 0.000e+00 |
| periodic_flow.px.rel_diff | 0.000e+00 | 6.167e-16 |
| periodic_flow.py.rel_diff | 0.000e+00 | 2.496e-12 |
| periodic_flow.ke.rel_diff | 0.000e+00 | 1.541e-15 |
| cylinder.fx_rel_diff | 0.000e+00 | 3.414e-14 |

- injected relative perturbation 1.000e-12: float32-tensor metric 0.000e+00, float64 metric 1.000e-12
- dtype of `torch.tensor(python_float)`: torch.float32
- float32 spacing: 1.192e-07
- all published scalar metrics report exactly zero: yes

## Arm-separation probe

- outputs bitwise identical: no
- max relative difference: 4.418e-16
- GEMM arm depends on the matmul helper: yes
- eager arm depends on the matmul helper: no
- probe pass: yes

## Findings

1. *Field construction of the published protocol.* Its helper is documented as the standard D2Q9 equilibrium but omits the density factor on the velocity terms. Both arms start from the same field, so the published comparison is unaffected; the construction was reproduced verbatim only to keep the numbers comparable.
2. *Evidence freshness.* The published module's two downstream tests assert on an evidence file that only its first test regenerates, so a partially selected run cannot detect a broken collision operator. The probe result above is the measured consequence.
3. *Metric resolution.* The published module compares its scalar conserved quantities and the cylinder force through `torch.tensor(python_float)`, which yields float32 tensors. Those metrics therefore cannot resolve relative differences below the float32 spacing, so their reported zeros are rounding artifacts and the declared 1.000e-10 tolerance is not enforced for the periodic-flow gate or for the cylinder force metric. The float64 recomputation above gives at most 2.496e-12 (periodic_flow.py.rel_diff), which is still inside 1.000e-10: the published conclusion holds, but the gate as written could not have detected a regression between that level and the float32 spacing. The single-step and cylinder C_D gates are evaluated in float64 and are unaffected. Because the published values of those metrics are float32 artifacts, the predeclared absolute-agreement tolerance of this reproduction is violated on exactly those metrics; the like-for-like comparison above shows the same construction reproduces the published values exactly.
4. *Regime coverage.* The published claim covers D2Q9 fp64 contiguous grad-free inputs only. The extension regimes above bound D3Q19, fp32, non-contiguous views, grad-enabled inputs and spatially varying relaxation times against the same reference path.

## Status

- all predeclared gates pass: yes
- this report is a development-side verification; engineering acceptance requires an independent verification task.
