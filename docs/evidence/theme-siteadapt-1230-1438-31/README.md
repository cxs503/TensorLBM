# T07 mixed-precision stability evidence remediation

## Scope and decision

This bundle repairs the evidence defects identified by the earlier T07 audit: it keeps raw per-step histories, binds the run to source and initial-state hashes, reports energy increases explicitly, and separates the worst per-step operator error from the final-step error. The strict checker establishes evidence integrity only; engineering acceptance remains not evaluated pending independent verification.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1438-31_t07_stability_evidence.py --out docs/evidence/theme-siteadapt-1230-1438-31/results.json --mutation-report docs/evidence/theme-siteadapt-1230-1438-31/mutation_report.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-1438-31_t07_stability_evidence.py --check docs/evidence/theme-siteadapt-1230-1438-31/results.json
PYTHONPATH=src pytest -q tests/test_theme-siteadapt-1230-1438-31_t07_stability_evidence.py
```

## Cases and method

| lattice | shape | steps | tau | initial amplitude |
|---|---:|---:|---:|---:|
| D2Q9 | [9, 32, 32] | 500 | 0.8 | 0.020 |
| D3Q19 | [19, 16, 16, 16] | 300 | 0.8 | 0.020 |

Each case advances four routes from the same periodic shear-wave initial state: FP64 GEMM reference, FP32 GEMM, plain BF16-forward GEMM, and BF16-forward GEMM with conservation restoration. Every step records mass, momentum, kinetic energy, projected amplitude, finiteness, same-input operator error against FP64, and trajectory error against the FP64 reference.

## Measured results

| lattice | route | finite | mass drift rel. | momentum drift abs. max | energy increases | op. error max | op. error final | final amplitude | analytic amplitude | effective viscosity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D2Q9 | `reference_fp64` | true | 3.153033e-14 | 6.816769e-14 | 0 | 0.000000e+00 | 0.000000e+00 | 2.892269e-03 | 2.909773e-03 | 1.003130e-01 |
| D2Q9 | `gemm_fp32` | true | 1.851411e-06 | 4.020333e-04 | 0 | 2.891771e-07 | 1.589845e-07 | 2.892645e-03 | 2.909773e-03 | 1.003063e-01 |
| D2Q9 | `mixed_bf16` | true | 5.667773e-04 | 0.000000e+00 | 7 | 3.191427e-03 | 3.360172e-04 | 2.007128e-02 | 2.909773e-03 | -1.845631e-04 |
| D2Q9 | `mixed_bf16_conservative` | true | 8.847565e-09 | 0.000000e+00 | 0 | 9.064173e-04 | 1.582059e-05 | 2.892282e-03 | 2.909773e-03 | 1.003128e-01 |
| D3Q19 | `reference_fp64` | true | 2.020606e-14 | 3.108624e-14 | 0 | 0.000000e+00 | 0.000000e+00 | 1.868540e-04 | 1.958033e-04 | 1.010112e-01 |
| D3Q19 | `gemm_fp32` | true | 2.612825e-06 | 5.626678e-05 | 0 | 4.457798e-07 | 1.590519e-07 | 1.869396e-04 | 1.958033e-04 | 1.010013e-01 |
| D3Q19 | `mixed_bf16` | true | 8.292928e-04 | 0.000000e+00 | 4 | 3.191401e-03 | 6.515118e-04 | 1.918081e-02 | 1.958033e-04 | 9.039924e-04 |
| D3Q19 | `mixed_bf16_conservative` | true | 8.847565e-09 | 0.000000e+00 | 0 | 9.064580e-04 | 1.010487e-07 | 1.868405e-04 | 1.958033e-04 | 1.010128e-01 |

The plain BF16 route is not long-term stable in these cases: its final amplitude is 6.897885e+00 (D2Q9) and 9.795958e+01 (D3Q19) times the analytic amplitude, with 7 and 4 energy increases respectively. The conservative route remains inside the predeclared measurement bounds, but this is not an engineering acceptance statement.

## Strict evidence gate

The predeclared mutation catalogue contains 12 single-concept semantic mutations. The checker caught 12/12 with 0 survivors and 0 crashes. Mutations cover run identity, source and initial-state hashes, raw-history truncation and ordering, summary recomputation, energy counts, worst-error hiding, route identity, case configuration, engineering-acceptance promotion, and bound widening.

## Interpretation limits

- The cases are small periodic shear-wave measurements without walls, complex geometry, turbulence, or a SUBOFF force observable.
- The FP64 reference is a numerical reference for this operator comparison, not an experimental reference.
- Energy monotonicity is not asserted universally; the raw histories and increase counts are the evidence.
- No remote or accelerator execution was performed.
- Independent engineering verification has not been performed. This numerical evidence does not replace professional review or sign-off for ship safety.
