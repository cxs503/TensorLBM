# D3Q27 cumulant no-LAPACK portability smoke

## Result

**DONE — D3Q27 cumulant imports without LAPACK; 8/8 checks pass, worst conservation drift 4.729e-15**

The defect was in the import chain, not the collision algorithm: `tensorlbm.d3q27` called `torch.linalg.matrix_rank` while building its MRT basis, and `tensorlbm.cumulant` called `np.linalg.matrix_rank` while building its raw-moment basis. Both calls now use `linalg_safe.rank_f64`; the existing verified `inverse_f64` path is retained.

## 1. Case and parameters

- Lattice: D3Q27, 27 populations.
- Matrices: 27×27 D3Q27 MRT basis and 27×27 cumulant raw-moment basis.
- Collision: `collide_cumulant_geier_d3q27`, `tau=0.8`.
- Grid: `[2, 3, 4]` (z, y, x), float64.
- Deterministic non-equilibrium perturbation amplitude: `1e-4`.
- Acceptance tolerance: `1.0e-12` for rank residuals, conservation drift, and control/no-LAPACK relative differences.

## 2. Method

1. Start separate control and fault-injected Python processes.
2. In the fault-injected process, replace all public LAPACK entry points with counted exceptions before importing `tensorlbm.cumulant`.
3. Import the full D3Q27 cumulant chain and evaluate both matrix inverses with two-sided identity residuals.
4. Run the deterministic collision and measure mass and momentum conservation.
5. Compare control and fault-injected inverse matrices and collision outputs by relative L2 difference.
6. Validate the JSON report and mutate rank, residual, conservation, fallback-count, and comparison fields to confirm fail-closed behavior.

## 3. Numerical results

| Mode | Check | Rank / mass drift | Two-sided residual / momentum drift |
|---|---|---:|---:|
| control | d3q27_mrt | 27 | 4.770e-15 |
| control | cumulant_moment | 27 | 1.998e-15 |
| no-LAPACK | d3q27_mrt | 27 | 4.770e-15 |
| no-LAPACK | cumulant_moment | 27 | 0.000e+00 |
| control | collision mass drift | 4.353e-16 | 4.391e-15 |
| no-LAPACK | collision mass drift | 4.353e-16 | 4.729e-15 |

Control/no-LAPACK relative differences:

| Quantity | Relative difference | Gate |
|---|---:|---:|
| D3Q27 MRT inverse | 0.000e+00 | ≤ 1.0e-12 |
| Cumulant moment inverse | 5.396e-16 | ≤ 1.0e-12 |
| Collision output | 4.916e-16 | ≤ 1.0e-12 |

Fault-injection accounting: `torch.linalg.matrix_rank` calls = 4, `numpy.linalg.matrix_rank` calls = 0, `torch.linalg.inv` calls = 1, `numpy.linalg.inv` calls = 1. The nonzero Torch/NumPy inverse counts prove the fallback path was exercised; the zero NumPy rank count proves the direct module-level dependency is gone.

## 4. Figures

No field cloud or convergence curve is included because this is an import/linear-algebra portability test, not a flow-field accuracy study. The evidence JSON contains the full inverse matrices and collision output values for independent recomputation.

## 5. Reproduction and checks

```bash
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_2256_86_cumulant_no_lapack.py --output docs/theme-siteadapt-1229-2256-86/theme-siteadapt-1229-2256-86_evidence.json --pretty
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1229_2256_86_cumulant_no_lapack.py
PYTHONPATH=$PWD/src pytest -q tests/test_cumulant_d3q27_geier.py tests/test_d3q27.py tests/test_d3q27_cumulant_reference_invariants.py tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py tests/test_theme_siteadapt_1229_2214_54_no_lapack_smoke.py
```

Observed: smoke `PASS` with 8 passed, 0 failed, 0 skipped; new tests 16 passed; related regression tests 115 passed.

## 6. Error judgment and limitations

- All matrix residuals, conservation drifts, and control/no-LAPACK differences are below `1e-12`, hence below the 3% accuracy threshold by a wide margin.
- No experimental reference is applicable: the baseline is the same deterministic computation with LAPACK enabled.
- The test injects failures into public LAPACK entry points; it does not claim to test every possible broken binary wheel.
- Only the D3Q27 cumulant import chain is covered. Other optional modules may still import LAPACK lazily.
- Independent review: pending.
