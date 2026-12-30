# No-LAPACK post-processing fallbacks

## 1. Case introduction
The target wheel may omit LAPACK-backed torch routines.  The λ₂ vortex diagnostic and the 2D/3D forced-oscillation added-mass estimators previously called those routines directly.  Added-mass and damping estimates feed seakeeping motion-response and RAO error budgets; λ₂ is a shared three-dimensional flow diagnostic.

## 2. Method
The implementation keeps the LAPACK path as the default and adds elementary-torch fallbacks.  Symmetric 3×3 eigenvalues use cyclic Jacobi rotations.  The two-column least-squares problem uses a one-sided Jacobi SVD and a minimum-norm pseudoinverse.  Fixed-seed comparisons use identical inputs and the LAPACK outputs as the control.

## 3. Results
| metric | observed | threshold |
|---|---:|---:|
| legacy no-LAPACK runtime failures | 3/3 | 3/3 reproduced |
| λ₂ fields | 8 | 8 |
| λ₂ max scale-relative difference | 4.738e-07 | 1.0e-05 |
| added-mass fits | 100 | 100 |
| added-mass max relative difference | 1.227e-06 | 1.0e-05 |
| float32 eigenvalue max relative difference | 2.935e-07 | 1.0e-05 |
| float64 eigenvalue max relative difference | 6.328e-16 | 1.0e-12 |
| extreme-scale least-squares max relative difference | 1.617e-15 | 1.0e-12 |
| rank-deficient least-squares max relative difference | 2.003e-07 | 1.0e-05 |

## 4. Figures
No physical field figure is included because this task measures backend compatibility, not a physical flow result.  The numerical comparison table and raw JSON records are the relevant evidence.

## 5. Notes and limitations
The fallback is intentionally limited to symmetric 3×3 eigenvalues and two-column least squares.  It does not replace general LAPACK functionality.  Rank-deficient least squares returns a finite minimum-norm solution; non-finite inputs are rejected.  The checks are deterministic correctness checks, not timing benchmarks.  On ill-conditioned float32 designs, the float64-internal fallback can differ from a float32 LAPACK backend; the fixed added-mass suite uses well-conditioned designs.

## 6. Error judgment
All recorded implementation differences are below the predeclared thresholds and therefore below 3%.  This answers only the compatibility question; independent engineering acceptance is not_run and no physical accuracy claim is made.

## Reproduction
```text
PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1325_95_postprocess_no_lapack.py --bundle docs/theme-siteadapt-1230-1325-95
PYTHONPATH=src pytest -q tests/test_theme_siteadapt_1230_1325_95_postprocess_no_lapack.py
```

Status: implementation complete, pending independent verification.
