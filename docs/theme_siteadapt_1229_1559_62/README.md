# FP64 eager versus GEMM observable equivalence

## Decision and hypothesis

**Decision:** whether the split and packed GEMM D3Q19 BGK paths can be treated as
numerically equivalent to the eager production path for multi-step observables.

**Hypothesis:** with identical FP64 initial populations, geometry, relaxation time
and step count, the maximum relative difference in every sampled drag coefficient
and kinetic-energy value is at most `1e-10`. The same threshold is applied to the
final population field.

## Case

| Item | Value |
|---|---|
| Lattice | D3Q19 |
| Grid `(nz, ny, nx)` | [8, 10, 20] |
| Steps | 20 |
| Relaxation time | 0.8 |
| Density | 1.0 |
| Uniform inlet speed | 0.08 |
| Soft sphere radius | 2.3 |
| Soft epsilon | 0.02 |
| Deterministic seed | 23 |
| Arithmetic | float64 |

The initial state is uniform equilibrium plus deterministic off-equilibrium noise.
All paths use the same initial tensor object and the same soft geometry.

## Method

1. Run the eager `differentiable_step` path and collect post-stream/pre-bounce-back
   probes for all 20 steps.
2. Run `differentiable_step_gemm` in `split` and `packed` forms with the same case.
3. At every probe compute signed lattice-unit drag coefficient
   `C_D = Fx / (0.5*rho0*U^2*pi*r^2)` and fluid kinetic energy
   `E = 0.5*sum(w*rho*|u|^2)`.
4. Compare each history and the final population field against eager using the
   predeclared maximum relative-difference threshold `1e-10`.
5. Fail closed on non-finite values, shape mismatch or any threshold violation.

This is a numerical-equivalence test. `C_D` is a lattice-unit normalized observable,
not a physically calibrated drag prediction.

## Results

All values below are read directly from `results.json`.

| GEMM form | max rel `C_D` | max rel energy | max rel final state | pass |
|---|---:|---:|---:|---|
| split | 1.442e-15 | 1.989e-16 | 5.698e-15 | True |
| packed | 1.259e-15 | 2.209e-16 | 5.698e-15 | True |

The top-level gate is `all_pass = True`. The injected-error unit test
also confirms that the difference metric rejects a perturbation above the threshold.

## Reproduction

From the repository root:

```bash
PYTHONPATH=src python benchmarks/theme_siteadapt_1229_1559_62_gemm_consistency.py \
  --out docs/theme_siteadapt_1229_1559_62/results.json --threads 1
PYTHONPATH=src python -m pytest -q tests/test_theme_siteadapt_1229_1559_62_gemm_consistency.py
```

## Limitations and review status

- The case is intentionally microscopic and CPU-only; it does not establish
  large-grid performance or physical drag accuracy.
- Only FP64 is covered by the `1e-10` contract. FP32 has a different rounding
  regime and is not claimed here.
- The final-state SHA-256 values differ because bitwise equality is stronger than
  the declared relative-error contract; the quantitative final-state check passes.
- Independent review: pending.
