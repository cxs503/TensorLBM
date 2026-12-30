# Mixed-VJP overhead evidence: independent adversarial audit

## 1. Case introduction

The reviewed artifact is the T05 same-process A/B benchmark for a `4 x 19`
FP64 constant left matrix and a `19 x 4096` FP64 state. Its archived result
is cited by the AD fast-path guide as an 8.09% wrapper-overhead reduction.
The engineering question is whether that evidence is reproducible and safe
to reuse for differentiable SUBOFF shape-optimization cost decisions.

## 2. Method

The audit recomputes every summary and gate value from raw samples, probes
double-backward behavior of the actual old implementation and the benchmark
baseline, runs seven cumulative optimization ablations in one process with
rotating order, and executes eleven predeclared evidence mutations against
the old report generator and the new strict gate.

## 3. Recomputed results

- Raw metric samples: 63/63.
- Summary statistics: 27/27.
- Maximum relative difference: 2.006e-16
  (gate <= 1e-12).
- Archived strict-gate errors before mutation: 0.

### Behavioral equivalence

| implementation | double backward | first-order bitwise vs old | max abs diff |
|---|---:|---:|---:|
| actual_preoptimization | False | True | 0.000e+00 |
| benchmark_legacy | True | True | 0.000e+00 |
| current_production | True | True | 0.000e+00 |

### Optimization attribution

| scope | total median (us) | reduction vs benchmark legacy | delta vs previous (us) |
|---|---:|---:|---:|
| actual_preoptimization | 619.980 | -1.08% | 6.642 |
| benchmark_legacy | 613.337 | 0.00% | -6.642 |
| current_production | 563.550 | 8.12% | 6.846 |
| plus_autocast_guard | 582.468 | 5.03% | -30.870 |
| plus_cached_transpose | 587.880 | 4.15% | 5.412 |
| plus_implicit_cast | 556.704 | 9.23% | -5.274 |
| plus_linear_layout | 561.978 | 8.37% | -25.901 |

### Fresh same-workload reproduction

- Observed reduction: 10.28%.
- Predeclared gate: True.
- Maximum raw-sample recomputation difference: 2.056e-16.

### Test evidence

- New audit suite: 19 passed, 1 warning in 3.72s
- Related regression suite: 77 passed, 1 warning in 6.40s
- Strict archived and fresh checks: exit code 0 for both.

### Mutation results

- Old report generator false accepts: 11/11.
- Strict gate rejections: 11/11.

## 4. Figure

No field cloud is applicable: this is a software performance audit, not a
flow simulation. The numerical comparison is the tabulated same-job A/B
measurement; the final progress report includes a generated timing figure.

## 5. Findings and limitations

- **high** Benchmark baseline is not behaviorally equivalent. The benchmark legacy permits double backward while the actual pre-optimization @once_differentiable implementation rejects it; first-order bitwise parity does not remove this semantic difference.
- **high** The old report generator is not an evidence gate. It false-accepted 11/11 predeclared corruptions, including a failed gate and a 20% smoke gradient error rendered with a passing/<3% claim.
- **medium** The historical reduction is not isolated wrapper overhead. The cumulative ablation changes both Python work and the CPU product layout; the linear-layout step changed median total time by -25.901 us. The archived 8.09% must therefore be labeled a combined implementation delta unless an ablation-specific claim is made.
- **medium** Archived arithmetic is internally reproducible. All 63 raw metric samples and 27 summary statistics recompute with maximum relative difference 2.006e-16; the defect is provenance/behavior/gating, not sample arithmetic.

Checks not run: full repository suite, accelerator execution, production-size
SUBOFF grids, and independent cross-model review. Timing is specific to the
recorded workload and CPU runner; it is not a physical validation result.

## 6. Error judgment

- Internal archived-evidence maximum relative difference: 2.006e-16;
  this is below 3%.
- Physical-error `<3%`: not applicable; no experimental or analytical
  physical reference is used. The reference here is the archived raw sample
  bundle and the exact historical implementation, with the qualifications above.
- Disposition: **request changes** to the evidence contract before the 8.09%
  number is reused as a like-for-like wrapper-overhead claim. Implementation
  correctness and engineering acceptance remain pending independent review.
