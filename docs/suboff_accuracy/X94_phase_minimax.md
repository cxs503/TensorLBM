# X94 - robust multi-objective SUBOFF axis-phase audit

## Scope and independence

- Independently reimplemented the phase geometry measurement and reproduced all 128 X91 grid rows at L=40/120 across four metrics.
- Enumerated the full 8 x 8 y/z phase grid at L=40/60/120/180/240 (320 phase points).
- Objective: minimize the worst absolute relative error across volume ratio, midbody radius ratio, and projected-area ratio.
- Shared with X01/X91: production mask, analytic profile derivative, and archived analytic area/volume references.
- No solver step, force history, C_T, stationarity result, or remote job is used.

## Predeclared gates

| gate | result | key number |
|---|---|---:|
| X91 reproduction <= 1e-12 | True | 0.000e+00 |
| 320 phase points | True | 5 x 64 |
| >= 3 counterexample lengths | True | 4 |
| >= 2 improvements >= 0.001 | True | 3 |
| no joint pass at L=40/60 | False | 20 |
| all metrics finite | True | true |

Acceptance gates passed: **True**. Full preregistered hypothesis supported: **False**.
The failed `no_joint_pass_L40_L60` prediction is retained as a falsified sub-hypothesis; it is not rewritten.

## Length-specific minimax result

Errors are absolute relative errors; improvement is reported in percentage points (pp).

| L | baseline worst | baseline dominant | best phase | best worst | improvement (pp) | joint passes | Pareto size |
|---:|---:|---|---|---:|---:|---:|---:|
| 40 | 0.046474658 | area_proj_ratio | (0.375, 0.125) | 0.03664728 | 0.982738 | 0 | 6 |
| 60 | 0.0091522937 | volume_ratio | (0.25, 0.25) | 0.0091522937 | 0 | 20 | 18 |
| 120 | 0.0023532076 | area_proj_ratio | (0.375, 0.375) | 0.0014989177 | 0.085429 | 45 | 11 |
| 180 | 0.0049409122 | volume_ratio | (0.25, 0.125) | 0.0012357063 | 0.370521 | 49 | 9 |
| 240 | 0.0023530891 | volume_ratio | (0.375, 0.375) | 0.00069221189 | 0.166088 | 49 | 18 |

## Cross-length robust phase

- Best by absolute worst error: `[0.375, 0.125]`, worst error `0.03664728`.
- Best by maximum regret: `[0.375, 0.125]`, maximum regret `0.0077217097`.
- Quarter-cell ranks `13/64` by absolute worst error and `9/64` by maximum regret.

## Disposition

**request changes to the universal quarter-cell recommendation; low-resolution joint-pass prediction falsified.**

The result is a geometry-only decision aid. It does not establish a hydrodynamic drag error or a continuous global optimum.

## Interpretation limits

- The 8 x 8 grid is finite; the best sampled phase is not proven to be the continuous global optimum.
- Geometry ratios are deterministic voxel accounting, not hydrodynamic errors.
- Projected area is the normal-corrected estimator; staircase face-count area is reproduced but not optimized because it has a known nonzero asymptotic bias.
- No pressure/friction decomposition is used.
- Status: pending independent review.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x94_phase_minimax.py --out docs/suboff_accuracy/X94_phase_minimax.json --md docs/suboff_accuracy/X94_phase_minimax.md
PYTHONPATH=src:. python3 tools/suboff_accuracy/x94_phase_minimax.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x94_test_phase_minimax.py
```
