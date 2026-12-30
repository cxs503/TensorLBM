# X121 — three-axis phase completeness audit of X94

## Scope and independence

- Replayed the X94 y/z grids at L=40 and L=60 with an independent vectorised exposed-face walk.
- Enumerated all 512 three-axis phases at each length; the x=0 slice is the X94 two-axis grid.
- Shared inputs: production bare-hull mask builder and X01 analytic area/volume/profile.
- No solver step, force history, C_T, stationarity result, or remote job was used.

## Reproduction

- X94 phase rows reproduced: 128.
- Maximum relative difference: 1.998e-15 (gate 1e-12).
- Three-axis rows: 1024.
- X04 L=40 three-axis rows reproduced: 512; maximum relative difference 1.554e-15.

## Per-length minimax result

| L | X94 2D best (x,y,z) | 2D worst | 3D best (x,y,z) | 3D worst | improvement | phase changed |
|---:|---|---:|---|---:|---:|---|
| 40 | (0.0, 0.125, 0.375) | 0.036647280 | (0.375, 0.0, 0.5) | 0.033214609 | 0.003432671 | True |
| 60 | (0.0, 0.25, 0.25) | 0.009152294 | (0.75, 0.25, 0.625) | 0.008341137 | 0.000811157 | True |

## Predeclared magnitude result

- Lengths meeting the predeclared 0.001 improvement gate: [40.0].
- Lengths missing that gate: [60.0].
- Robust-phase challenge supported: True.
- The original acceptance is not met when any listed length misses the gate; no threshold was changed after inspection.

## Cross-length robust phase

- X94 reference phase: (0.0, 0.375, 0.125); rank among 512 three-axis candidates: 35.
- Best three-axis phase by absolute worst error: (0.125, 0.125, 0.625).
- Best three-axis phase by maximum regret: (0.125, 0.125, 0.625).
- Worst-error improvement versus X94: 0.003184635.

## Gates

- `x94_reproduction`: True.
- `x04_reproduction`: True.
- `grid_completeness`: True.
- `all_finite`: True.
- `two_length_improvement`: False.
- `two_length_phase_change`: True.
- `robust_phase_change`: True.
- `robust_improvement`: True.

## Interpretation and limits

- Disposition: partial support: the three-axis robust phase improves on X94, but the predeclared per-length magnitude is falsified at L=60.
- The result challenges completeness of the X94 recommendation, not its arithmetic on the frozen y/z grid.
- A best sampled phase is not proven to be the continuous global optimum.
- No hydrodynamic improvement is claimed; a solver experiment would be required to translate geometry changes into C_T.
- Status: pending independent review.

## Reproduction commands

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x121_three_axis_phase_audit.py --out docs/suboff_accuracy/X121_three_axis_phase_audit.json --md docs/suboff_accuracy/X121_three_axis_phase_audit.md
PYTHONPATH=src:. python3 tools/suboff_accuracy/x121_three_axis_phase_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x121_test_three_axis_phase_audit.py
```
