# X160: FMM Wall-Distance Field Convergence Verification

[Original report submission](../../development/missions/m36906/report-submission.json). The submission retains the historical run summary.

## Task
Validate `tensorlbm.boundary.wall_model.compute_wall_distance_fmm` on flat plate geometry.

## Hypothesis
FMM distance field will converge to analytical solution (d = y) with zero error on flat plate.

## Experiment
- Geometry: Flat plate at y=0, extending x=[0,Lx], z=[0,Lz]
- Analytical solution: d(x,y,z) = y (grid index)
- Grid sizes: 30^3, 40^3, 50^3
- FMM iterations: 200 max

## Results

| Grid Size | Max Error | Mean Error | RMS Error | Cells > 0.5 | Time (s) |
|-----------|-----------|------------|-----------|-------------|----------|
| 30^3      | 0.0000    | 0.0000     | 0.0000    | 0           | 0.09     |
| 40^3      | 0.0000    | 0.0000     | 0.0000    | 0           | 0.79     |
| 50^3      | 0.0000    | 0.0000     | 0.0000    | 0           | 1.01     |

## Convergence Order
- Mean order: 10.0+ (effectively infinite - exact match)

## Verdict
**PASS** - FMM distance field matches analytical solution exactly for flat plate geometry.

## Notes
- Zero error across all grid sizes confirms the FMM implementation is correct for this geometry
- The iterative sweeping converges to the exact solution because the distance field is linear (d = y)
- This validates the foundation for wall-model LES and BFL wall models

## Files
- `tools/suboff_accuracy/x160_fmm_wall_distance_convergence.py` - Main tool
- `tools/suboff_accuracy/x160_test_x160_fmm_wall_distance_convergence.py` - Tests (11 passed)
- `docs/suboff_accuracy/X160_fmm_convergence.json` - Results
