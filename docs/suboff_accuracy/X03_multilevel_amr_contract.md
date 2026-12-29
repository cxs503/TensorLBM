# X03 multi-level 2:1 D3Q27 nested-interface contract

## Scope and method

This report composes the existing fixed 2:1 D3Q27 face-exchange and temporal-reflux
primitives over a chain of nested patches.  Each level has six planar interfaces and
two fine substeps per coarse step.  Deterministic nonuniform positive face states are
used; uniform equilibrium alone is not accepted as evidence.  No flow solver is run.

- Levels: 4
- Transfer cycles per face: 64
- Root extent: 16 x 16 x 16
- Refinement ratio: 2:1
- Arithmetic: float64
- Tolerance: 1.0e-12

## Results

| level | partition | roundtrip max | corrected flux max | owner mass corr | min population | L1 growth | pass |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | True | 3.553e-15 | 3.553e-15 | 0.000e+00 | 1.477337e-03 | 0.902434926608 | True |
| 2 | True | 3.553e-15 | 3.553e-15 | 0.000e+00 | 1.477337e-03 | 0.902434926608 | True |
| 3 | True | 3.553e-15 | 3.553e-15 | 0.000e+00 | 1.477337e-03 | 0.902434926608 | True |
| 4 | True | 3.553e-15 | 3.553e-15 | 0.000e+00 | 1.477337e-03 | 0.902434926608 | True |

## Error decision

- Overall contract pass: **True**
- Levels passed: **4/4**
- Worst directional exchange contract error: **3.553e-15**
- Worst corrected coarse/fine flux difference: **3.553e-15**
- Worst owner-correction mass residual: **0.000e+00**
- Minimum population: **1.477337e-03**
- Worst 64-cycle L1 growth: **0.902434926608**

The declared 1e-12 conservation tolerance is met for every level.

## Limitations

- This is a transfer-level stability check, not a CFD stability or grid-convergence result.
- No SUBOFF C_T, stationarity metric, or experimental-reference comparison is produced.
- The check covers fixed 2:1 D3Q27 interfaces; it does not exercise dynamic patch changes,
  wall models, collision kernels, or multi-node execution.
- Independent review remains pending.
