# LBM-CAVITY-RE1000-GHIA

**Status: PASS (m33322, round 2).**

D2Q9 regularised-BGK lid-driven cavity at Re=1000, compared with Ghia,
Ghia & Shin (1982), *J. Comput. Phys.* 48, 385–412, Table II.

## Reproduce

```bash
PYTHONPATH=src python benchmarks/LBM-CAVITY-RE1000-GHIA/run.py \
  --nx 65 --ny 65 --Re 1000 --steps 30000 \
  --out runs/cavity_re1000_nx65

PYTHONPATH=src python benchmarks/LBM-CAVITY-RE1000-GHIA/run.py \
  --nx 129 --ny 129 --Re 1000 --steps 60000 \
  --out runs/cavity_re1000_nx129
```

`--steps` is the minimum run length. The runner continues to a maximum
interior velocity residual below `1e-4`, with a hard cap of 200000 steps.
The lattice lid velocity is selected automatically at fixed physical Re:
`0.07` on 65² (tau `0.51365`) and `0.06` on 129² (tau `0.52322`).

## Acceptance gates

- finite solution;
- `|u(0.5,0.5) - (-0.0608)| < 0.01`;
- `|v(0.5,0.5) - 0.02526| < 0.01`;
- u centre-line RMSE / U_lid `< 0.05`;
- maximum absolute centre-line deviation `< 0.05 U_lid`;
- steady-state residual `< 1e-4`;
- both grids pass and the 129² result improves the 65² RMSE and maximum
  deviation.

Solid bounce-back nodes are masked before scoring, and Ghia stations are
mapped with the same recipe wall planes used by the boundary conditions.
The R1 `18.44%` failure was a solid-node/post-processing and coordinate-map
defect, not a thin-shear-layer failure.

Final evidence and the six-section report are in `docs/m33322/`.
