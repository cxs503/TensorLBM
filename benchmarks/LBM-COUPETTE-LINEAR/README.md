# LBM-COUPETTE-LINEAR

Plane Couette flow between two parallel plates (lower stationary, upper moving at
`U_lid`), D2Q9 BGK, half-way bounce-back with Ladd moving-wall injection.
Metric: linear steady velocity profile vs analytic `u(y) = U_lid * (y - 0.5) / H_eff`
(`H_eff = ny - 2`, effective walls at `y = 0.5` and `y = ny - 1.5`).

## Files

| file | role |
|---|---|
| `case.json` | benchmark spec from the design ticket + reference-value audit (`ref_audit`) |
| `run.py` | one-click entry (spec command below); options `--init analytic\|zero`, `--dtype float32\|float64`, `--avg-steps` |
| `independent_check.py` | IC independence, grid convergence, float32/float64 mass drift, population-based stress cross-check |
| `results.json` | raw output of the spec run (zero hand copy into verdict/report) |
| `results_independent.json` | raw output of `independent_check.py` |
| `verdict.json` | machine verdict (`mission_id=33728`, `round=2`) |

## Reproduce

```bash
OMP_NUM_THREADS=4 PYTHONPATH=src python3 benchmarks/LBM-COUPETTE-LINEAR/run.py \
    --nx 32 --ny 32 --U_lid 0.1 --tau 0.8 --steps 2000 --out runs/couette_linear.json
OMP_NUM_THREADS=4 PYTHONPATH=src python3 benchmarks/LBM-COUPETTE-LINEAR/independent_check.py \
    --out runs/couette_independent.json
OMP_NUM_THREADS=4 PYTHONPATH=src python3 -m pytest -q \
    tests/test_couette_linear_benchmark.py tests/test_couette_linear_verdict.py
```

## Result (mission 33728, R2)

PASS — max pointwise profile relative error 2.61e-4 (0.026%) <= 2% tolerance;
slope and wall shear stress match analytic to 1.65e-7; population momentum-flux
stress estimate matches to 1.5e-6 and is flat in `y` to 5.0e-4.

Reference audit: the design ticket's `tau_w = 0.000444` assumed `nu = 0.1333`,
inconsistent with its own `tau = 0.8` (`nu = (tau-0.5)/3 = 0.1`); audited value is
`0.0003333` (`Re = 30.0`, not 22.5). See `case.json::ref_audit` and `verdict.json::notes`.

Sensitivity: from a uniform-rest IC the profile needs ~8000 steps to relax below
0.05% (2000 steps from rest: 19.9%; diffusion timescale `H^2/(pi^2 nu) = 912` steps),
so the spec's 2000 steps are sufficient only with the analytic-ramp IC. Grid
convergence H=30/50/70: max rel error 2.61e-4 / 1.83e-4 / 1.47e-4 (monotone).

Report: platform `/tensor/reports` id 35502 (mission 33728); markdown and figures in `docs/m33728/`.
