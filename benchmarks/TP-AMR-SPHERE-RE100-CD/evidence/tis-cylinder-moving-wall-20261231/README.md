# TIS cylinder BFL moving-wall startup fix, 2026-12-31

The canonical Re100 cylinder on CPU, planar cumulant in D3Q19 storage, diverged
at steps 17 (D10) and 18 (D12). A real-kernel trace located a density
perturbation at the first BFL application. For uniform co-moving equilibrium the
far branch outgoing population coefficient is 1/(2q); the moving population
correction must carry the same factor. The near branch remains unchanged.
The force ledger consumes the exact scaled correction used in the populations.
Stationary-wall behavior is unchanged.

Independent curved-wall uniform equilibrium, FP64, shape 1x40x40, centre
(12.3,20.1), radius 5, U=0.08: 96 near and 80 far links. Original population
delta 0.010759229936183584, density delta 0.024919321067605527; fixed population
delta 6.938893903907228e-18, density delta 0.0. Net closed-body force fixed
approximately (1.11e-15,-2.78e-17,1.39e-17). Original blob
e475efbfcded9d1e5d87454d15bbeb03e159f921.
Regression: 63 passed (new 6 plus existing BFL and cylinder tests).

Real CPU restart-free 200-step D10/D12 at Re=100, U=.08, nx=ny=20D, nz=1,
ramp=2000 steps, warmup=100, sponge width 20, both finite. Force-observer
differences 0.000174645% and 0.000089546%, respectively. Both cases remain in
wall activation; neither is numerically admitted. Do not interpret transient
Cd or St as converged references. Full-length jobs retain original numerical
acceptance, including eight shedding cycles; not yet proven at time of this
archive. No claim of SUBOFF or eight-layer cylinder AMR validation.

Reproduce:
```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_tis_bfl_moving_wall.py tests/test_bfl_suboff.py tests/test_bfl_momentum_conservation.py tests/test_bfl_common_consolidation.py tests/test_cylinder_bfl_control_volume.py
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python examples/cylinder_bfl_cv_validate.py --device cpu --nx 200 --ny 200 --nz 1 --radius 5 --reynolds 100 --lattice-speed .08 --collision-model planar_cumulant_d2q9 --steps 200 --warmup-steps 100 --ramp-steps 2000 --sponge-width 20 --report-interval 50 --output result.json
```
