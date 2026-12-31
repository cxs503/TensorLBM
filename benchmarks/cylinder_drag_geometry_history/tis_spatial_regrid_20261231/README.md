# TIS cylinder time convergence and spatial diagnostic, 2026-12-31

Real CPU continuation of the corrected BFL cylinder at Re=100, U=0.08, periodic z with one plane.
D10 completed 20,000 steps; the predeclared last 8,000 samples show time-stationary drag and wake but Cd=1.46655 (8.63% off Henderson reference). D12 completed 15,000 steps; Cd=1.30691 (3.19% error) is **not** admissible because drag and wake have not stabilized (half-window drag drift 10.14%, lift RMS drift 179.32%). Both are rejected by the unchanged total admission gate. Independent checkpoint audits and lossless FP64 histories are included. See prior wake-evidence directory for backend migration provenance and raw history decoder/verifier; the new archives contain full histories, not rounded statistics.

D20 is an exploratory uniform spatial contrast, not an eight-level AMR result or independent grid convergence. The new 2:1 remesh excludes solid donors, transfers locally interpolated density and momentum, rescales nonequilibrium with the existing AMR helper, and freezes target solid populations. It does not claim exact integral mass conservation across changed solid geometry. The initial state contains no force history or elapsed time; a fresh 4000-step relaxation is required. The grid/domain acceptance tools refuse remeshed runs as independent spatial evidence. The target has 400x400x1 nodes, radius 10, equal physical domain, sponge and CV scaling. The initial state manifest records the measured transfer errors and source digest; long-time result is not yet available.

Reproduce the initial state using the exact checkpoint digest recorded in D20-initial-manifest.json:
```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=benchmarks/cylinder_drag_geometry_history/tis_spatial_regrid_20261231
python "$P/build_regrid.py" --source D10-extended/checkpoint.pt --output D20/initial.pt --manifest D20/initial-manifest.json
python examples/cylinder_bfl_cv_validate.py --device cpu --bfl-backend sparse_stationary --nx 400 --ny 400 --nz 1 --radius 10 --reynolds 100 --lattice-speed .08 --collision-model planar_cumulant_d2q9 --steps 20000 --warmup-steps 4000 --ramp-steps 0 --sponge-width 40 --cv-margin 16 --statistics-window-steps 16000 --minimum-shedding-cycles 8 --initial-state D20/initial.pt --checkpoint D20/checkpoint.pt --checkpoint-interval 500 --output D20/result.json
```
Source checkpoints are retained locally; this PR includes raw forces and audit hashes, not full binary population checkpoints. The 109-test local CPU regression passed; GitHub CI is a separate pending gate. No SUBOFF admission or physical AMR cylinder admission is claimed.

## D12 completed long continuation
D12 25,000 steps with the fixed final 10,000 samples: Cd=1.4722186319801644, reference error 9.0532378329%, St=0.17133919758 (4.4751% error), drag half-window drift 0.27874%, drag linear trend 0.58019%, wake amplitude drift 0.25372%, wake frequency drift 0.08776%, 11.4226 cycles. Independent audit agrees: all gates except 5% Cd target pass. The 15,000-step 3.19% apparent drag error was transient, not physical acceptance. The complete lossless FP64 history and migration-checked independent audit are included. D10 and D12 had identical lattice-unit CV and sponge widths, not identical physical widths; their two points do not establish formal grid convergence. D20 contrast scales those lengths but is warm-started and cannot establish independent grid convergence by itself.
