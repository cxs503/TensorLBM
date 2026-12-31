# TIS cylinder wall-traction diagnostic (2026-12-31)

Ownership: TensorLBM solver-local diagnostics, not a new platform contract.
Goal: distinguish a potential pressure/shear discrepancy from an erroneous
force observer without tuning the CFD to reference drag. New optional
postprocessor does not change the time integrator, BFL, CV, or any admission
threshold. Stationary planar cylinder only. Analytic-circle radial probes
are more than sqrt(2) cells outside the wall; all four interpolation donors
must be fluid. Pressure (rho/3) is linearly extrapolated; velocity normal
derivative uses a no-slip quadratic through the two samples. Integrate
pressure, tangential shear, and an **estimated incompressible normal viscous
term** separately. This is a low-order macroscopic diagnostic, not an
independent exact kinetic force decomposition, especially at coarse diameter.

Manufactured constant pressure and angular pressure/radial shear tests pass
(32 tests including related cylinder/CV regression). Four actual checkpoints:
D10 at step 20000, D12 at 25000, D20 at 5500 and 6000. The closest probes
estimate pressure Cd 1.0432, 1.0338, 0.9949, 1.0080; tangential shear
0.2354, 0.2639, 0.3053, 0.3067 respectively. Total surface reconstruction
underestimates the instantaneous kinetic force by 3.14–10.82% across
the tested snapshots/offsets; no offset meets a 1% closure target. Since
the fields and kinetic force are at slightly different discrete time levels
and the phase differs, these cannot be compared as time-averaged reference
drag components. They **do not** isolate the cause of kinetic Cd bias.
Retain the kinetic CV/BFL observers. Next: independent resolved stress
reconstruction/phase-averaged comparison and controlled resolution/domain
sensitivity; no drag correction fitted to the reference.

D20 fixed 20000-step target, 16000-step statistical window: at step 6000,
only 2000 samples and 1.18 estimated shedding cycles. Partial Cd=1.437025,
BFL Cd=1.43702516, drag difference ~1.1e-5% but completion and wake gates
fail. Raw FP64 histories and partial audit are included; D20 is a uniform,
warm-started exploratory grid, not eight-level AMR or formal grid convergence.

Reproduce the snapshot audit with the exact checkpoint hashes recorded in
actual-snapshots.json:
```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/cylinder_drag_geometry_history/tis_surface_diagnostic_20261231/audit_surface.py --checkpoint D10-extended/checkpoint.pt --checkpoint D12-extended/checkpoint.pt --checkpoint D20/diagnostic-step5500.pt --checkpoint D20/diagnostic-step6000.pt --out actual-snapshots.json
```
Checkpoints are retained locally, not uploaded as binary files. The independent
raw-history verifier in tis_wake_evidence_20261231 verifies the archived D20
force samples. No GPU or SUBOFF validation is claimed.
