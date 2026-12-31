# TIS cylinder restart integrity and stationary sparse BFL, 2026-12-31

Scope: preserve the corrected BFL wall law from #4590 during restart and
convergence admission; reuse the existing sparse BFL link kernels after wall
activation. No physical thresholds changed. Moving-wall ramp always uses
the corrected dense path. The sparse route is opt-in and CI exercises it
after dense/sparse regression. The geometry is interior in x/y and periodic z.

Old cylinder checkpoints and convergence evidence lack the wall-law
identifier. Reject these from the current restart/physical promotion contract;
do not silently stamp them. The pre-existing local long runs are continued
with their original, confirmed corrected source (#4590); the archived
partial checkpoint diagnostics are explicitly non-admitted, and not new
contract records. Existing evidence is historically preserved.

The real CPU 100-step equivalence cases at Re100 use D10 and D12, a 20D x 20D
domain, planar cumulant in D3Q19 storage, a 20-step moving-wall ramp, and
80 force samples. Final populations, control-volume drag, BFL drag and
lift histories are bitwise equal across dense and sparse. Hashes and
individual reports are archived. Elapsed times are diagnostic because other
CPU solves were running concurrently, not industrial scaling measurements.
No drag or Strouhal reference gate is claimed by these 100-step cases.

Run:
```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/cylinder_drag_geometry_history/tis_restart_sparse_20261231/verify_sparse_cpu.py --out outputs/tis-sparse-cpu
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_cylinder_bfl_control_volume.py tests/test_tis_bfl_moving_wall.py tests/test_bfl_sparse.py tests/test_bfl_suboff.py tests/test_bfl_momentum_conservation.py tests/test_bfl_common_consolidation.py tests/test_cylinder_grid_convergence.py tests/test_cylinder_domain_convergence.py
```

99 tests passed: real uninterrupted vs resumed trajectory equality,
reject old wall-law metadata, invalid schema/step, shape, dtype, nonfinite
populations, missing/nonfinite force samples, old convergence records, and
dense/sparse parity for one and three periodic z planes. The partial long-run
D10 has 2000 actual force samples at step6000; D12 at step4000 has not entered
its statistics window. Neither is admitted. D10 short-window Cd=1.256921568
and St=0.120099 are not converged; no SUBOFF or AMR-cylinder claim.

A separate source-verified copy of the D10 step6000 checkpoint was advanced
40 more steps with each backend. All four state/history tensors were again
bitwise equal; evidence is in evolved-D10-comparison.json. Copies were
explicitly version-tagged only in this controlled comparison of known
corrected source; original checkpoint and ongoing dense trajectory were untouched.
