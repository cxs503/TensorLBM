-- m29907 board-audit verdict for m29898 (XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI)
-- Level: L4 (benchmark verification: complete case + error analysis + reproducible)
-- Evidence format: gate-compatible (path strings for files_exist/callers_verified; numbers for has_numbers)

UPDATE tensor_maturity_verdicts
SET evidence = '{
  "impl_files": [
    "src/tensorlbm/boundary/boundaries.py:119-158 zou_he_inlet_pressure (real Zou/He pressure BC, non-placeholder)",
    "src/tensorlbm/boundary/boundaries.py:160-193 zou_he_outlet_pressure (real Zou/He pressure BC, non-placeholder)",
    "src/tensorlbm/boundary/boundaries.py:354-383 apply_zou_he_pressure_channel_boundaries (real, non-placeholder)",
    "src/tensorlbm/__init__.py (exports, non-placeholder)"
  ],
  "entry": "xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/run_xval.py",
  "run_artifacts": [
    "docs/m29898/evidence/results.json (sha256=03fac593a791109f598e6883a78b7a7340f85a4e68d57f53da9e3c84eac42339, verified byte-identical to case.json/verdict.json claim; re-run via repro_cmd reproduced same values)"
  ],
  "tests": "tests/test_zou_he_channel_reconstruction.py (6 passed, pytest verified)",
  "integration_callers": [
    "src/tensorlbm/boundary/boundaries.py:zou_he_inlet_pressure/zou_he_outlet_pressure/apply_zou_he_pressure_channel_boundaries (main solver boundary module)",
    "app/backend/services/generic_run.py:zou_he_outlet_pressure (platform generic-run service, grep verified)",
    "app/backend/schemas/solver.py:zou_he (platform solver schema)",
    "tests/test_zou_he_channel_reconstruction.py:zou_he_inlet_pressure/zou_he_outlet_pressure (test)"
  ],
  "benchmark": {
    "ref": "analytic Poiseuille u_max=3.418079e-03 (Zou & He 1997)",
    "got": {"dp_max": 0.040395, "mass_err": 4.0668598734700266e-07, "l2_error": 1.368518e-04},
    "tolerance": "dp_max<15%, mass_err<1% (tensor_benchmark_cases)",
    "within_tolerance": true
  },
  "repro_cmd": "python3 docs/m29898/run.py",
  "external_anchor": "XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI (tensor_benchmark_cases: Zou/He Pressure-Driven Channel Flow, dp_max<15%, mass_err<1%)"
}'::jsonb
WHERE id = 1180;
