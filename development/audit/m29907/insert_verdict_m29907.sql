-- m29907 board-audit verdict for m29898 (XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI)
-- Level: L4 (benchmark verification: complete case + error analysis + reproducible)
-- Evidence: all pointers verified by independent re-run / grep / sha256

INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
  'TensorLBM',
  'm29898 XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI',
  29907,
  4,
  '{
    "impl_files": {
      "src/tensorlbm/boundary/boundaries.py": {
        "symbols": ["zou_he_inlet_pressure@L119-158", "zou_he_outlet_pressure@L160-193", "apply_zou_he_pressure_channel_boundaries@L354-383"],
        "sha256": "486f0127362b510cf4c737e77cede35edf99851217e46f6d4a405ace76a14fe2",
        "non_placeholder": true
      },
      "src/tensorlbm/__init__.py": {
        "sha256": "fbdac6dc90a258b19cd9e653696005159c95178c97410853b266ce31f05603f9",
        "non_placeholder": true
      }
    },
    "entry": "xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/run_xval.py (145 lines, 3 defs)",
    "run_artifacts": {
      "path": "docs/m29898/evidence/results.json",
      "sha256": "03fac593a791109f598e6883a78b7a7340f85a4e68d57f53da9e3c84eac42339",
      "verified": "byte-identical to case.json/verdict.json claim; re-run via repro_cmd reproduced same values"
    },
    "tests": "tests/test_zou_he_channel_reconstruction.py -> 6 passed (pytest, verified)",
    "integration_callers": {
      "app/backend/services/generic_run.py": "zou_he_outlet_pressure@L32,199,376 (grep verified)",
      "app/backend/schemas/solver.py": "zou_he@L15,57",
      "tests/test_zou_he_channel_reconstruction.py": "zou_he_inlet_pressure@L25,66; zou_he_outlet_pressure@L27,85,98,116"
    },
    "benchmark": {
      "ref": "analytic Poiseuille u_max=3.418079e-03 (Zou & He 1997)",
      "got": {"dp_max": 0.040395, "mass_err": 4.0668598734700266e-07, "l2_error": 1.368518e-04},
      "tolerance": "dp_max<15%, mass_err<1% (tensor_benchmark_cases)",
      "within_tolerance": true
    },
    "repro_cmd": "python3 docs/m29898/run.py (verified: exit 0, PASS, dp_max=0.040395, mass_err=4.067e-07)",
    "external_anchor": "XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI (tensor_benchmark_cases: Zou/He Pressure-Driven Channel Flow, dp_max<15%, mass_err<1%)"
  }'::jsonb,
  'board-audit'
);
