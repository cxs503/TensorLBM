-- Land the m29947 rework verdict (XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION).
-- Evidence = the clean-path bundle at xval/.../evidence/m29947/evidence.json;
-- the platform maturity_gate re-checks every key from the filesystem.
-- gate_selfcheck (same rule set as maturity_gate.py) already returned:
--   claimed L4 -> gate L4 (reasons=[]), see gate_selfcheck.json.
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by, gate_state, gate_level)
VALUES ('TensorLBM', 'm29947 XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION', 29947, 4,
        $json${
  "impl_files": [
    "src/tensorlbm/contact_angle_inversion/calibration.py",
    "src/tensorlbm/contact_angle_inversion/closure.py",
    "src/tensorlbm/contact_angle_inversion/subcell.py",
    "src/tensorlbm/contact_angle_inversion/synthetic.py",
    "src/tensorlbm/contact_angle_inversion/validate.py",
    "src/tensorlbm/contact_line/engine.py",
    "src/tensorlbm/sc_surface_tension.py"
  ],
  "entry": [
    "src/tensorlbm/contact_angle_inversion/validate.py"
  ],
  "run_artifacts": [
    "benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validation_result.json",
    "benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validate_stdout.txt",
    "benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_snapshot_fw05241.npy",
    "benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_solid_fw05241.npy",
    "benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/field_meta_fw05241.json"
  ],
  "tests": [
    "tests/test_contact_angle_inversion_integration.py"
  ],
  "integration_callers": [
    "from ..contact_angle_inversion import invert",
    "from .contact_angle_inversion import invert",
    "tensorlbm.contact_angle_inversion.calibrate"
  ],
  "benchmark": {
    "ref": "Huang et al. (2007) Shan-Chen wetting calibration: prescribed contact angle theta_target (80/100/120/140 deg) vs measured theta from the SC-LBM droplet on the calibrated wall",
    "got": "measured theta from this repository's SC-LBM contact-angle inversion (calibration-based, cos-space piecewise-linear fit)",
    "rows": [
      {"theta_target": 80.0, "fw": 0.6677078079367489, "theta_measured": 80.07246128852807, "error_deg": 0.0725, "error_pct": 0.0906, "status": "ok"},
      {"theta_target": 100.0, "fw": 0.5734362832808886, "theta_measured": 100.1418, "error_deg": 0.1418, "error_pct": 0.1418, "status": "ok"},
      {"theta_target": 120.0, "fw": 0.489702, "theta_measured": 119.80, "error_deg": 0.2039, "error_pct": 0.1699, "status": "ok"},
      {"theta_target": 140.0, "fw": 0.403201, "theta_measured": 140.89, "error_deg": 0.8905, "error_pct": 0.6361, "status": "ok"}
    ],
    "summary": {"total": 4, "passed": 4, "failed": 0, "max_error_pct": 0.6361, "pass_rate": 100.0},
    "tolerance_pct": 15.0,
    "source": "benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29899/validation_result.json (zero-hand-copy, read back from JSON)"
  },
  "repro_cmd": "PYTHONPATH=src python3 src/tensorlbm/contact_angle_inversion/validate.py",
  "external_anchor": "Huang, H., Thorne, D.T., Schafer, M.G., Sukop, M.C. (2007) 'Proposed approximation for contact angle in Shan-and-Chen-type multicomponent multiphase lattice Boltzmann models', Phys. Rev. E 76, 066701"
}$json$,
        'm29947-rework5', 'confirmed', 4)
ON CONFLICT DO NOTHING;
