-- Machine referee row for anchor XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE.
--
-- Why this file exists: the anchor stayed open after the first delivery
-- (mission 22139, PR #2521) because the maturity gate found no machine-
-- adjudicable benchmark row and no run artifact.  This row names the
-- reference basis, the metric, the locked constants (duplicated in
-- verify.py LOCKED) and the auto-check command.  Idempotent: re-running
-- replaces the row instead of duplicating it.
--
-- Applied 2026-12-03 (mission m29714); evidence:
-- docs/xval_aa_fused_stream_collide/{result.json,verify.py} +
-- benchmarks/verified/fused_push_pull_aa_pattern/ (cross-anchor reference)

BEGIN;

DELETE FROM tensor_benchmark_cases WHERE anchor_slug = 'XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE';

INSERT INTO tensor_benchmark_cases
  (anchor_slug, case_name, ref_source, metric, tolerance, repo, status)
VALUES (
  'XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE',
  '2d_d2q9_bgk_aa_fused_stream_collide_vs_separate_and_analytic',
  'AA-pattern fused stream-collide (Kruger et al., The Lattice Boltzmann '
  'Method: Principles and Practice, Springer 2017, ch.5): the collision '
  'increment is evaluated at the upstream node x-c_i and carried by the same '
  'pull, so no post-collision array is materialised and the scheme is '
  'bit-identical to "collide everywhere, then stream".  References: '
  'closed-form 2-D Taylor-Green mode (Kruger ch.13 taylor_green_eval); '
  'plane Couette linear profile; plane Poiseuille u_max = g H^2/(8 nu) with '
  'nu=(tau-1/2)/3 (Guo, Zheng & Shi, J. Comput. Phys. 165 (2000) 288); '
  'Ghia, Ghia & Shin 1982 Re=100 lid-driven cavity.  Referee implemented at '
  'docs/xval_aa_fused_stream_collide/.',
  'bit-identity max|f_fused - f_separate| over 200 steps (must be 0.0, '
  'float64); u_x/u_y relative L2 vs closed-form Taylor-Green at both '
  'resolutions; Couette rel_err_max vs exact profile; Poiseuille u_max_rel_err '
  'vs analytic u_max; cavity L2_u/L2_v vs Ghia 1982; relative fluid mass drift '
  'over each run.',
  '<15% per-case (owner gate; 3% self target on Taylor-Green, measured '
  '~1e-4); bit-identity 0.0; Couette < 1% (measured ~1e-5); Poiseuille '
  '< 15% at all resolutions (measured 2.94940%/0.74%/0.92%); cavity '
  'L2_u/L2_v < 15% (measured 0.026/0.048); mass drift < 1e-12. '
  'auto-check: python docs/xval_aa_fused_stream_collide/verify.py '
  '(exit 0 = pass); '
  'regenerate: python docs/xval_aa_fused_stream_collide/run_validation.py',
  'TensorLBM',
  'pending'
);

COMMIT;
