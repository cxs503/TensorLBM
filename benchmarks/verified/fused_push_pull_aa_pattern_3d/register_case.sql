-- Machine referee row for the 3-D extension of anchor
-- XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN (D3Q19 fused push-pull vs repo AB path).
--
-- Why this file exists: the 2-D case (id=80, anchor
-- XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN) was registered by m17902, but the 3-D
-- extension delivered by m19601 was never committed and never registered, so
-- "the 3-D fused kernel passes its benchmark" was not machine-adjudicable
-- (audit m29198 finding: "3-D case 未注册进 tensor_benchmark_cases").  This row
-- closes that gap.  A distinct anchor slug keeps the 2-D and 3-D rows from
-- clobbering each other under the idempotent DELETE.
--
-- Applied 2026-12-03 (mission m29657); evidence: benchmarks/verified/
-- fused_push_pull_aa_pattern_3d/{result.json,verify.py} + docs/m29657/REPORT.md.
-- The referee (verify.py) gates on the owner's 15% standard and PASSES (exit 0);
-- the 3% self-target is reported as not met (honest, see REPORT.md §6).

BEGIN;

DELETE FROM tensor_benchmark_cases
WHERE anchor_slug = 'XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN-3D';

INSERT INTO tensor_benchmark_cases
  (anchor_slug, case_name, ref_source, metric, tolerance, repo, status, passed_at)
VALUES (
  'XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN-3D',
  '3d_taylor_green_decay_d3q19_bgk_fused_push_pull_vs_ab',
  'Single-mode 3-D Taylor-Green / Stokes solution of tensorlbm.xval_mpi_ghost_fused.case.TGV '
  '(u_x=U0 sin kx cos ky cos kz e^{-3 nu k^2 t}, u_y=-U0 cos kx sin ky cos kz e^{-3 nu k^2 t}, '
  'u_z=0, k=2 pi/n, periodic, float64); the decay exponent is the continuum 3 nu k^2 with the '
  'discrete lattice symbol nu*6(1-cos k) as the audit quantity. Krueger et al. 2016 ch.13 '
  'taylor_green_eval; the 3-D mode and exponent are pinned by '
  'tests/test_xval_mpi_ghost_fused_tgv_reference.py. U0=0.02, nu=0.05 (tau=0.65), '
  'stiffness ladder n=16/24/32 with steps 80/180/320 (steps ~ n^2, fixed physical time). '
  'Referee implemented at benchmarks/verified/fused_push_pull_aa_pattern_3d/.',
  'u (ux,uy,uz) relative L2 error vs the closed-form 3-D Taylor-Green mode at every grid, for '
  'BOTH kernels (repo AB path stream3d_gather(collide_bgk3d(f)) and the fused push-pull kernel '
  'fused_push_pull_step3d); plus scheme equivalence max|f_fused - collide_bgk3d(stream3d_gather(f))| '
  '(same operator order, must be round-off); plus relative mass drift over the run; plus the '
  'measured decay-rate excess over the discrete symbol (must be monotone in n and < 3% at the '
  'finest grid) and the dispersion coefficient (must be ~constant in n, spread < 1.3); plus two '
  'negative-control arms (tau +25%, mirror-initialised field) that must exceed the 15% gate.',
  '<15% per-kernel u rel.L2 at every grid (owner gate; measured 10.09/5.06/3.98% at n=16/24/32); '
  'equivalence state < 1e-13 (measured 0.0); mass drift < 1e-12 (measured ~1e-14); '
  'rate_excess monotone in n and < 3% at the finest grid (measured 7.08/3.16/1.93%); '
  'dispersion_c spread < 1.3 (measured 0.459/0.462/0.500, spread 1.09); both negative controls '
  '>= 15% (measured ~87-88% / ~190-196%). The 3% self-target is NOT met at this ladder '
  '(re_k=1.0-2.0, borderline nonlinear regime where the linear Stokes reference is not a fully '
  'fair anchor) -- reported honestly, not gated. '
  'auto-check: python benchmarks/verified/fused_push_pull_aa_pattern_3d/verify.py (exit 0 = pass); '
  'regenerate: python benchmarks/verified/fused_push_pull_aa_pattern_3d/run.py',
  'TensorLBM',
  'passed',
  now()
);

COMMIT;
