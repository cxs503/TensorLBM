INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by, gate_state)
VALUES (
  'TensorLBM',
  'm15399 GAP-PP-4-opt-loop',
  30016,
  4,
  '{
    "impl_files": "src/tensorlbm/opt_loop_tau_recovery.py (877 lines, main 769549068); src/tensorlbm/inverse/{optimizer,losses,convergence,seed}.py (reusable infra, demo=reference consumer)",
    "entry": "src/tensorlbm/opt_loop_tau_recovery.py:792 main(); CLI: PYTHONPATH=$PWD/src python -m tensorlbm.opt_loop_tau_recovery --out artifacts/opt_loop_tau_recovery.json (audit ran reduced arm in 30.0 s)",
    "run_artifacts": "artifacts/opt_loop_tau_recovery.json NOT in repo (artifacts excluded from GitHub; m15399 worktree recycled; gate rework m15479 failed); audit repro artifact: docs/m30016/audit_repro_twin16_seed0.json (schema tensorlbm/opt-loop-tau-recovery/v1, 12 per-iteration records, twin16 seed0: tau_hat=0.5499999999872159 Re_hat=48.000000012272714 err=-2.56e-08% matches report 14481)",
    "tests": "tests/test_opt_loop_tau_recovery.py: 10 passed in 34.98 s (audit independent rerun 2026-12-04, main 769549068; mission claimed 9 passed, +1 from later commits)",
    "integration_callers": "src/tensorlbm/inverse/__init__.py:11; src/tensorlbm/diff3d.py:5; scripts/produce_opt_loop_artifact.py; consumes main-solver differentiable path tensorlbm.autograd_path.rollout",
    "benchmark": "tensor_benchmark_cases: 0 rows for anchor_slug=GAP-PP-4-opt-loop (no DB case); ref=analytic TG decay (Taylor & Green 1937, Proc R Soc A 158:499; Pope Turbulent Flows sec.9); audit repro got: Re_hat 48.000000012272714 vs ref 48.0 -> 2.6e-08% < 3% PASS; report gated arms worst 0.4988% (1% noise arm), control arm -3.4163% kept as deliberate selection counter-evidence",
    "repro_cmd": "PYTHONPATH=$PWD/src python -m tensorlbm.opt_loop_tau_recovery --out artifacts/opt_loop_tau_recovery.json (full ~20 min/core; audit verified reduced: --tracks twin16 --seeds 0, numbers match report item-by-item); tests: python -m pytest tests/test_opt_loop_tau_recovery.py -q",
    "external_anchor": "JOUR-DIFFLBM sec.4 inverse experiment (paper-driven); Taylor & Green 1937, Proc. R. Soc. A 158:499",
    "audit_notes": "supersedes verdict id=316 (level 2, mission 15449, gate_state reopened); gate round-1 L1 was pointer-existence based (artifacts never pushed to GitHub by rule); this audit grades functional substance via independent rerun; L5 not reached: JOUR-DIFFLBM sec.4 not yet published with this demo, original 18-run artifact unrecoverable (rework m15479 failed)"
  }'::jsonb,
  'board-audit',
  'pending'
)
ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET
  mission_id = EXCLUDED.mission_id,
  level = EXCLUDED.level,
  evidence = EXCLUDED.evidence,
  gate_state = 'pending';
