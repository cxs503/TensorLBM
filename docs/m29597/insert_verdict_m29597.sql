-- Board audit verdict: m29166 XVAL-LBM-JOB-STATUS-CHECKPOINT-MACHINE (TensorLBM)
-- Auditor: m29597 (board-audit) · 2026-12-02
-- Level: L4 (benchmark verification: complete case + error analysis + reproducibility)
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
  'TensorLBM',
  'm29166 XVAL-LBM-JOB-STATUS-CHECKPOINT-MACHINE',
  29597,
  4,
  $json${
    "impl_files": [
      "src/tensorlbm/job_checkpoint.py (669 lines real impl: JobStatusFile/JobStatusRecord + LEGAL_TRANSITIONS explicit table + terminal absorbing, CheckpointPolicy.interval_hours wall-clock, CheckpointStore(dual_backup) atomic primary+2nd backup, JobCheckpointManager.begin/maybe_checkpoint/finish, VolumeTrigger, ResumeState continue path)",
      "benchmarks/xval_job_checkpoint/run_xval_r2.py (763 lines R2 referee harness: analytic Taylor(1937) KE-decay anchor lambda=4*nu*k^2, second independent numpy push impl tg_numpy:162 (np.roll per direction, float64, collide-then-stream, shares no code with torch pull), segmented restart 1/2/4/8, state-machine semantics, idempotence arm)"
    ],
    "entry": [
      "src/tensorlbm/simulation.py:41 LBMSimulation.enable_checkpointing, :79 run_with_checkpointing, :107-111 step() drives self.checkpoints.maybe_checkpoint + should_stop -> finish(reached_max_step)"
    ],
    "run_artifacts": [
      "artifacts/xval_job_checkpoint/ (committed to main in 4572da270, PR #3173/#3174 merged 2026-12-02): summary.json, BENCHMARK_REF_VS_GOT.json (9 rows all pass=True, worst 0.9941% wall-clock timer row), CHECKPOINT_MANIFEST.json (two .pt generations bytes+sha256), figures/*.png x4, cases/*/job_status.txt x9, repro.sh",
      "artifacts/xval_job_checkpoint_r2/ (on agent/m20947 d6423201f, NOT on main; auditor re-run /tmp/audit_r2_rerun reproduces all 31 rows field-identical): summary.json, BENCHMARK_REF_VS_GOT.json (31 rows all_pass=True n_fail=0 worst_fraction_of_tolerance=0.022386), figures/*.png x4, cases/*/job_status.txt x6, repro.sh",
      "docs/xval/figures/*.png x4 (on main: fig_ke_decay_analytic, fig_lambda_error_vs_analytic, fig_restart_transparency, fig_second_implementation)"
    ],
    "tests": [
      "PYTHONPATH=src python3 -m pytest tests/test_job_checkpoint.py tests/test_xval_job_checkpoint_artifact.py tests/test_xval_job_checkpoint_r2.py tests/test_xval_job_status_checkpoint_measured.py -q -> 55 passed in 6.36s (torch 2.7.1 CPU, numpy 2.4.6, 128-core host)"
    ],
    "integration_callers": [
      "src/tensorlbm/simulation.py imports tensorlbm.job_checkpoint inside enable_checkpointing/run_with_checkpointing; step() calls maybe_checkpoint + should_stop; module-level imports of all 7 job_checkpoint classes verified OK; NOTE: top-level tensorlbm package re-exports only CheckpointError (from checkpoint module), NOT the job_checkpoint classes as round-1 report claimed (cosmetic overstatement, does not affect functionality)"
    ],
    "benchmark": {
      "machine_referee": "tensor_benchmark_cases id=140 (anchor_slug=XVAL-LBM-JOB-STATUS-CHECKPOINT-MACHINE, status=active, created 2026-11-14): metric=lambda_KE log(KE) linear fit over predeclared window vs analytic 4*nu*k^2 + bit-exact invariants (segmented==continuous torch.equal, checkpoint contribution to lambda=0, steps recomputed=0, terminal vetoes restart); tolerance <15% owner bar on analytic/cross-code rows, 0 on bit-exact",
      "r2_ref_vs_got": "31 rows all_pass=True n_fail=0 worst_fraction_of_tolerance=0.022386 (worst rel err 0.3358% on analytic row n64_tau0.55_u0.05 numpy impl); 12 analytic/cross-code rows all <15% (worst 0.3358%); 19 bit-exact/semantic rows exactly 0",
      "auditor_rerun": "PYTHONPATH=src python3 benchmarks/xval_job_checkpoint/run_xval_r2.py --out /tmp/audit_r2_rerun (1m14s wall) -> all_pass=true, 31/31 rows field-identical to delivered (0 mismatches on quantity/ref/got/rel_err_pct/tolerance_pct/pass); idempotence arm digests equal=True",
      "r1_ref_vs_got": "artifacts/xval_job_checkpoint/BENCHMARK_REF_VS_GOT.json 9 rows all pass=True worst 0.9941% (wall-clock timer); 8 of 9 rows are spec-constant refs (carry-over F3 from m18147 audit, superseded by R2 analytic refs for machine adjudication)"
    },
    "repro_cmd": "PYTHONPATH=src python benchmarks/xval_job_checkpoint/run_xval_r2.py --out artifacts/xval_job_checkpoint_r2 (idempotent, <2 min CPU; auditor re-run verified field-identical) ; artifacts/xval_job_checkpoint/repro.sh (round-1 bundle, committed to main)",
    "external_anchor": "oss_solutions id=462 (lanl/MF-LBM, feature_slug=XVAL-LBM-JOB-STATUS-CHECKPOINT-MACHINE): IO_multiphase.F90:579-641 job_status.txt state machine + dual backup, Main_multiphase.F90:91-95 continue path, :139-141, :222-303 wall-clock timers; line refs verified in m18147 audit against vendored lanl/MF-LBM 11be324a",
    "cluster_job": "cj6926 succeeded rc=0 node n330 (full XVAL, m29166 report 26590)",
    "report": "tensor_reports id=26590 (m29166, 6 sections complete: case-intro/method/numbers/figures/notes/error-judgment); R2 report docs/xval/XVAL-LBM-JOB-STATUS-CHECKPOINT-R2.md (7 sections, on main)",
    "level_reason": "L4: real 669-line state machine integrated into LBMSimulation (L3 floor met), plus complete benchmark case with external analytic reference (Taylor 1937) + second independent numpy implementation, 31-row ref-vs-got all within tolerance (worst 0.3358% < 15%), convergence/sensitivity analysis (n=64->128, u0=0.05->0.02, tau=0.55->0.80, window), machine referee row registered (id 140), independently reproduced field-identical by auditor, idempotent repro. Not L5: XVAL of an existing MF-LBM feature, no new physical capability (R2 report's own honest statement: increment is reference+adjudicability, not new physics). Gaps (non-blocking): R2 artifacts dir only on agent/m20947 branch (fully reproducible from main); round-1 9-row table still spec-constant refs (superseded by R2 for adjudication); top-level package export claim partially overstated (cosmetic)."
  }$json$,
  'board-audit'
)
ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET
  level = EXCLUDED.level,
  evidence = EXCLUDED.evidence,
  mission_id = EXCLUDED.mission_id;
