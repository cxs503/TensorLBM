-- m29217 board-audit verdict for m18447 (XVAL-LBM-SYMPY-DRIVEN-CODEGEN)
-- Evidence basis: tensor_dev_missions id=18447 result; PR#2313 merge e56f75878;
-- tensor_benchmark_cases (0 rows for anchor); tensor_reports (0 rows for mission 18447);
-- feature_ledger id=463 (status=open); worktree /root/tp-agent/work/m18447 recycled.
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
  'TensorLBM',
  'm18447 XVAL-LBM-SYMPY-DRIVEN-CODEGEN',
  29217,
  0,
  '{
    "impl_files": [".m18447/probe.py (PR#2313, 37 lines, API reconnaissance probe only: login + 7 knowledge-base/oss_solutions queries; deleted from main in merge #2759 commit 820128f5b)"],
    "entry": null,
    "run_artifacts": [],
    "tests": [],
    "integration_callers": [],
    "benchmark": "tensor_benchmark_cases: 0 rows for anchor_slug=XVAL-LBM-SYMPY-DRIVEN-CODEGEN (never registered); no ref-vs-got numbers exist anywhere",
    "repro_cmd": "NOT EXECUTABLE: no computation was ever run (mission result checks: 未跑任何仿真，无数字产出)",
    "external_anchor": "pylbm 0.12.0 @ /root/oss-cache/pylbm (existence confirmed only; no cross-validation run performed)",
    "discrepancy": "Mission status=succeeded via auto-approve (TP_AUTO_APPROVE_DEV_ACCEPTANCE, decided_by=eco_admin) but result.headline is honest-FAIL (fail_stage=xval_run, failure_reason=预算/时间耗尽于侦察阶段，计算未执行; fail_stage field=no_progress+forced_finish; server_quality_audit gate_valid=false key_present=false). Acceptance triple (run_artifacts / benchmark ref-vs-got / repro_cmd) entirely absent; no report in tensor_reports (0 rows for mission_id=18447, report_owed=false report_id=NULL) so the six-section report is missing; the only merged deliverable is a 37-line API probe script, later deleted from main. Graded L0 on the surviving reconnaissance record only.",
    "surviving_evidence": "tensor_dev_missions id=18447 result.headline+checks (self-reported text); PR#2313 merge commit e56f75878 (.m18447/probe.py, 37 insertions); feature_ledger id=463 slug=XVAL-LBM-SYMPY-DRIVEN-CODEGEN status=open mission_id=NULL done_at=NULL (anchor never closed); worktree /root/tp-agent/work/m18447 recycled (absent); no xval/ dir, no docs/m18447, no sympy-named file anywhere in repo (find -iname *sympy* empty)",
    "report": "tensor_reports: 0 rows for mission_id=18447; six sections (问题+ref出处/方法与实现/参数表/对照表/收敛性/失败模式与工件) all missing"
  }'::jsonb,
  'board-audit'
)
RETURNING id, repo, scope, mission_id, level, verdict_by, gate_state;
