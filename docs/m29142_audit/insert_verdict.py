#!/usr/bin/env python3
"""m29142 board-audit: insert maturity verdict for m22139 (level L2)."""
import json, subprocess

evidence = {
    "impl_files": [
        "src/tensorlbm/aa_fused_stream_collide.py",
        "src/tensorlbm/aa_fused_push_pull.py",
        "src/tensorlbm/aa_fused_push_pull_inplace.py",
    ],
    "entry": "src/tensorlbm/aa_fused_stream_collide.py:119 aa_fused_stream_collide (fused pull, collision increment at source); :203 aa_fused_step (full step + halfway bounce-back)",
    "run_artifacts": [
        "docs/xval_aa_fused_stream_collide/REPORT.md (committed cc45995e1)",
        "docs/xval_aa_fused_stream_collide/run_validation.py (committed cc45995e1)",
        "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m17839/result.json (m17839 reference, DIFFERENT anchor XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN)",
        "MISSING (never committed): artifacts/xval_aa_pattern/cavity_accept_summary.json, xval/fused_push_pull_aa_pattern/result.json (renamed to evidence/m17839), benchmarks/verified/fused_push_pull_aa_pattern/result_aa_inplace.json, docs/xval_aa_fused_stream_collide/result.json (run_validation.py output)",
    ],
    "tests": [],
    "integration_callers": [],
    "benchmark": (
        "NO case registered under anchor_slug='XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE' "
        "(SELECT ... WHERE anchor_slug=... returns 0 rows). Mission gate=<15% (owner precision standard). "
        "INDEPENDENT REPRO (m29142, same committed code+script+Ghia data): "
        "bit-identity fused-vs-separate 200 steps max|diff|=0.0 PASS; "
        "Couette L=32 rel_err_max=2.77e-06 PASS<1% (claim 5.99e-06); "
        "Poiseuille n=8/16/24 u_max_err=3.25/1.02/2.03% PASS<15% (claim 2.94/0.74/0.92%); "
        "Taylor-Green NX=64/128 ux_lu2=1.92e-03/3.67e-04 PASS<15% (claim ~1e-4/~1e-5; matches m17839 ref to 1e-12); "
        "CAVITY L=32 vs Ghia Re=100: L2_u_full=0.3598, L2_v_full=0.1517 -> FAIL<15% (claim 0.026/0.048 NOT reproducible; "
        "steady state confirmed 20000->40000 steps; error concentrated near moving lid, simple halfway bounce-back BC limitation)."
    ),
    "repro_cmd": (
        "Report repro_cmd NOT executable as-is: references deleted path /srv/tensor/agent/work/m22139 and uses "
        "`from tensorlbm import aa_fused_stream_collide,...` which fails against current __init__.py (names not in lazy export table). "
        "Adapted repro (direct submodule import): python3 docs/m29142_audit/repro_chunked.py {cavity32,tg2,tg4} "
        "(checkpointed, <=95s/invocation); results in docs/m29142_audit/done_*.json."
    ),
    "external_anchor": (
        "Ghia et al. 1982 Re=100 lid-driven cavity (centerline u/v); Kruger et al. 2017 'The Lattice Boltzmann Method' ch.5 (AA-pattern fused pull) & Eq.5.58 (halfway bounce-back); "
        "Guo, Zheng & Shi JCP 165 (2000) (force); m17839 reference benchmarks/verified/fused_push_pull_aa_pattern/evidence/m17839/result.json."
    ),
    "audit_findings": [
        "CRITICAL: Cavity L=32 claimed numbers (0.026/0.048) not reproducible; independent repro FAILS the 15% gate (0.3598/0.1517).",
        "Report TG numbers (~1e-4/~1e-5) do not match cited m17839 artifact (1.92e-3/3.67e-4); gate verdict unchanged (PASS).",
        "Report Poiseuille/Couette numbers differ from independent repro (gate verdicts unchanged, all PASS).",
        "oss_solutions entry for feature_slug='XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE' MISSING (mission requirement 3).",
        "Kernel NOT exported from src/tensorlbm/__init__.py (lazy table), no tests, no main-solver callers -> not integrated (blocks L3).",
        "Mission result JSON has fail_stage='budget_exhausted+forced_finish' yet status=succeeded/accepted=true (contradictory metadata).",
        "Core fused operator IS verified: bit-identity exact, TG/Poiseuille/Couette all PASS.",
    ],
    "level_rationale": (
        "L2 (independent functional implementation, real code input->compute->output, partially verified). "
        "Not L3: not integrated (no __init__ export, no callers, no tests). "
        "Not L4: benchmark verification defective (cavity case not reproducible, reproduced values FAIL the 15% gate; "
        "no benchmark case registered under the anchor). Core operator correctness is real (bit-identity + TG + Poiseuille + Couette PASS)."
    ),
}

sql = r"""
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM', 'm22139 XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE', 29142, 2, %s, 'board-audit')
RETURNING id, level, gate_state;
""" % None  # placeholder, will use psql with file

# Write evidence to a file and use psql \set to avoid quoting issues
with open('/tmp/verdict_evidence.json', 'w') as fp:
    json.dump(evidence, fp, ensure_ascii=False)
print("evidence written, bytes:", len(json.dumps(evidence)))
