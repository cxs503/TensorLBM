import json

# Real file paths that exist in the audit worktree (m29664) — gate files_exist/impl_real compatible
WT = "/root/tp-agent/work/m29664"

evidence = {
  'impl_files': [
    f"{WT}/src/tensorlbm/phasefield/soy_two_phase.py",
    f"{WT}/scripts/xval_phasefield_mcmp_poiseuille_r2.py",
    f"{WT}/scripts/render_phasefield_mcmp_poiseuille_r2_doc.py"
  ],
  'entry': f"{WT}/scripts/xval_phasefield_mcmp_poiseuille_r2.py",
  'run_artifacts': [
    # Real on-disk run artifacts for this anchor (R1 evidence + m29206 independent audit receipts).
    # NOTE: m29466's OWN evidence/m29466/ + runs/.../results.json are MISSING (see findings F1).
    f"{WT}/benchmarks/phasefield_mcmp_poiseuille/evidence/m18190/xval_poiseuille_results.json",
    f"{WT}/docs/m29206/evidence_runs/cj6942_armD_results.json",
    f"{WT}/docs/m29206/evidence_runs/cj6944_wall_ladder_results.json",
    f"{WT}/docs/m29206/evidence_runs/cj6948_contrast_results.json"
  ],
  'tests': [
    "tests/test_soy_two_phase_poiseuille.py: 14 passed (board-audit independent run 2026-12-03, 54.87s)"
  ],
  'integration_callers': "NONE: grep -rln soy_two_phase over src/ app/ examples/ returns no importers (only campaign script/tests/audit probes)",
  'benchmark': {
    'ledger_rows': 1,
    'case_id': 217,
    'referee_query': "SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE' -> id=217: metric=u_x(y) rel L2 (uniform + 3:1 contrast arms), tolerance=<15%, status=open, passed_at=NULL (2026-12-03)",
    'ref_source': 'analytic layered Poiseuille (piecewise parabola, u+shear-stress continuity at interface); src/tensorlbm/phasefield/soy_two_phase.py::LayeredPoiseuille',
    'claimed_got_pct': 'm29466 report table 4 is EMPTY (all dash placeholders); no m29466-owned got values',
    'audit_repro': 'm18190 evidence l2_error=0.05461 (5.46%, pass=True); m29206 audit cj6942 R1 as-shipped 5.4612%, cj6944 corrected-wall 0.0209%@16k, cj6948 3:1 contrast 1.5328% (ny=34/4000) - all <15% but NOT m29466 deliverables'
  },
  'repro_cmd': 'PYTHONPATH=src python3 scripts/xval_phasefield_mcmp_poiseuille_r2.py - executable: cluster cj6995 full-arm rc=0 (n330, 8 cores); m29206 audit cj6942 arm-D rc=0; LayeredPoiseuille import+compute verified by board-audit',
  'external_anchor': 'ebinan92/Fingering_dynamics phasefield-mcmp-poiseuille (OSS counterpart); method-lineage diff benchmarks/phasefield_mcmp_poiseuille/reference/DIFF_OSS_VS_TENSORLBM_PHASEFIELD_MCMP_POISEUILLE.md; R1 archive benchmarks/phasefield_mcmp_poiseuille/evidence/m18190/xval_poiseuille_results.json',
  'findings': {
    'F1_HIGH_no_persistent_artifacts': 'm29466 report claims evidence/m29466/ + runs/.../results.json but neither exists; cj6995 output not archived; runs/ dir empty; cited run_artifacts are m18190/m29206 evidence, not m29466 deliverables',
    'F2_HIGH_report_table_empty': 'report section 4 comparison table is all dash placeholders; programmatic injection claim not realized; no m29466-owned got/error numbers',
    'F3_MEDIUM_benchmark_not_passed': 'tensor_benchmark_cases id=217 registered (fixes m29206 0-rows) but status=open, passed_at=NULL - not marked passed',
    'F4_MEDIUM_no_integration': 'no integration_callers in src/app/examples (L3 not met)',
    'F5_INFO_repro_ok': 'campaign script real and runnable (cj6995 rc=0; m29206 cj6942 rc=0); tests 14/14 green'
  },
  'level_rationale': 'L2 (independent functional implementation): real 486-line SOY kernel + 386-line campaign + analytic reference, 14 invariant-grade tests green on independent run; core scientific claim independently reproduced by m29206 (R1 5.4612%, corrected-wall 0.0209%@16k, 3:1 1.5328%). L3 not met (no integration callers). L4 not met: benchmark-verification evidence chain broken - m29466 own run_artifacts not persisted, report comparison table empty, benchmark case not marked passed (passed_at=NULL). m29466 was the m29206 return-list evidence-filling round; it completed item 2 (benchmark registration) but not items 1/4/5, and item 3 (report) has empty numbers. Prior m29517 audit self-reported L4 with evidence gap noted but the gap is material (no m29466 artifacts, no got values, not passed) - L4 complete-case + error-analysis + reproducible not satisfied.',
  'remediation': '1) archive cj6995 full-arm results.json + figures into benchmarks/phasefield_mcmp_poiseuille/evidence/m29466/ (git-tracked); 2) fill report section-4 table with programmatic numbers and mark tensor_benchmark_cases id=217 passed_at; 3) add arm E (Laplace) honest-FAIL on-disk evidence; 4) clarify 9.14% legacy-wall measurement step-count'
}

with open('work/evidence_m29664.json', 'w') as f:
    json.dump(evidence, f, ensure_ascii=False)

print('written', len(json.dumps(evidence)), 'bytes')
