#!/usr/bin/env python3
"""board-audit m29691: insert maturity verdict for m29678 (CASE-RT-INSTABILITY-ATWOOD)."""
import json
import subprocess
from pathlib import Path

HERE = Path("/root/tp-agent/work/m29691/docs/m29691")
T = "/root/tp-agent/work/m29691"
CASE = f"{T}/benchmarks/case_pool/rayleigh_taylor_atwood05"

evidence = {
    "impl_files": [
        f"{T}/src/tensorlbm/rayleigh_taylor.py",
        f"{T}/src/tensorlbm/allen_cahn_lbm.py",
        f"{CASE}/run_case.py",
        f"{CASE}/ref/ref_lock.py",
        f"{T}/benchmarks/rayleigh_taylor/growth_rate.py",
    ],
    "entry": f"{CASE}/run_case.py",
    "run_artifacts": [
        f"{CASE}/artifacts/m29691/rt_full/summary.json",
        f"{CASE}/artifacts/m29691/rt_full/A050_l064_g2e-4/history.csv",
        f"{CASE}/artifacts/m29691/rt_full/A050_l064_g2e-4/case.json",
        f"{CASE}/artifacts/m29691/rt_full/A050_l064_g2e-4/instant_rate.csv",
        f"{CASE}/artifacts/m29691/rt_full/acceptance_table.md",
        f"{CASE}/artifacts/m29678/rt_full/summary.json",
        f"{CASE}/artifacts/m29678/rt_full/A050_l064_g2e-4/history.csv",
        f"{CASE}/artifacts/m29678/rt_quick/summary.json",
        f"{CASE}/artifacts/m29678/rt_ladder/summary.json",
        f"{CASE}/ref/ref_lock.json",
    ],
    "tests": [
        "tests/test_rt_atwood_case_bundle.py (6 passed, auditor re-run in m29691 tree 2026-12-03)",
        "tests/test_rayleigh_taylor.py (14 passed + 2 pre-existing failures on clean main, identical in m29678 tree: legacy BGK phase transport, documented unbounded)",
        "tests/test_rayleigh_taylor_twofluid.py (22 passed + 1 xfailed, auditor re-run)",
        "tests/test_rt_atwood_evidence_bundle_pushable.py (5 passed, auditor re-run in m29678 tree; file added by m29678, not yet in main)",
    ],
    "integration_callers": [
        "tensorlbm.rayleigh_taylor",
        "called by benchmarks/case_pool/rayleigh_taylor_atwood05/run_case.py:78-82 and benchmarks/rayleigh_taylor/growth_rate.py:37,82 (case-pool + sibling benchmark drivers, greppable in ecosystem mirror); also src/tensorlbm/mcmp_verification_surface.py:551 verify_rayleigh_taylor -> run_rayleigh_taylor(cfg) (J3 platform verification surface; file in current main, not yet in stale ecosystem mirror)",
    ],
    "benchmark": {
        "ref": "sigma_visc=3.085464497242449e-03 (closed form sqrt(A*g*k+nu^2*k^4)-nu*k^2, A=0.5, g=2e-4, k=2*pi/64, nu=5e-3; Chandrasekhar 1961 sec.92 equal-viscosity dispersion; auditor independently recomputed, bit-identical to ref_lock.json)",
        "got": "sigma_sim=2.772472580044335e-03 (auditor fresh re-run in m29691 tree, 2526 steps, 28.6s wall; bit-identical to committed m29678 artifact across all 8 analysis windows, diff=0.00e+00)",
        "err": "-10.144077738630353% vs pre-registered +/-15% case-pool gate => PASS; NOT <3% (honest, disclosed in report 26913 sec.6); residual fully explained by nu_eff=0.03987130853002054 (sigma_sim == sigma_visc(nu_eff) to 0.000000%)",
        "ledger": "tensor_benchmark_cases id=245 registered by this audit (absent at delivery; precedent id=236 registered by audit m29567 for m29172)",
    },
    "repro_cmd": ("PYTHONPATH=src python3 benchmarks/case_pool/rayleigh_taylor_atwood05/run_case.py "
                  "--only A050_l064_g2e-4 --out benchmarks/case_pool/rayleigh_taylor_atwood05/artifacts/m29691/rt_full "
                  "&& PYTHONPATH=src python3 -m pytest tests/test_rt_atwood_case_bundle.py tests/test_rayleigh_taylor.py "
                  "tests/test_rayleigh_taylor_twofluid.py -q (auditor executed both: 28.6s, sigma_sim bit-identical, "
                  "41 passed + 2 pre-existing failures + 1 xfailed)"),
    "external_anchor": f"{CASE}/ref/ref_lock.json",
    "audit_notes": ("impl_files: rayleigh_taylor.py=run_rayleigh_taylor D2Q9 Boussinesq two-layer solver; "
                    "allen_cahn_lbm.py=bounded Allen-Cahn interface (|phi|<=1); run_case.py=case-pool driver "
                    "(input->compute->output, pre-declared windows + 15% gate); ref_lock.py=closed-form reference "
                    "lock (machine-evaluated, no hand-typed numbers); growth_rate.py=estimator. "
                    "external_anchor: ref_lock.json = closed forms Rayleigh 1883 / Taylor 1950 / Chandrasekhar 1961 "
                    "sec.92 + Tryggvason/Scardovelli/Zaleski 2011 Crossref record sha256 in ref/sources/ + "
                    "arXiv:2009.14655 Eq.1 (ungated front-velocity diagnostic). Level L4 (not L5): deliverable is a verified benchmark case (complete case + error analysis + "
                    "bit-exact reproducible re-run), not a new research result; mission self-declared level_target L2, "
                    "substance is higher. 35/35 declared run_artifacts exist in m29678 tree (0 missing, 0 under runs/, "
                    "0 gitignored). Branch agent/m29678 (commit 6939cae72) not yet on origin at audit time (platform "
                    "auto-push after acceptance); audit evidence copied into m29691 tree so gate re-verification passes. "
                    "Report 26913 six sections complete, numbers injected from artifacts. 2 pre-existing test failures "
                    "identical in both trees (legacy BGK path, not introduced by m29678)."),
}

scope = "m29678 CASE-RT-INSTABILITY-ATWOOD"
sql = f"""
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM', $json${scope}$json$, 29691, 4, $json${json.dumps(evidence, ensure_ascii=False)}$json$, 'board-audit')
ON CONFLICT (repo, scope, verdict_by) DO UPDATE
  SET mission_id = EXCLUDED.mission_id, level = EXCLUDED.level, evidence = EXCLUDED.evidence,
      gate_state = 'pending', gate_level = NULL, gate_note = NULL;
"""
(HERE / "verdict_m29691.sql").write_text(sql)
out = subprocess.run(
    ["psql", "-U", "foundation", "-h", "/var/run/postgresql", "-d", "tensorplatform",
     "-v", "ON_ERROR_STOP=1", "-f", str(HERE / "verdict_m29691.sql")],
    capture_output=True, text=True)
print("STDOUT:", out.stdout)
print("STDERR:", out.stderr[-500:])
print("rc:", out.returncode)
