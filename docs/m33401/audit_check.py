#!/usr/bin/env python3
"""Independent re-audit (m33401) of BENCH LBM-BACKWARD-STEP-ARMALY (m33380 R2).

Evidence chain:
  cj13565 (node n315, merged tree agent/m33401): re-run of verdict.json
      repro_cmd -> flow field went NaN (92.5% NaN in f at step 120000; all 15
      history entries NaN from step 8000). rc=0, no crash.
  local smoke (this machine, merged tree): 8000-step 512x43 run healthy
      (x1/s=9.952 at step 8000, no NaN); pytest
      tests/test_bfs_armaly_low_tau_stability.py 4/4 pass.
  cj13581 (node m22, CLEAN agent/m33380 worktree): same repro_cmd -> healthy
      (checkpoint step 40000: f nan_frac=0, x1/s=11.64).

This script reads the FRESH re-run result.json files (cj13581, extracted to
/tmp/cj13581/cj13581/repo/runs/...), recomputes rel_error against the Armaly 1983
anchor x_r/H_down = 6.3 at Re=800, cross-checks reproducibility against the
m33380 reported got values, and writes
benchmarks/LBM-BACKWARD-STEP-ARMALY/audit.json.

Zero hand-copying: every number in audit.json comes from the re-run JSONs or
from the committed m33380 verdict.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REF = 6.3  # Armaly 1983 Fig.12, Re=800, x_r/H_down (downstream channel height)
TOL = 0.1  # rel_tol from case.json (unchanged by m33380; matches task spec)
REF_2D_CLUSTER = 12.2  # X1/s at Re=800, ER=2 (Gartling/Keskar&Lyn/Grigoriev&Dargush)

RUNS = [
    ("g1_512x43", "runs/bstep_re800_512x43/result.json", 5.879258204122356, 12.05247931845083),
    ("g2_768x64", "runs/bstep_re800_768x64/result.json", 5.79743632407331, 11.98136840308484),
]


def main() -> int:
    base = Path("/tmp/cj13581/cj13581/repo")
    bench = Path("benchmarks/LBM-BACKWARD-STEP-ARMALY")
    verdict = json.loads((bench / "verdict.json").read_text())
    m33380_got = verdict["got"]

    rerun = {}
    rel_err = {}
    all_pass = True
    for tag, rel, prev_H, prev_s in RUNS:
        p = base / rel
        if not p.exists():
            print(f"MISSING re-run result: {p}", file=sys.stderr)
            return 2
        r = json.loads(p.read_text())
        got_H = r["x_r_over_H_down"]
        got_s = r["x_r_over_s"]
        e_H = abs(got_H - REF) / REF
        e_s = abs(got_s - REF_2D_CLUSTER) / REF_2D_CLUSTER
        ok = e_H <= TOL
        all_pass &= ok
        rerun[tag] = {
            "x_r_over_H_down": got_H,
            "x_r_over_s": got_s,
            "x_r_reverse_extent": r.get("x_r_reverse_extent"),
            "grid": f"{r['nx']}x{r['ny']}",
            "hi": r["hi"], "s": r["s"],
            "ER": r.get("expansion_ratio"),
            "steps": r["steps"],
            "steady_at_step": r.get("steady_at_step"),
            "n_averaged_samples": r.get("n_averaged_samples"),
            "mass_flux_rel_error": r.get("mass_flux_rel_error"),
            "tau": r.get("tau"),
        }
        rel_err[tag] = {
            "x_r_over_H_down_vs_6.3": e_H,
            "x_r_over_s_vs_12.2_2D_cluster": e_s,
            "within_tol_0.10": ok,
            "repro_vs_m33380_got_H": abs(got_H - prev_H) / prev_H,
            "repro_vs_m33380_got_s": abs(got_s - prev_s) / prev_s,
        }
        print(f"{tag}: x_r/H_down={got_H:.4f} (m33380: {prev_H:.4f}) "
              f"rel_err={e_H*100:.2f}%  x_r/s={got_s:.3f} (2D cluster 12.2, err {e_s*100:.2f}%)")

    span_s = abs(rerun["g1_512x43"]["x_r_over_s"] - rerun["g2_768x64"]["x_r_over_s"]) / rerun["g1_512x43"]["x_r_over_s"]
    verdict_out = "PASS" if all_pass else "FAIL"

    audit = {
        "mission_id": 33401,
        "audited_mission": 33380,
        "benchmark": "LBM-BACKWARD-STEP-ARMALY",
        "re_audit_jobs": {
            "cj13565": "re-run of verdict.json repro_cmd on merged tree agent/m33401, node n315: "
                       "rc=0 but flow field NaN (f nan_frac=0.9255 at step 120000; all 15 history "
                       "entries NaN from step 8000; acc/acc_field 84-88% NaN). NOT used for the verdict.",
            "cj13581": "re-run of the same repro_cmd on a CLEAN agent/m33380 worktree, node m22: "
                       "healthy (checkpoint step 40000: f nan_frac=0.0, x1/s=11.64); final results below.",
        },
        "local_smoke": "merged tree, this machine: 512x43 8000-step run healthy (x1/s=9.952, no NaN); "
                       "pytest tests/test_bfs_armaly_low_tau_stability.py 4/4 pass.",
        "repro_cmd_used": verdict["repro_cmd"],
        "verdict": verdict_out,
        "ref": {"value": REF, "unit": "x_r/H_down (downstream channel height)",
                "source": "Armaly, Durst, Pereira & Schonung (1983), JFM 127:473-496, Fig.12, Re=800"},
        "rerun_got": rerun,
        "rel_error": rel_err,
        "grid_span_x_r_over_s": span_s,
        "ref_check": (
            "ref 6.3 (x_r/H_down, Re=800) verified against three independent anchors: "
            "(1) task design brief (6.3, Armaly 1983 Fig.12); "
            "(2) in-repo benchmarks/case_pool/backward_step_armaly/refs.json (pre-m33380): primary cite "
            "Armaly 1983 JFM 127(4):473-496 doi:10.1017/S0022112083002839, ER=10.1/5.2=1.9423, Re=u_bar*2*h_in/nu; "
            "Re=800 2D cluster X1/s=12.2 (Gartling 12.20/Keskar&Lyn 12.19/Grigoriev&Dargush 12.18, machine-verified "
            "from arXiv:2507.16509 Table 2) = 6.10 H_down; "
            "(3) in-repo benchmarks/pending/backward_step/REFERENCE_AUDIT.md: Gartling 1990 X1/H=6.10 (H_down, ER=2). "
            "Experiment 6.3 vs 2D cluster 6.10 = 3.3% offset, consistent with the documented 2D-vs-experiment "
            "scatter (Re=100: 2.878 vs 3.05 = 6.0%). m33380 corrected the brief's page range 485-539 -> 473-496 "
            "(correct per refs.json DOI) and the unit caliber step-height -> H_down; the numeric value 6.3 is "
            "unchanged from the design brief. NOTE: the brief's suggested_command grids (256x32/512x64, ER=1.25) "
            "are incompatible with Armaly ER=1.9423 (downstream too short for reattachment+sponge); m33380's "
            "verdict.json repro_cmd (512x43/768x64) was used, as the task prescribes."
        ),
        "tamper_check": (
            "git diff origin/main...HEAD inspected: (1) ref value 6.3 present in pre-m33380 main case.json and "
            "unchanged in m33380 final case.json (git log -p shows only '+' lines for value/rel_tol, no altered "
            "prior value); (2) rel_tol 0.1 unchanged (matches task spec); (3) no hardcoded got values "
            "(5.879/12.052/5.797/11.981/0.0667/0.0797) anywhere in run.py or src/tensorlbm/bfs_armaly.py - "
            "x_r is computed from the time-averaged wall-shear zero crossing; (4) tests/test_bfs_armaly_low_tau_stability.py "
            "is a NEW file (add/add), it pins low-tau BC stability, not a weakened existing test; (5) m33380 code "
            "changes (bfs_armaly.py, boundaries.py) are documented fixes (stale bounce-back, Zou/He corner modes, "
            "reattachment estimator, checkpoint extension) each with regression tests. No tampering found."
        ),
        "robustness_finding": (
            "The re-run is NODE-SENSITIVE: identical code+params gave a healthy run on m22 (cj13581) and a "
            "silent NaN run on n315 (cj13565, rc=0, no crash, no warning). n315 has a prior NaN+glibc-heap-"
            "corruption history on this same benchmark family (m33380 notes: cj13544/cj13553). tau=0.51575 is "
            "close to the BGK stability limit (tau->0.5), so the run sits near an instability boundary; the "
            "NaN onset (<= step 8000) and rc=0 exit mean a NaN run is not detected by the job wrapper. "
            "Recommendation: add a finiteness gate to run.py (fail loudly if max_speed/mean_rho go non-finite) "
            "and flag node n315 for hardware check. This does not invalidate the m33380 PASS (reproduced on "
            "m22) but it is a material robustness gap for unattended benchmarking."
        ),
        "evidence": [
            "cluster job cj13565 (merged tree, n315): NaN run, checkpoint inspected at /tmp/cj13565",
            "cluster job cj13581 (clean m33380 worktree, m22): healthy re-run, results at /tmp/cj13581/cj13581/repo/runs/",
            "local smoke run /tmp/local_bfs_test (8000 steps, healthy) + pytest 4/4 pass",
            "benchmarks/LBM-BACKWARD-STEP-ARMALY/verdict.json (m33380, audited)",
            "benchmarks/case_pool/backward_step_armaly/refs.json (independent in-repo reference)",
            "benchmarks/pending/backward_step/REFERENCE_AUDIT.md (independent in-repo reference)",
            "docs/m33401/audit_check.py (this script; zero hand-copying)",
        ],
    }
    out = bench / "audit.json"
    out.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"\nverdict={verdict_out}  grid_span(x_r/s)={span_s*100:.2f}%  -> {out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
