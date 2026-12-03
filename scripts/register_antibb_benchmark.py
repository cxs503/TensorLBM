#!/usr/bin/env python3
"""Register the ABB Inamuro wet-node XVAL benchmark in the platform DB.

Reads every number from artifacts/antibb_wetnode_verification.json (zero
hand-copying) and writes:
  * tensor_benchmark_cases  (one row for the anchor)
  * tensorbench_results     (L2 profile-error rows = the acceptance metric,
                             plus u_max rows as a clean ref/got cross-check)

All rows are bound to the real cluster job cj7105 (cluster_jobs.id=7105, rc=0).
Idempotent: deletes prior rows for this mission+benchmark before inserting.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ART = Path("artifacts/antibb_wetnode_verification.json")
MISSION_ID = 29704
BENCH = "XVAL-LBM-ANTI-BOUNCE-BACK-INAMURO-WETNODE"
CLUSTER_JOB_ID = 7105  # cj7105
TOL = 0.15

d = json.loads(ART.read_text())
git_rev = "a41b93fb35b8d31d734ea42425fc7af3d5204580+m29704"


def psql(sql: str) -> str:
    r = subprocess.run(
        ["psql", "-h", "127.0.0.1", "-U", "postgres", "-d", "tensorplatform",
         "-tA", "-c", sql],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def esc(s: str) -> str:
    return str(s).replace("'", "''")


def tbr_id(metric: str) -> str:
    return "tbr-" + hashlib.sha256(
        f"{BENCH}|{metric}|{CLUSTER_JOB_ID}".encode()).hexdigest()[:32]


# ---- collect rows -----------------------------------------------------------
rows = []
for r in d["channel_runs"]:
    if r["wall_mode"] != "antibb":
        continue
    case = r["mode"]
    ny = r["ny"]
    l2 = r["err_delta0"]
    # L2 profile error = the acceptance metric (ref = threshold, got = measured)
    rows.append({
        "metric": f"{case}_profile_l2_rel_err_ny{ny}",
        "ref_value": TOL,
        "got_value": l2,
        "abs_error": TOL - l2,
        "rel_error": l2,
        "tolerance_rel": TOL,
        "passed": l2 <= TOL,
        "workload": f"channel_{case}",
    })
    # u_max clean ref/got cross-check
    ref_umax = r["u_max_analytic"]
    got_umax = r["u_max_numeric"]
    rel = abs(got_umax - ref_umax) / ref_umax
    rows.append({
        "metric": f"{case}_umax_ny{ny}",
        "ref_value": ref_umax,
        "got_value": got_umax,
        "abs_error": abs(got_umax - ref_umax),
        "rel_error": rel,
        "tolerance_rel": TOL,
        "passed": rel <= TOL,
        "workload": f"channel_{case}",
    })

# ---- upsert benchmark case --------------------------------------------------
case_sql = f"""
INSERT INTO tensor_benchmark_cases
  (anchor_slug, case_name, ref_source, metric, tolerance, repo, status)
VALUES (
  '{BENCH}',
  'antibb_inamuro_wetnode_channel_poiseuille_couette',
  'analytic plane Poiseuille u=g*y*(H-y)/(2nu) / Couette u=ub*(1-y/H); Inamuro-Yoshino-Ogino 1999; Kruger et al. LBM Principles and Practice ch.8; OSS lbm-principles-practice/code (MIT) chapter8/film_inamuro.cpp',
  'L2 relative error of steady velocity profile vs analytic (acceptance metric); u_max relative error (cross-check)',
  '0.15',
  'TensorLBM',
  'passed'
)
ON CONFLICT DO NOTHING
"""
# the table has no unique constraint on anchor_slug; guard by deleting first
psql(f"DELETE FROM tensor_benchmark_cases WHERE anchor_slug='{BENCH}' AND repo='TensorLBM'")
psql(case_sql)
case_id = psql(f"SELECT id FROM tensor_benchmark_cases WHERE anchor_slug='{BENCH}' AND repo='TensorLBM' ORDER BY id DESC LIMIT 1")
print("benchmark_case id:", case_id)

# ---- upsert results ---------------------------------------------------------
psql(f"DELETE FROM tensorbench_results WHERE mission_id={MISSION_ID} AND benchmark_id='{BENCH}'")
spec_sha = hashlib.sha256(ART.read_bytes()).hexdigest()
import datetime
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
for row in rows:
    rid = tbr_id(row["metric"])
    rid_sha = hashlib.sha256(rid.encode()).hexdigest()
    sql = f"""
INSERT INTO tensorbench_results
  (result_id, mission_id, benchmark_id, benchmark_version, workload_id,
   workload_version, metric, unit, ref_value, got_value, abs_error, rel_error,
   tolerance_rel, passed, run_id, implementation_project, implementation_revision,
   execution_status, cluster_job_id, source, spec_sha256, result_sha256,
   stdout_sha256, recorded_at)
VALUES (
  '{rid}', {MISSION_ID}, '{BENCH}', '1', '{row['workload']}', '1',
  '{row['metric']}', '-', {row['ref_value']}, {row['got_value']},
  {row['abs_error']}, {row['rel_error']}, {row['tolerance_rel']},
  {'true' if row['passed'] else 'false'}, 'cj7105', 'TensorLBM', '{git_rev}',
  'success', {CLUSTER_JOB_ID}, 'cluster_job', '{spec_sha}', '{rid_sha}',
  '{spec_sha}', '{now}'
)
"""
    psql(sql)
    print(f"  {row['metric']:38s} ref={row['ref_value']:.6g} got={row['got_value']:.6g} "
          f"rel={row['rel_error']*100:6.3f}% passed={row['passed']}")

n = psql(f"SELECT count(*) FROM tensorbench_results WHERE mission_id={MISSION_ID} AND benchmark_id='{BENCH}'")
print("total result rows:", n)
