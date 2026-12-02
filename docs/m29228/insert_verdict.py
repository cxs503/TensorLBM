#!/usr/bin/env python3
"""Board-audit m29228: land the m23049 maturity verdict (idempotent).

INSERT ... ON CONFLICT (repo, scope, verdict_by) DO UPDATE.
Run: python3 docs/m29228/insert_verdict.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

DSN = os.environ.get(
    "TP_PG_DSN",
    "host=127.0.0.1 port=5432 dbname=tensorplatform user=foundation "
    "password=uGTN-KwuQv_7l8Tw0MMWUx_kf-nF2Rzz")
ROOT = Path(__file__).resolve().parent
REPO = "TensorLBM"
SCOPE = "m23049 XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI"
MISSION = 29228
LEVEL = 3
BY = "board-audit"


def psql(sql: str) -> str:
    env = dict(os.environ, PGPASSWORD="uGTN-KwuQv_7l8Tw0MMWUx_kf-nF2Rzz")
    out = subprocess.run(
        ["psql", "-h", "127.0.0.1", "-p", "5432", "-U", "foundation",
         "-d", "tensorplatform", "-At", "-c", sql],
        capture_output=True, text=True, env=env, check=True)
    return out.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    evidence = json.loads((ROOT / "verdict_m23049.json").read_text())
    ev_sql = "'" + json.dumps(evidence, ensure_ascii=False).replace("'", "''") + "'"

    sql = f"""
INSERT INTO tensor_maturity_verdicts
  (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('{REPO}', '{SCOPE}', {MISSION}, {LEVEL}, {ev_sql}, '{BY}')
ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET
  mission_id = EXCLUDED.mission_id,
  level = EXCLUDED.level,
  evidence = EXCLUDED.evidence
RETURNING id;
"""
    if args.dry_run:
        print(sql)
        return 0
    vid = psql(sql).splitlines()[0].strip()
    print(f"verdict id={vid} repo={REPO} scope={SCOPE} level={LEVEL} by={BY}")
    row = psql(
        "SELECT level, gate_state, created_at FROM tensor_maturity_verdicts "
        f"WHERE id={vid}")
    print("row:", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
