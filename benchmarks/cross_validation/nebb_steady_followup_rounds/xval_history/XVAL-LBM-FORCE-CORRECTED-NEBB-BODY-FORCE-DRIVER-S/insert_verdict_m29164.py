#!/usr/bin/env python3
"""Insert the maturity-gate verdict for m29164 (round-2 rework of m17759).

Two writes, both driven by the committed artifacts (no hand-typed numbers):

1. ``tensor_maturity_verdicts`` -- the evidence bundle with the *judge-facing*
   keys exactly as the platform judge expects them (plain path strings / bare
   symbols), inserted with ``gate_state='pending'``.  The platform's own
   daemon (``/root/tp-agent/maturity_gate.py``) then adjudicates it from
   ``JUDGE_SCHEME`` and writes back ``confirmed`` / ``reopened``.  The level
   stored here is therefore a *claim* that a machine re-checks, never a
   self-awarded grade.

2. ``tensor_benchmark_cases`` -- the ref-vs-got rows of this round, so the
   anchor has a machine referee (ref source, metric, tolerance, status).

Usage::

    PYTHONPATH=src python benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/insert_verdict_m29164.py \
        [--bundle benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S/artifacts/evidence.json] \
        [--audit-mission 29164] [--dry-run]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NODE = "XVAL-LBM-FORCE-CORRECTED-NEBB-BODY-FORCE-DRIVER-S"
JUDGE_PATH = Path("/root/tp-agent/maturity_gate.py")
PLATFORM_ENV = Path("/root/tensor-ecosystem/TensorPlatform/.env")
JUDGE_KEYS = ("impl_files", "entry", "run_artifacts", "integration_callers",
              "benchmark", "repro_cmd", "tests", "external_anchor")
DETAIL_KEYS = ("impl_files_detail", "entry_detail", "run_artifacts_detail",
               "integration_callers_detail", "tests_detail")


def db_url() -> str:
    """Read the platform DSN at runtime (never hard-code a credential)."""
    for line in PLATFORM_ENV.read_text().splitlines():
        if line.startswith("DATABASE_URL="):
            url = line.split("=", 1)[1].strip()
            # the platform stores the SQLAlchemy flavour; psycopg wants the plain scheme
            return url.replace("postgresql+psycopg://", "postgresql://")
    raise SystemExit("DATABASE_URL not found in the platform .env")


def load_judge():
    spec = importlib.util.spec_from_file_location("maturity_gate", JUDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def judge_bundle(ev: dict, audit_mission: int) -> tuple[int, list[str]]:
    """Replay the platform judge on the bundle (read-only)."""
    mg = load_judge()
    claimed = int(ev.get("claimed_level", 0) or 0)
    return mg.judge(claimed, ev, "TensorLBM", audit_mission)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=f"benchmarks/cross_validation/nebb_steady_followup_rounds/xval_history/{NODE}/artifacts/evidence.json")
    ap.add_argument("--audit-mission", type=int, default=29164)
    ap.add_argument("--scope", default=f"m29164 {NODE}")
    ap.add_argument("--verdict-by", default="m29164-rework2")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    bundle_path = REPO / args.bundle
    ev = json.loads(bundle_path.read_text())
    gate_level, why = judge_bundle(ev, args.audit_mission)
    claimed = int(ev.get("claimed_level", 0) or 0)
    print(f"bundle          : {args.bundle}")
    print(f"claimed level   : L{claimed}")
    print(f"judge replay    : L{gate_level}  why={why}")

    payload = {k: ev[k] for k in JUDGE_KEYS if k in ev}
    for k in DETAIL_KEYS:
        if k in ev:
            payload[k] = ev[k]
    payload["anchor"] = NODE
    payload["audit_mission"] = args.audit_mission
    payload["bundle_path"] = args.bundle
    payload["local_judge_replay"] = {"gate_level": gate_level, "why": why,
                                     "judge_module": str(JUDGE_PATH)}

    bench = ev.get("benchmark", {})
    rows = bench.get("rows", [])
    primary = [r for r in rows if r.get("primary")]
    ref_source = bench.get(
        "reference", "closed-form plane Poiseuille ux(y)=gx/(2 nu) y (H-y)")
    bench_rows = [
        {
            "anchor_slug": NODE,
            "case_name": f"nebb_force_corrected_poiseuille_2d_{r['case']}",
            "ref_source": ref_source,
            "metric": ("max|got-ref|/max|ref| of the steady ux(y) profile "
                       f"(ny={r['ny']}, nu={r['nu']}, gx={r['gx']}, scheme={r['scheme']})"),
            # register the *stricter* ecosystem bar (3 %); the owner bar (15 %) stays
            # in the metric text and in the evidence bundle's pre-declared tolerance
            "tolerance": str(bench.get("tolerance_stretch_3pct", r.get("tolerance", "0.15"))),
            "repo": "TensorLBM",
            "status": "passed" if r.get("pass") else "failed",
        }
        for r in primary
    ]
    print(f"benchmark rows  : {len(bench_rows)} (primary arms)")

    if args.dry_run:
        print(json.dumps({"verdict_evidence_keys": sorted(payload),
                          "benchmark_rows": bench_rows}, indent=2)[:2000])
        return 0

    import psycopg

    with psycopg.connect(db_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, gate_state, level FROM tensor_maturity_verdicts "
                "WHERE repo=%s AND scope=%s AND verdict_by=%s",
                ("TensorLBM", args.scope, args.verdict_by))
            row = cur.fetchone()
            if row:
                cur.execute(
                    "UPDATE tensor_maturity_verdicts SET evidence=%s, level=%s, "
                    "gate_state='pending', gate_level=NULL, gate_note=NULL, mission_id=%s "
                    "WHERE id=%s",
                    (json.dumps(payload, ensure_ascii=False), claimed,
                     args.audit_mission, row[0]))
                verdict_id = row[0]
                print(f"verdict updated : id={verdict_id} (was {row[1]}, level {row[2]})")
            else:
                cur.execute(
                    "INSERT INTO tensor_maturity_verdicts "
                    "(repo, scope, mission_id, level, evidence, verdict_by, gate_state) "
                    "VALUES (%s, %s, %s, %s, %s, %s, 'pending') RETURNING id",
                    ("TensorLBM", args.scope, args.audit_mission, claimed,
                     json.dumps(payload, ensure_ascii=False), args.verdict_by))
                verdict_id = cur.fetchone()[0]
                print(f"verdict inserted: id={verdict_id} gate_state=pending")

            for b in bench_rows:
                cur.execute(
                    "SELECT id, status FROM tensor_benchmark_cases "
                    "WHERE anchor_slug=%s AND case_name=%s",
                    (b["anchor_slug"], b["case_name"]))
                existing = cur.fetchone()
                if existing:
                    cur.execute(
                        "UPDATE tensor_benchmark_cases SET ref_source=%s, metric=%s, "
                        "tolerance=%s, repo=%s, status=%s, passed_at=CASE WHEN %s='passed' "
                        "THEN now() ELSE passed_at END WHERE id=%s",
                        (b["ref_source"], b["metric"], b["tolerance"], b["repo"],
                         b["status"], b["status"], existing[0]))
                    print(f"bench updated   : id={existing[0]} {b['case_name']} -> {b['status']}")
                else:
                    cur.execute(
                        "INSERT INTO tensor_benchmark_cases "
                        "(anchor_slug, case_name, ref_source, metric, tolerance, repo, status, passed_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, CASE WHEN %s='passed' THEN now() ELSE NULL END) "
                        "RETURNING id",
                        (b["anchor_slug"], b["case_name"], b["ref_source"], b["metric"],
                         b["tolerance"], b["repo"], b["status"], b["status"]))
                    print(f"bench inserted : id={cur.fetchone()[0]} {b['case_name']} -> {b['status']}")
    print(f"verdict id={verdict_id}; the platform daemon adjudicates gate_state in its next cycle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
