#!/usr/bin/env python3
"""Board cross-audit (交差核验) verdict for mission m27819 — anchor LBM-SUBOFF-BENCH (TensorLBM).

Verification, not re-do. Inserts one row into tensor_maturity_verdicts.

Findings (all re-derived by this audit, not copied from the subject):
  R1 registry : tensor_benchmark_cases WHERE anchor_slug='LBM-SUBOFF-BENCH' -> 0 rows;
                no SUBOFF-like anchor_slug/case_name anywhere in the table.
  R2 triple   : commit 965d1cac0 adds 2 req/ REQUEST files (99 SDAA) + probe/runner
                regularized-collision wiring + LEDGER R19; NO res/ result file,
                NO ref-vs-got numbers, NO verified repro_cmd.
  R3 self     : mission result headline + LEDGER R19 both state resistance accuracy
                NOT verified; only a single CPU unit test (test_rlbm.py) passed.
  R4 reports  : GET /tensor/reports?mission_id=27819 -> 0 reports.
Level: L1 (math/unit verification). Anchor L4 (benchmark verification) not met.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def dsn_from_env(path="/root/tensor-ecosystem/TensorPlatform/.env"):
    for line in open(path):
        if line.startswith("DATABASE_URL="):
            return line.split("=", 1)[1].strip().replace("postgresql+psycopg://",
                                                         "postgresql://")
    raise SystemExit("no DATABASE_URL")


def main():
    import psycopg
    dsn = dsn_from_env()
    ev = {
        "impl_files": [
            "src/tensorlbm/suboff_wallmodel_les_runner.py",
            "BB/suboff_loop/force_observer_probe.py",
        ],
        "impl_pointers": {
            "src/tensorlbm/suboff_wallmodel_les_runner.py:63": "import collide_rlbm3d",
            "src/tensorlbm/suboff_wallmodel_les_runner.py:177": "collision_kernel: str = 'bgk_smag' (config field)",
            "src/tensorlbm/suboff_wallmodel_les_runner.py:599-608": "collision_kernel dispatch incl. 'rlbm' -> collide_rlbm3d",
            "BB/suboff_loop/force_observer_probe.py:30": "'regularized-collision' comparison option",
            "BB/suboff_loop/force_observer_probe.py:127-128": "arm_config collision_kernel rlbm(bgk baseline)/rlbm(candidate)",
            "BB/suboff_loop/force_observer_probe.py:193": "probe schema suboff-regularized-collision-probe/v1",
        },
        "entry": [
            "BB/suboff_loop/force_observer_probe.py --comparison regularized-collision (request only, not executed)",
        ],
        "run_artifacts": [],
        "run_artifacts_note": "NONE. commit 965d1cac0 adds only 2 req/ REQUEST files "
                              "(force-regularized-r19-aff1-l64.json, force-regularized-r19-aff8-l64.json) "
                              "for 99 SDAA; git ls-tree 965d1cac0 BB/suboff_loop/res/ has no r19/regularized result.",
        "tests": [
            "tests/test_rlbm.py::TestCollideRLBM3D::test_pi_neq_relaxed_correctly (1 passed, 5.96s, local CPU short test per mission self-report)",
        ],
        "integration_callers": [
            "BB/suboff_loop/force_observer_probe.py:127-128 drives SuboffWallModelLesConfig.collision_kernel",
        ],
        "benchmark": {
            "anchor": "LBM-SUBOFF-BENCH",
            "criterion_source": "tensor_benchmark_cases WHERE anchor_slug='LBM-SUBOFF-BENCH'",
            "registry_rows": 0,
            "ref": None,
            "got": None,
            "tolerance": None,
            "passed": None,
            "note": "0 rows in the benchmark judge table for this anchor (and no SUBOFF-like "
                    "anchor/case anywhere). No ref-vs-got numbers exist; mission self-report "
                    "states '阻力精度尚未验证' and '99 SDAA 对拍和回归待执行'. Anchor L4 NOT met.",
        },
        "repro_cmd": None,
        "repro_cmd_note": "req/ files carry a cmd (force_observer_probe.py --comparison "
                          "regularized-collision, 8 CPU/32GB/7200s) but it is a PENDING 99 SDAA "
                          "request, not a verified reproduction; no simulation run on the scheduling node.",
        "external_anchor": "DARPA SUBOFF trials (Liu & Huang 1998, CRDKNSWC/HD-1298-11, DTIC ADA359226) "
                           "per mission goal; NOT reached by m27819 (no got values).",
        "audit_artifacts": [
            "docs/m29261/audit_m27819.json",
            "docs/m29261/M29261_BOARD_AUDIT.md",
        ],
        "overclaim": "Board lists m27819 as 'LBM-SUBOFF-BENCH 全部行业基准算准' but m27819 is a "
                     "development round (R19) with no benchmark got values; anchor not achieved.",
        "level_rationale": "L1: only verified substance is a single CPU unit test + static checks. "
                           "No run_artifacts, no ref-vs-got, no verified repro_cmd, 0 registry rows. "
                           "Anchor requires L4 (benchmark verification). Overclaim -> low level.",
    }
    with psycopg.connect(dsn) as c, c.cursor() as cur:
        cur.execute("SELECT count(*) FROM tensor_maturity_verdicts WHERE mission_id=27819")
        if cur.fetchone()[0] > 0:
            print("verdict already exists for m27819; not inserting")
            return
        cur.execute("INSERT INTO tensor_maturity_verdicts "
                    "(repo, scope, mission_id, level, evidence, verdict_by) "
                    "VALUES (%s,%s,%s,%s,%s::jsonb,%s) RETURNING id",
                    ("TensorLBM", "m27819 LBM-SUBOFF-BENCH", 27819, 1,
                     json.dumps(ev, ensure_ascii=False), "board-audit"))
        vid = cur.fetchone()[0]
        c.commit()
    print("verdict id", vid)


if __name__ == "__main__":
    main()
