"""Build ``docs/evidence/mn_r3/ledger.json`` from the job reports of the mission.

Only accounting numbers are copied (job id, node count, cores per node, queued seconds, wall
seconds, return code); the reports themselves stay outside the repository because they contain
site information.  The per-job notes are the mission log.

    python examples/suboff_multinode_fast/build_ledger.py --reports <dir with the job reports> \
        --pattern '%s.report.json' --jobs mnr3a_1 mnr3a_2 ... --out docs/evidence/mn_r3/ledger.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

NOTES = {
    "mnr3a_1": "submission rejected by the scheduler (memory request above the node capacity); no node time",
    "mnr3a_2": "micro-benchmark stage hung in the raw-TCP part (peer address from the host name); killed",
    "mnr3a_3": "site launcher semantics wrong (-N is the process count, -nn the node count); 2 processes only",
    "mnr3a_4": "micro-benchmark only (results used); stage B never started",
    "mnr3a_5": "P2 baseline: 2 nodes x 16, equal split, exposed halo, 5 gloo groups, 2000 steps + single-group variant",
    "mnr3c_1": "control: 1 node x 16 (no inter-node link), 300 steps",
    "mnr3a_6": "P3 arms: overlap and measured-cost weighted split",
    "mnr3b_1": "P4: 4 nodes x 16, best arm",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reports", required=True)
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--pattern", default="%s.report.json", help="report file name pattern")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = []
    total = 0.0
    for jid in a.jobs:
        p = os.path.join(a.reports, a.pattern % jid)
        nodes = 2 if jid.startswith("mnr3a") or jid.startswith("mnr3b") else 1
        if jid.startswith("mnr3b"):
            nodes = 4
        if not os.path.exists(p):
            rows.append(
                {
                    "job_id": jid,
                    "nodes": nodes,
                    "cpus_per_node": 256,
                    "waited_s": None,
                    "wall_s": None,
                    "rc": None,
                    "node_hours": 0.0,
                    "note": NOTES.get(jid, "") + " (no report file)",
                }
            )
            continue
        with open(p) as fh:
            d = json.load(fh)
        req = d.get("request", {})
        nodes = int(req.get("nodes", nodes) or nodes)
        waited = d.get("waited_s")
        wall = d.get("wall_s")
        nh = round(nodes * float(wall or 0.0) / 3600.0, 4)
        total += nh
        rows.append(
            {
                "job_id": jid,
                "nodes": nodes,
                "cpus_per_node": int(req.get("cpu", 256) or 256),
                "waited_s": waited,
                "wall_s": wall,
                "rc": d.get("rc"),
                "node_hours": nh,
                "note": NOTES.get(jid, ""),
            }
        )
    doc = {"jobs": rows, "total_node_hours": round(total, 4), "budget_node_hours": 8.0}
    with open(a.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    print("LEDGER " + json.dumps({"jobs": len(rows), "total_node_hours": doc["total_node_hours"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
