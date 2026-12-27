"""Print a per-rank table and aggregates from a full-node ``sres_<tag>.json`` record."""

from __future__ import annotations

import json
import sys


def main() -> int:
    path = sys.argv[1]
    with open(path) as fh:
        d = json.load(fh)
    keys = ("L", "shape", "P", "n_nodes", "p_local", "steps", "steps_done", "overlap", "balance")
    print("SUMMARY " + json.dumps({k: d.get(k) for k in keys}))
    ranks = sorted(d["ranks"], key=lambda r: r["rank"])
    print(
        "RANKHDR rank node local host z0 nzl nbb ms tmin_ms t_compute t_halo t_red threads ncpu setup_s"
    )
    for r in ranks:
        print(
            "RANKREC %d %d %d %s %d %d %d %.3f %.3f %.3f %.3f %.3f %d %d %.2f"
            % (
                r["rank"],
                r["node"],
                r["local_rank"],
                r.get("host_id", "?"),
                r["z0"],
                r["nzl"],
                r["nbb"],
                r["ms"],
                r["tmin_ms"],
                r["t_compute"],
                r["t_halo"],
                r["t_red"],
                r["threads"],
                r["ncpu"],
                r["setup_s"],
            )
        )
    ms = [r["ms"] for r in ranks]
    n = max(1, int(d.get("steps_done", d.get("steps", 1))))
    agg = {
        "ranks": len(ranks),
        "ms_mean": round(sum(ms) / len(ms), 3),
        "ms_max": round(max(ms), 3),
        "ms_min": round(min(ms), 3),
        "tmin_ms_min": round(min(r["tmin_ms"] for r in ranks), 3),
        "halo_ms_per_step_max": round(max(r["t_halo"] for r in ranks) / n * 1000.0, 3),
        "halo_ms_per_step_mean": round(
            sum(r["t_halo"] for r in ranks) / len(ranks) / n * 1000.0, 3
        ),
        "red_ms_per_step_mean": round(sum(r["t_red"] for r in ranks) / len(ranks) / n * 1000.0, 3),
        "compute_ms_per_step_mean": round(
            sum(r["t_compute"] for r in ranks) / len(ranks) / n * 1000.0, 3
        ),
        "setup_s_max": round(max(r["setup_s"] for r in ranks), 2),
        "nodes_seen": sorted({r["node"] for r in ranks}),
        "hosts_per_node": {
            str(nd): sorted({r.get("host_id", "?") for r in ranks if r["node"] == nd})
            for nd in sorted({r["node"] for r in ranks})
        },
    }
    print("AGG " + json.dumps(agg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
