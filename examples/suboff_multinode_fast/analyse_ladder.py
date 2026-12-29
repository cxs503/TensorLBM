"""Turn a fetched SUBOFF multi-node ladder rung into an evidence JSON.

Usage::

    python examples/suboff_multinode_fast/analyse_ladder.py \
        --fetch <dir with sres_<tag>.json and timed_<tag>.log> \
        --out docs/evidence/suboff_multinode_scaling_2026-12 \
        --job-id <id> --tag <tag> --nodes N --cpus-per-node C \
        [--ref-ms 244.847] [--ref-ms-min 217.609] [--ref-batch fast] \
        [--waited-s 0] [--wall-s 0] [--rc 0] [--arm ""]

Every number in the report is produced here (zero hand-copying).  The steady-state step time
is taken from the per-step wall recovered out of the timestamped ``FX`` lines of rank 0, with
the first 10 steps of the timed loop dropped as warm-up; the parallel efficiency uses the
slowest rank's mean timed step against the same-batch single-node reference.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics


def read_per_step(path: str) -> list[tuple[int, float]]:
    """(step, epoch_s) for each timestamped ``FX step=`` line of rank 0."""
    out: list[tuple[int, float]] = []
    if not path or not os.path.exists(path):
        return out
    with open(path, errors="replace") as fh:
        for line in fh:
            m = re.match(r"^(\S+) FX step=(\d+)", line)
            if m:
                out.append((int(m.group(2)), float(m.group(1))))
    out.sort()
    return out


def steady_state(per_step: list[tuple[int, float]], drop: int = 10) -> dict:
    """Per-step wall (s) of the timed loop, first ``drop`` steps excluded."""
    dts = []
    for i in range(1, len(per_step)):
        step = per_step[i][0]
        if step <= drop:
            continue
        dt = per_step[i][1] - per_step[i - 1][1]
        if dt > 0:
            dts.append(dt * 1000.0)  # ms
    if not dts:
        return {"n": 0}
    return {
        "n": len(dts),
        "mean_ms": round(statistics.fmean(dts), 3),
        "median_ms": round(statistics.median(dts), 3),
        "min_ms": round(min(dts), 3),
        "max_ms": round(max(dts), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--cpus-per-node", type=int, default=592)
    ap.add_argument("--ref-ms", type=float, default=244.847)
    ap.add_argument("--ref-ms-min", type=float, default=217.609)
    ap.add_argument("--ref-batch", default="fast")
    ap.add_argument("--waited-s", type=float, default=0.0)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--arm", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sres_path = os.path.join(a.fetch, "sres_%s.json" % a.tag)
    timed_path = os.path.join(a.fetch, "timed_%s.log" % a.tag)
    with open(sres_path) as fh:
        d = json.load(fh)
    ranks = sorted(d["ranks"], key=lambda r: r["rank"])
    steps = max(1, int(d.get("steps_done", d.get("steps", 1))))
    per_step = read_per_step(timed_path)
    ss = steady_state(per_step, drop=10)

    ms = [r["ms"] for r in ranks]
    t_step_max = max(ms)  # slowest rank's mean timed step (ms)
    batch = d.get("batch", "?")
    same_batch = batch == a.ref_batch

    rec = {
        "job_id": a.job_id,
        "arm": a.arm,
        "tag": a.tag,
        "nodes": a.nodes,
        "cpus_per_node": a.cpus_per_node,
        "waited_s": a.waited_s,
        "wall_s": a.wall_s,
        "rc": a.rc,
        "node_hours": round(a.nodes * a.wall_s / 3600.0, 4),
        "batch": batch,
        "memtotal_gb": d.get("memtotal_gb"),
        "probe_nodes": d.get("probe_nodes", {}),
        "L": d.get("L"),
        "shape": d.get("shape"),
        "P": d.get("P"),
        "n_nodes": d.get("n_nodes"),
        "p_local": d.get("p_local"),
        "overlap": d.get("overlap"),
        "balance": d.get("balance"),
        "steps": d.get("steps"),
        "steps_done": d.get("steps_done", d.get("steps")),
        "warm": d.get("warm"),
        # rung step time: slowest rank's mean timed step (all timed steps)
        "ms_step_max": round(t_step_max, 3),
        "ms_step_mean": round(statistics.fmean(ms), 3),
        "ms_step_min": round(min(ms), 3),
        "tmin_ms_min": round(min(r["tmin_ms"] for r in ranks), 3),
        # steady state (rank 0 per-step wall, first 10 timed steps dropped)
        "steady": ss,
        # comm / compute profile (per step, ms): mean over ranks and slowest rank
        "halo_ms_step_mean": round(
            sum(r["t_halo"] for r in ranks) / len(ranks) / steps * 1e3, 3
        ),
        "halo_ms_step_max": round(max(r["t_halo"] for r in ranks) / steps * 1e3, 3),
        "red_ms_step_mean": round(
            sum(r["t_red"] for r in ranks) / len(ranks) / steps * 1e3, 3
        ),
        "compute_ms_step_mean": round(
            sum(r["t_compute"] for r in ranks) / len(ranks) / steps * 1e3, 3
        ),
        "setup_s_max": round(max(r["setup_s"] for r in ranks), 2),
        "nodes_seen": sorted({r["node"] for r in ranks}),
        "hosts_per_node": {
            str(nd): sorted({r.get("host_id", "?") for r in ranks if r["node"] == nd})
            for nd in sorted({r["node"] for r in ranks})
        },
        "nzl": [r["nzl"] for r in ranks],
        "nbb": [r["nbb"] for r in ranks],
        "ms_per_rank": [round(r["ms"], 3) for r in ranks],
        "threads": sorted({r["threads"] for r in ranks}),
        "finite_all": all(r.get("finite", False) for r in ranks),
    }

    # single-node reference (same batch) and derived scaling figures
    ref_ms = a.ref_ms if same_batch else None
    rec["ref_single_node_ms"] = a.ref_ms
    rec["ref_single_node_ms_min"] = a.ref_ms_min
    rec["ref_batch"] = a.ref_batch
    rec["same_batch_as_ref"] = same_batch
    if ref_ms is not None and t_step_max > 0:
        rec["speedup_vs_single_node"] = round(ref_ms / t_step_max, 4)
        rec["efficiency"] = round(ref_ms / t_step_max / a.nodes, 4)
        rec["mlups"] = round(
            (d["shape"][0] * d["shape"][1] * d["shape"][2]) / (t_step_max / 1000.0) / 1e6, 1
        )
    # time to 2000 steps: measured if the rung ran 2000 steps, else extrapolated (marked)
    t2000 = None
    if ss.get("n", 0) > 0:
        t2000 = ss["mean_ms"] * 2000.0 / 1000.0
        rec["t2000_s"] = round(t2000, 1)
        rec["t2000_basis"] = (
            "measured" if int(rec["steps_done"]) >= 2000 else "extrapolated_from_steady"
        )
    elif t_step_max > 0:
        rec["t2000_s"] = round(t_step_max * 2000.0 / 1000.0, 1)
        rec["t2000_basis"] = (
            "measured" if int(rec["steps_done"]) >= 2000 else "extrapolated_from_mean"
        )

    out_path = os.path.join(a.out, "rung_%s.json" % (a.job_id or a.tag))
    with open(out_path, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        "RUNG %s nodes=%d batch=%s ms_step_max=%.1f steady_mean=%s t2000=%s eff=%s"
        % (
            a.job_id,
            a.nodes,
            batch,
            t_step_max,
            ss.get("mean_ms", "?"),
            rec.get("t2000_s", "?"),
            rec.get("efficiency", "?"),
        )
    )
    print("WROTE " + out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
