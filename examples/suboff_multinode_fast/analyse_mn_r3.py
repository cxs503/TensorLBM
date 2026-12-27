"""Turn a fetched MN-R3 job directory into the evidence JSON files of ``docs/evidence/mn_r3``.

Usage::

    python examples/suboff_multinode_fast/analyse_mn_r3.py \
        --fetch <dir with probe/probe_rank*.json, sres_<tag>.json, fx_<tag>.txt> \
        --ref-fx <single-node fx file> --out docs/evidence/mn_r3 --job-id <id> \
        [--nodes 2] [--cpus 256] [--waited-s 0] [--wall-s 0] [--rc 0]

Only ``.json`` / ``.txt`` results are copied; nothing that could carry site information (job
logs, interface maps) is written.  Every number in the report is produced here.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def read_fx(path: str) -> dict[int, tuple[float, float, float]]:
    out: dict[int, tuple[float, float, float]] = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            out[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", required=True)
    ap.add_argument("--ref-fx", default="")
    ap.add_argument("--ref-ms", type=float, default=244.847)
    ap.add_argument("--ref-ms-min", type=float, default=217.609)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--nodes", type=int, default=2)
    ap.add_argument("--cpus", type=int, default=256)
    ap.add_argument("--waited-s", type=float, default=0.0)
    ap.add_argument("--wall-s", type=float, default=0.0)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--arm", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- micro-benchmark records
    probes = []
    for p in sorted(glob.glob(os.path.join(a.fetch, "probe", "probe_rank*.json"))):
        with open(p) as fh:
            probes.append(json.load(fh))
    if probes:
        with open(os.path.join(a.out, "probe_%s.json" % a.job_id), "w") as fh:
            json.dump({"job_id": a.job_id, "records": probes}, fh, indent=1)

    # ---- full-node run record(s)
    docs = []
    for p in sorted(glob.glob(os.path.join(a.fetch, "sres_*.json"))):
        with open(p) as fh:
            docs.append((os.path.basename(p), json.load(fh)))
    summary = []
    for name, d in docs:
        ranks = sorted(d["ranks"], key=lambda r: r["rank"])
        steps = max(1, int(d.get("steps_done", d.get("steps", 1))))
        ms = [r["ms"] for r in ranks]
        t_step = max(ms)
        rec = {
            "file": name,
            "job_id": a.job_id,
            "arm": a.arm,
            "L": d["L"],
            "shape": d["shape"],
            "P": d["P"],
            "n_nodes": d["n_nodes"],
            "p_local": d["p_local"],
            "overlap": d["overlap"],
            "balance": d["balance"],
            "steps": d["steps"],
            "steps_done": d.get("steps_done", d["steps"]),
            "ms_step_max": round(t_step, 3),
            "ms_step_mean": round(sum(ms) / len(ms), 3),
            "ms_step_min": round(min(ms), 3),
            "tmin_ms_min": round(min(r["tmin_ms"] for r in ranks), 3),
            "halo_ms_step_mean": round(
                sum(r["t_halo"] for r in ranks) / len(ranks) / steps * 1e3, 3
            ),
            "halo_ms_step_max": round(max(r["t_halo"] for r in ranks) / steps * 1e3, 3),
            "red_ms_step_mean": round(sum(r["t_red"] for r in ranks) / len(ranks) / steps * 1e3, 3),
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
            "z0": [r["z0"] for r in ranks],
            "nbb": [r["nbb"] for r in ranks],
            "ms_per_rank": [round(r["ms"], 3) for r in ranks],
            "threads": sorted({r["threads"] for r in ranks}),
            "ncpu": sorted({r["ncpu"] for r in ranks}),
        }
        rec["speedup_vs_single_node"] = round(a.ref_ms / t_step, 4)
        rec["efficiency"] = round(a.ref_ms / t_step / a.nodes, 4)
        rec["mlups"] = round(
            d["shape"][0] * d["shape"][1] * d["shape"][2] / (t_step * 1e-3) / 1e6, 1
        )
        # fx comparison against the single-node reference
        fx_path = os.path.join(a.fetch, "fx_%s.txt" % name[5:-5])
        if a.ref_fx and os.path.exists(fx_path):
            ref = read_fx(a.ref_fx)
            got = read_fx(fx_path)
            rows = []
            for k in sorted(set(ref) & set(got)):
                rel = abs(got[k][0] - ref[k][0]) / max(1e-12, abs(ref[k][0]))
                rows.append({"step": k, "fx": got[k][0], "ref": ref[k][0], "rel": rel})
            rec["fx_vs_single_node"] = {
                "n_points": len(rows),
                "max_rel": round(max(r["rel"] for r in rows), 9) if rows else None,
                "rows": rows,
            }
        summary.append(rec)
        with open(os.path.join(a.out, "%s.json" % name[:-5]), "w") as fh:
            json.dump(d, fh, indent=1)
        if os.path.exists(fx_path):
            with (
                open(fx_path) as fh,
                open(os.path.join(a.out, "fx_%s.txt" % name[5:-5]), "w") as out,
            ):
                out.write(fh.read())

    with open(os.path.join(a.out, "summary_%s.json" % a.job_id), "w") as fh:
        json.dump(
            {
                "job_id": a.job_id,
                "arm": a.arm,
                "nodes": a.nodes,
                "cpus_per_node": a.cpus,
                "waited_s": a.waited_s,
                "wall_s": a.wall_s,
                "rc": a.rc,
                "node_hours": round(a.nodes * a.wall_s / 3600.0, 4),
                "ref_single_node_ms": a.ref_ms,
                "ref_single_node_ms_min": a.ref_ms_min,
                "runs": summary,
            },
            fh,
            indent=1,
        )
    print("ANALYSED " + json.dumps({"job": a.job_id, "runs": len(summary), "probes": len(probes)}))
    for r in summary:
        print(
            "RUN %s arm=%s t=%.3f ms (min %.3f) S=%.3f eff=%.3f halo=%.2f/%.2f ms red=%.2f ms steps=%d"
            % (
                r["file"],
                r["arm"],
                r["ms_step_max"],
                r["tmin_ms_min"],
                r["speedup_vs_single_node"],
                r["efficiency"],
                r["halo_ms_step_mean"],
                r["halo_ms_step_max"],
                r["red_ms_step_mean"],
                r["steps_done"],
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
