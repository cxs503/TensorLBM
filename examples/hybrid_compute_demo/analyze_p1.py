"""Analyze the P1 three-precision GEMM calibration into the report table.

Reads ``<dir>/gemm_*.json`` (one record per NUMA domain, written by
``gemm_bench.py``; the label carries the phase, e.g. ``solo_float64_N2048_d0``
or ``sim_bfloat16_N4096_d7``) and writes ``--out`` with, per (phase, dtype, N):

  - the per-domain median GFLOP/s,
  - the aggregate over the domains that ran that precision,
  - for the ``sim`` phase the per-domain ratio to the ``solo`` measurement
    (the interference of running three precisions at once).

All numbers are read from the run artifacts (no hand copying).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics


def parse_label(label: str):
    """solo|sim _ dtype _ N<n> _ d<domain> -> (phase, dtype, n, domain)."""
    parts = label.split("_")
    if len(parts) != 4 or not parts[2].startswith("N") or not parts[3].startswith("d"):
        return None
    try:
        return parts[0], parts[1], int(parts[2][1:]), int(parts[3][1:])
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="directory with the gemm_*.json records")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    recs = {}
    for path in sorted(glob.glob(os.path.join(a.dir, "gemm_*.json"))):
        try:
            d = json.load(open(path))
        except (OSError, json.JSONDecodeError):
            continue
        label = d.get("label") or os.path.basename(path)[5:-5]
        parsed = parse_label(label)
        if not parsed or d.get("gflops_median") is None:
            continue
        phase, dtype, n, dom = parsed
        recs.setdefault((phase, dtype, n), {})[dom] = {
            "gflops_median": round(float(d["gflops_median"]), 1),
            "gflops_min": round(float(d.get("gflops_min") or 0.0), 1),
            "gflops_max": round(float(d.get("gflops_max") or 0.0), 1),
            "threads": d.get("threads"),
            "n_gemm": d.get("n_gemm"),
        }

    out = {"phases": {}}
    solo = {k: v for k, v in recs.items() if k[0] == "solo"}
    for (phase, dtype, n), doms in sorted(recs.items()):
        vals = [v["gflops_median"] for v in doms.values()]
        entry = {
            "n_domains": len(doms),
            "per_domain_median_gflops": round(statistics.median(vals), 1),
            "per_domain_min_gflops": round(min(vals), 1),
            "per_domain_max_gflops": round(max(vals), 1),
            "aggregate_gflops": round(sum(vals), 1),
            "threads_per_domain": sorted({v["threads"] for v in doms.values()}),
            "domains": {str(k): v for k, v in sorted(doms.items())},
        }
        if phase == "sim":
            ref = solo.get(("solo", dtype, n), {})
            ratios = [
                doms[d]["gflops_median"] / ref[d]["gflops_median"]
                for d in doms
                if d in ref and ref[d]["gflops_median"]
            ]
            if ratios:
                entry["vs_solo_median_ratio"] = round(statistics.median(ratios), 4)
                entry["vs_solo_min_ratio"] = round(min(ratios), 4)
        out["phases"].setdefault(phase, {})["%s_N%d" % (dtype, n)] = entry

    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for phase, entries in out["phases"].items():
        for key, e in sorted(entries.items()):
            if True:
                print(
                    "%-5s %-28s domains=%d per-domain median %.1f GFLOP/s aggregate %.1f %s"
                    % (
                        phase,
                        key,
                        e["n_domains"],
                        e["per_domain_median_gflops"],
                        e["aggregate_gflops"],
                        "vs solo x%.4f" % e["vs_solo_median_ratio"]
                        if "vs_solo_median_ratio" in e
                        else "",
                    )
                )
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
