#!/usr/bin/env python3
"""X255 comparison: read the four lattice-arm run JSONs and emit a
zero-hand-copy comparison table (D3Q19 vs D3Q27 C_T at matched step counts).

The absolute C_T values are coarse-grid early transients (not
protocol-stationary); the discriminating quantity is the *relative*
difference between the two lattices at the same resolution and step count.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="/tmp/x255_runs")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs_dir = Path(args.runs_dir)

    arms = {}
    for f in sorted(runs_dir.glob("L*_d3q*.json")):
        d = _load(f)
        L = d["parameters"]["L_lat"]
        lat = d["parameters"]["lattice"]
        steps = d["parameters"]["completed_steps"]
        arms[(L, lat)] = {
            "file": f.name,
            "steps": steps,
            "ct_mean": d["result"]["ct_mean"],
            "ct_first_half_mean": d["result"]["ct_first_half_mean"],
            "ct_second_half_mean": d["result"]["ct_second_half_mean"],
            "ct_min": d["result"]["ct_min"],
            "ct_max": d["result"]["ct_max"],
            "stationary": d["result"]["stationary"],
            "s_per_step": d["result"]["s_per_step"],
            "wall_s": d["result"]["wall_s"],
            "nx": d["parameters"]["nx"],
            "ny": d["parameters"]["ny"],
            "nz": d["parameters"]["nz"],
            "cells_total": d["parameters"]["cells_total"],
            "D_lat": d["parameters"]["D_lat"],
            "tau": d["parameters"]["tau"],
            "u_in_lat": d["parameters"]["u_in_lat"],
            "Re": d["parameters"]["Re"],
            "Ma": d["parameters"]["Ma"],
        }

    comparisons = []
    for L in sorted({k[0] for k in arms}):
        a19 = arms.get((L, "D3Q19"))
        a27 = arms.get((L, "D3Q27"))
        if not a19 or not a27:
            continue
        if a19["steps"] != a27["steps"]:
            continue  # only compare matched step counts
        ct19 = a19["ct_mean"]
        ct27 = a27["ct_mean"]
        rel = (ct27 - ct19) / ct19 if ct19 else None
        comparisons.append({
            "L_lat": L,
            "steps": a19["steps"],
            "D_lat": a19["D_lat"],
            "cells_total": a19["cells_total"],
            "tau": a19["tau"],
            "ct_d3q19": ct19,
            "ct_d3q27": ct27,
            "rel_diff_d3q27_vs_d3q19": rel,
            "abs_diff": (ct27 - ct19) if rel is not None else None,
            "d3q19_stationary": a19["stationary"],
            "d3q27_stationary": a27["stationary"],
            "d3q19_ct_range": [a19["ct_min"], a19["ct_max"]],
            "d3q27_ct_range": [a27["ct_min"], a27["ct_max"]],
            "d3q19_s_per_step": a19["s_per_step"],
            "d3q27_s_per_step": a27["s_per_step"],
        })

    # sign consistency across resolutions
    signs = [c["rel_diff_d3q27_vs_d3q19"] for c in comparisons
             if c["rel_diff_d3q27_vs_d3q19"] is not None]
    sign_flip = bool(signs) and any(s > 0 for s in signs) and any(s < 0 for s in signs)
    result = {
        "schema": "suboff-x255-compare/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "note": (
            "Coarse-grid early transients; absolute C_T not protocol-stationary. "
            "Discriminating quantity = relative D3Q27-vs-D3Q19 difference at "
            "matched resolution and step count."
        ),
        "comparisons": comparisons,
        "sign_flip_across_resolutions": bool(sign_flip),
        "n_comparisons": len(comparisons),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    import os
    os.replace(tmp, out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
