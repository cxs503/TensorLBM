#!/usr/bin/env python3
"""Assemble results/: merge frozen + new scores, build the isolation table and
the run metadata used by the report writer.

    PYTHONPATH=src python3 docs/m35570/assemble.py
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
RUNS = HERE / "runs"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dfg_isolation as di  # noqa: E402


def main() -> int:
    scores = {}
    for p in sorted(RES.glob("scores_*.json")):
        if p.name == "scores_all.json":
            continue
        scores.update(json.loads(p.read_text()))
    (RES / "scores_all.json").write_text(json.dumps(scores, indent=1))

    meta = {}
    for p in sorted(RUNS.glob("run_*.json")):
        r = json.loads(p.read_text())
        tag = r.get("tag", p.stem.replace("run_", ""))
        meta[tag] = {
            "D_cells": r["D_cells"], "u_mean_lb": r["u_mean_lb"], "seed_ampl": r.get("seed_ampl"),
            "n_steps": r["n_steps"], "wall_s": r["wall_s"], "nx": r["nx"], "ny": r["ny"],
            "tau": r["tau"], "cl_amp_peakpick_legacy": r["cl_amp_peakpick_legacy"],
            "cl_amp_library": r["cl_amp"],
            "library_peakpick_excess_pct": r["cl_amp_stats"].get("peakpick_excess_pct"),
            "library_warning": r["cl_amp_stats"].get("warning"),
            "cd": r["cd"], "st": r["st"], "dp": r["dp"],
            "field_file": r.get("field_file"),
            "source": "local" if tag.startswith("local_") else "cluster",
            "series_file": r.get("series_file"),
        }
    (RES / "runs_meta.json").write_text(json.dumps(meta, indent=1))

    table = di.build_table(scores)
    (RES / "isolation_table.json").write_text(json.dumps(table, indent=1))
    print(json.dumps({"n_scores": len(scores), "n_runs": len(meta),
                      "verdict": table["verdict"]["machine_criterion_pass"],
                      "finest": table["verdict"]["finest_series"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
