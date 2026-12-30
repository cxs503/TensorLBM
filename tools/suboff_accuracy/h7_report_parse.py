#!/usr/bin/env python3
"""H7: parse run_compute job logs into a machine-readable H7 result table.

The run_compute fetch path returns 0-byte packages (node-side output is
cleaned up), so the authoritative result is the job log
``cluster/jobs/cj<id>.log`` (a JSON line with ``output_tail``).  This script
parses those logs for the H7 lane and writes ``docs/suboff_accuracy/
H7_collision_closure_results.json`` (the zero-hand-copy source for the
report).

Usage:
    python3 tools/suboff_accuracy/h7_report_parse.py \
        --logs /root/tp-agent/cluster/jobs/cj17064.log \
        --logs /root/tp-agent/cluster/jobs/cj17074.log ...
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Header line: "D3Q19 BGK cs=0.0: Re=1e+05 tau=0.500162 grid=180x68x68 cells=832,320 ft=3000 steps"
HEADER_RE = re.compile(
    r"(?P<op>D3Q\d+\s+\w+[+\w]*)\s+cs=(?P<cs>[0-9.]+):\s+"
    r"Re=(?P<re>[0-9e.+-]+)\s+tau=(?P<tau>[0-9.]+)\s+"
    r"grid=(?P<nx>\d+)x(?P<ny>\d+)x(?P<nz>\d+)\s+cells=(?P<cells>[\d,]+)\s+"
    r"ft=(?P<ft>\d+)\s+steps"
)
# Result line: "RESULT D3Q19 BGK cs=0.0 Re=1e+05: Ct=0.00000 (f=0.00000 p=0.00000) half_diff=None ci95=None stationary=False drift=7.51e-08 diverged=715 wall_s=562"
RESULT_RE = re.compile(
    r"RESULT\s+(?P<op>D3Q\d+\s+\w+[+\w]*)\s+cs=(?P<cs>[0-9.]+)\s+"
    r"Re=(?P<re>[0-9e.+-]+):\s+Ct=(?P<ct>[0-9.eE+-]+)\s+"
    r"\(f=(?P<cf>[0-9.eE+-]+)\s+p=(?P<cp>[0-9.eE+-]+)\)\s+"
    r"half_diff=(?P<hd>[0-9.eE+-]+|None)\s+ci95=(?P<ci>[0-9.eE+-]+|None)\s+"
    r"stationary=(?P<st>False|True)\s+drift=(?P<dr>[0-9.eE+-]+)\s+"
    r"diverged=(?P<dv>[0-9]+|None)\s+wall_s=(?P<ws>[0-9.]+)"
)
STEP_RE = re.compile(
    r"step\s+(?P<step>\d+):\s+Ct_f=(?P<cf>[0-9.+-]+)\s+Ct_p=(?P<cp>[0-9.+-]+)\s+"
    r"Ct=(?P<ct>[0-9.+-]+)\s+(?P<ms>\d+)ms/step"
)


def _f(v: str | None):
    if v is None or v == "None":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def parse_log(path: str) -> dict:
    """Parse one job log JSON line into a result dict."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return {"log": path, "error": "not-json"}
    tail = d.get("output_tail", "")
    rm = RESULT_RE.search(tail)
    hm = HEADER_RE.search(tail)
    if not rm:
        return {
            "log": path, "job_id": d.get("job_id"), "rc": d.get("rc"),
            "node": d.get("node"), "error": "no-RESULT-line",
            "output_tail": tail[:400],
        }
    g = rm.groupdict()
    h = hm.groupdict() if hm else {}
    steps = []
    for sm in STEP_RE.finditer(tail):
        steps.append({k: _f(v) for k, v in sm.groupdict().items() if k != "step"})
    return {
        "log": path,
        "job_id": d.get("job_id"),
        "rc": d.get("rc"),
        "node": d.get("node"),
        "op": g["op"],
        "cs": _f(g["cs"]),
        "re": _f(g["re"]),
        "tau": _f(h.get("tau")),
        "nx": int(h["nx"]) if h.get("nx") else None,
        "ny": int(h["ny"]) if h.get("ny") else None,
        "nz": int(h["nz"]) if h.get("nz") else None,
        "cells": int(h["cells"].replace(",", "")) if h.get("cells") else None,
        "flow_through": int(h["ft"]) if h.get("ft") else None,
        "Ct": _f(g["ct"]),
        "Ct_f": _f(g["cf"]),
        "Ct_p": _f(g["cp"]),
        "half_diff": _f(g["hd"]),
        "ci95": _f(g["ci"]),
        "stationary": g["st"] == "True",
        "drift": _f(g["dr"]),
        "diverged": _f(g["dv"]),
        "wall_s": _f(g["ws"]),
        "last_steps": steps[-3:] if steps else [],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", action="append", required=True)
    ap.add_argument("--out", default="docs/suboff_accuracy/H7_collision_closure_results.json")
    a = ap.parse_args()
    rows = [parse_log(p) for p in a.logs]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {out}")
    for r in rows:
        print(f"  {r.get('job_id')} {r.get('op')} Re={r.get('re')} Ct={r.get('Ct')} "
              f"diverged={r.get('diverged')} rc={r.get('rc')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
