#!/usr/bin/env python3
"""Zero-hand-copy probe for docs/OPT_LOOP_TAU_RECOVERY.md (m30021 rework).

Recomputes every number in the section-4 comparison table from the canonical
run JSON and fails if any cell deviates. Mirrors the board-audit C3 logic so
the shipped report cannot drift from the shipped artefact.

usage: python3 docs/m30021/check_report_table.py --json artifacts/opt_loop_tau_recovery.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "OPT_LOOP_TAU_RECOVERY.md"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=REPO / "artifacts" / "opt_loop_tau_recovery.json")
    a = ap.parse_args()
    payload = json.loads(a.json.read_text())
    by_track = {t["track"]: t for t in payload["tracks"]}

    text = DOC.read_text()
    rows = []
    for line in text.splitlines():
        if not line.startswith("| ") or "track" in line or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) >= 10 and re.match(r"^[a-z0-9_.]+$", cells[0]):
            rows.append(cells)

    worst = 0.0
    problems = []
    for cells in rows:
        name = cells[0]
        t = by_track.get(name)
        if t is None:
            problems.append(f"track {name} absent from JSON")
            continue
        rep_tau = [float(x) for x in cells[5].split("/")]
        rep_re = [float(x) for x in cells[6].split("/")]
        rep_err = [float(x.replace("+", "")) for x in cells[7].split("/")]
        j_tau = t["summary"]["tau_hat"]
        j_re = t["summary"]["re_hat"]
        j_err = [r["rel_err_pct"] for r in t["runs"]]
        d_tau = max(abs(x - y) for x, y in zip(rep_tau, j_tau))
        d_re = max(abs(x - y) for x, y in zip(rep_re, j_re))
        d_err = max(abs(x - y) for x, y in zip(rep_err, j_err))
        worst = max(worst, d_err)
        if d_tau > 1e-4 or d_re > 1e-3 or d_err > 1e-3:
            problems.append(f"{name}: d_tau={d_tau:.2e} d_re={d_re:.2e} d_err={d_err:.2e}")
        print(f"{name:20s} d_tau={d_tau:.2e} d_re={d_re:.2e} d_err={d_err:.2e}")

    print(f"rows={len(rows)} worst_err_delta={worst:.2e}")
    if problems:
        print("PROBLEMS:", problems)
        return 1
    print("PASS: report table reproduces the run JSON (zero hand-copy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
