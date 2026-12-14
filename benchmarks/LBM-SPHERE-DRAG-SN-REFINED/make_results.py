#!/usr/bin/env python3
"""Aggregate the three per-arm SN-REFINED results into a single results JSON
and print a compact verdict table.  Zero hand-copy: every number is read from
the per-arm JSONs (which the runner wrote programmatically).

Usage:
    python3 make_results.py --in runs/sn_refined_re10.json runs/sn_refined_re50.json runs/sn_refined_re100.json \
        --out runs/sphere_drag_sn_refined.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="ins", nargs="+", required=True, help="per-arm result JSONs")
    ap.add_argument("--out", required=True, help="aggregated results JSON")
    args = ap.parse_args()

    arms = {}
    for p in args.ins:
        with open(p) as fh:
            data = json.load(fh)
        for name, arm in data.get("arms", {}).items():
            arms[name] = arm

    # pre-registered references (Schiller-Naumann 1933)
    def cd_ref(re: float) -> float:
        return 24.0 / re * (1.0 + 0.15 * re**0.687)

    ref = {"Re10": cd_ref(10), "Re50": cd_ref(50), "Re100": cd_ref(100)}
    tol = 0.08

    summary = {}
    all_pass = True
    for name in ("Re10", "Re50", "Re100"):
        if name not in arms:
            summary[name] = {"status": "MISSING"}
            all_pass = False
            continue
        meta = arms[name]["meta"]
        cd = meta["cd_window"]
        r = ref[name]
        rel = (cd - r) / r
        ok = abs(rel) <= tol
        all_pass = all_pass and ok
        summary[name] = {
            "cd": cd,
            "cd_ref": r,
            "rel_error": rel,
            "rel_error_pct": f"{rel * 100:+.3f}%",
            "within_tol": ok,
            "re_eff": meta["re_eff"],
            "steps": meta["steps"],
            "diverged": meta["diverged"],
            "drift_pct": meta["drift_pct"],
            "domain_lu": meta["domain_lu"],
            "blockage_area": meta["blockage_area"],
            "tau": meta["tau"],
            "u_lb": meta["u_lb"],
            "nu_lb": meta["nu_lb"],
            "ma": meta["ma"],
            "bfl_links": meta["bfl_links"],
            "mass_drift_ppm": meta["mass_drift_ppm"],
            "wall_s": meta["wall_s"],
        }

    out = {
        "case": "LBM-SPHERE-DRAG-SN-REFINED",
        "mission_id": 32030,
        "round": 2,
        "tolerance": tol,
        "all_pass": all_pass,
        "arms": summary,
        "full": arms,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"{'arm':6} {'Cd':>10} {'Cd_ref':>10} {'rel_err':>10} {'ok':>5} {'drift%':>8} {'div':>5}")
    for name in ("Re10", "Re50", "Re100"):
        s = summary.get(name, {})
        if "cd" not in s:
            print(f"{name:6}  MISSING")
            continue
        drift = "n/a" if s["drift_pct"] is None else f"{s['drift_pct']:+.2f}"
        print(
            f"{name:6} {s['cd']:10.6f} {s['cd_ref']:10.6f} {s['rel_error_pct']:>10} "
            f"{str(s['within_tol']):>5} {drift:>8} {str(s['diverged']):>5}"
        )
    print(f"\nALL PASS (8% tol): {all_pass}")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
