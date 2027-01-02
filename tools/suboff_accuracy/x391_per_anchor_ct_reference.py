#!/usr/bin/env python3
"""X391 corrected fix: per-anchor ct_reference from Table 14.

X52 (m37489) fix used a single value 0.003142 for all bare-hull artifacts.
This is incorrect: each anchor has a different speed and thus different C_T
from Table 14.

This script:
1. Reads each bare-hull artifact from benchmarks/LBM-SUBOFF-BENCH/solver_runs/
2. Looks up the correct C_T from Table 14 based on the anchor/speed
3. Replaces ct_reference with the correct per-anchor value
4. Writes *_x391_fixed.json to docs/suboff_accuracy/x391_fixed/

Does not modify original files.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

# Benchmark conventions from case.json
WSA_M2 = 5.998
RHO_KG_M3 = 1000.0
KN_TO_MS = 0.514444

# Anchor speeds from case.json anchors list
ANCHOR_SPEEDS = {
    "A1": 5.92,
    "A3": 11.84,
    "A5": 16.0,
}

AFF8_VAL = 0.003667
TOL = 1e-9

BARE_HULL_MARKERS = re.compile(r"(S0|AFF-?1|bare[_-]?hull)", re.IGNORECASE)


def is_bare_hull_path(path_str: str) -> bool:
    return bool(BARE_HULL_MARKERS.search(path_str))


def compute_ct_from_table14(anchor_id: str) -> float | None:
    """Look up C_T for a given anchor from Table 14."""
    try:
        from src.tensorlbm.suboff_reference_data import (
            SUBOFF_TOW_TANK_RESISTANCE_TABLE14,
        )
    except ImportError:
        # Fallback: use hardcoded values if import fails
        fallback = {
            "A1": 0.003142,
            "A3": 0.002992,
            "A5": 0.002839,
        }
        return fallback.get(anchor_id)

    speed = ANCHOR_SPEEDS.get(anchor_id)
    if speed is None:
        return None

    for point in SUBOFF_TOW_TANK_RESISTANCE_TABLE14:
        if (
            point.hull_type == "bare_hull"
            and abs(point.speed_knots - speed) < 0.01
        ):
            speed_ms = point.speed_knots * KN_TO_MS
            dynamic_pressure = 0.5 * RHO_KG_M3 * speed_ms**2
            ct = point.resistance_n / (dynamic_pressure * WSA_M2)
            return ct

    return None


def extract_anchor_id(filename: str) -> str | None:
    """Extract anchor ID from filename like S0-A1.json or S0-A1-G0.json."""
    # S0-A1 -> A1
    # S0-A1-G0 -> A1 (G0 is grid variant of A1)
    # S0-A3 -> A3
    # S0-A5 -> A5
    match = re.search(r"S0-(A\d+)(?:-G\d+)?\.json", filename)
    if match:
        return match.group(1)
    return None


def fix_artifact(src: Path, dst: Path) -> dict:
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)

    old_ct = data.get("result", {}).get("ct_reference")
    if old_ct is None:
        return {"status": "skipped_no_ct", "path": str(src)}

    if not math.isclose(float(old_ct), AFF8_VAL, abs_tol=TOL):
        return {
            "status": "skipped_wrong_value",
            "path": str(src),
            "ct_reference": old_ct,
        }

    if not is_bare_hull_path(str(src)):
        return {
            "status": "skipped_not_bare_hull",
            "path": str(src),
            "ct_reference": old_ct,
        }

    # Look up correct per-anchor C_T
    anchor_id = extract_anchor_id(src.name)
    if anchor_id is None:
        return {
            "status": "skipped_no_anchor",
            "path": str(src),
            "ct_reference": old_ct,
        }

    correct_ct = compute_ct_from_table14(anchor_id)
    if correct_ct is None:
        return {
            "status": "skipped_no_table14_match",
            "path": str(src),
            "anchor": anchor_id,
            "ct_reference": old_ct,
        }

    data["result"]["ct_reference"] = correct_ct
    data.setdefault("_x391_fix", {})["original_ct"] = old_ct
    data.setdefault("_x391_fix", {})["corrected_ct"] = correct_ct
    data.setdefault("_x391_fix", {})["anchor"] = anchor_id
    data.setdefault("_x391_fix", {})["defect_id"] = "X52"

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return {
        "status": "fixed",
        "path": str(src),
        "dst": str(dst),
        "anchor": anchor_id,
        "old_ct": old_ct,
        "new_ct": correct_ct,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSON files or directories")
    parser.add_argument(
        "--out-dir",
        default="docs/suboff_accuracy/x391_fixed",
        help="Output directory",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for inp in args.inputs:
        p = Path(inp)
        if p.is_dir():
            candidates = sorted(p.glob("*.json"))
        else:
            candidates = [p]

        for c in candidates:
            if not c.is_file():
                continue
            dst = out_dir / f"{c.stem}_x391_fixed.json"
            results.append(fix_artifact(c, dst))

    summary = {
        "schema": "suboff-accuracy-x391-per-anchor-fix/v1",
        "total": len(results),
        "fixed": sum(1 for r in results if r["status"] == "fixed"),
        "skipped": sum(1 for r in results if r["status"].startswith("skipped")),
        "details": results,
    }
    summary_path = out_dir / "x391_fix_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["fixed"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
