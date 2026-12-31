#!/usr/bin/env python3
"""X52 Q6 fix: replace AFF-8 ct_reference (0.003667) with AFF-1 (0.003142) in bare-hull artifacts.

Reads JSON artifacts, identifies bare-hull (S0/AFF-1) runs with ct_reference==0.003667,
replaces with 0.003142, writes *_x52_fixed.json, and outputs a summary JSON.
Does not modify original files.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

AFF8_VAL = 0.003667
AFF1_VAL = 0.003142
TOL = 1e-9

BARE_HULL_MARKERS = re.compile(r"(S0|AFF-?1|bare[_-]?hull)", re.IGNORECASE)


def is_bare_hull_path(path_str: str) -> bool:
    return bool(BARE_HULL_MARKERS.search(path_str))


def fix_artifact(src: Path, dst: Path) -> dict:
    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)

    old_ct = data.get("result", {}).get("ct_reference")
    if old_ct is None:
        return {"status": "skipped_no_ct", "path": str(src)}

    if not math.isclose(float(old_ct), AFF8_VAL, abs_tol=TOL):
        return {"status": "skipped_wrong_value", "path": str(src), "ct_reference": old_ct}

    if not is_bare_hull_path(str(src)):
        return {"status": "skipped_not_bare_hull", "path": str(src), "ct_reference": old_ct}

    data["result"]["ct_reference"] = AFF1_VAL
    data.setdefault("_x52_fix", {})["original_ct"] = old_ct
    data.setdefault("_x52_fix", {})["corrected_ct"] = AFF1_VAL
    data.setdefault("_x52_fix", {})["defect_id"] = "X52"

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return {"status": "fixed", "path": str(src), "dst": str(dst), "old_ct": old_ct, "new_ct": AFF1_VAL}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSON files or directories")
    parser.add_argument("--out-dir", default="docs/suboff_accuracy/x52_fixed", help="Output directory")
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
            dst = out_dir / f"{c.stem}_x52_fixed.json"
            results.append(fix_artifact(c, dst))

    summary = {
        "schema": "suboff-accuracy-x52-fix/v1",
        "total": len(results),
        "fixed": sum(1 for r in results if r["status"] == "fixed"),
        "skipped": sum(1 for r in results if r["status"].startswith("skipped")),
        "details": results,
    }
    summary_path = out_dir / "x52_fix_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["fixed"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
