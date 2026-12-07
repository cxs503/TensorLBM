#!/usr/bin/env python3
"""LBM-SPHERE-DRAG — merge per-job results.json into one (cluster jobs j1/j2/j3).

Usage::

    python3 benchmarks/LBM-SPHERE-DRAG/merge_results.py \
        --in runs/LBM-SPHERE-DRAG/j1/results.json \
           runs/LBM-SPHERE-DRAG/j2/results.json \
           runs/LBM-SPHERE-DRAG/j3/results.json \
        --out runs/LBM-SPHERE-DRAG/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="ins", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = []
    for p in args.ins:
        doc = json.loads(Path(p).read_text())
        cases.extend(doc["cases"])
    cases.sort(key=lambda c: c["Re"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "benchmark": "LBM-SPHERE-DRAG",
                "anchor": "BENCH-LBM-SPHERE-DRAG",
                "smoke": False,
                "force_method": "momentum_exchange",
                "mem_variant": "wet_node",
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"merged {len(cases)} cases -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
