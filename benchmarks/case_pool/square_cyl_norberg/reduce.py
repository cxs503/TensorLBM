#!/usr/bin/env python3
"""Reproducible reduction for CASE-LBM-SQUARE-CYL-NORBERG.

Recomputes the derived quantities (Cd mean, Cl amplitude, St spectral peak,
zero-crossing St) and the ref-vs-got benchmark block from the raw force series
(``series_D{D}.npz``) and ``refs.json``, preserving the run metadata from the
existing ``result_D{D}.json``.  This lets the benchmark block be regenerated
after a reference-value correction without re-running the simulation.

Usage::

    PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/reduce.py \
        --run-dir runs/square_cyl_norberg --D 20
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from run_case import strouhal_from_lift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/square_cyl_norberg")
    ap.add_argument("--D", type=int, default=20)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    D = args.D
    case_dir = Path(__file__).resolve().parent

    res = json.loads((rd / f"result_D{D}.json").read_text())
    ser = np.load(rd / f"series_D{D}.npz")
    cd, cl = ser["cd"], ser["cl"]
    w0 = int(ser["analyze_from"])
    u_in, D_lb = res["u_in"], res["D"]

    cd_mean = float(cd[w0:].mean())
    cl_amp = float(np.abs(cl[w0:] - cl[w0:].mean()).max())
    st, st_cross = strouhal_from_lift(cl[w0:], 1.0, D_lb, u_in)

    refs = json.loads((case_dir / "refs.json").read_text())
    ref_st, ref_cd = float(refs["ref"]["st"]), float(refs["ref"]["cd"])
    tol_st, tol_cd = float(refs["tolerance"]["st"]), float(refs["tolerance"]["cd"])
    err_st = abs(st - ref_st) / ref_st if math.isfinite(st) else float("nan")
    err_cd = abs(cd_mean - ref_cd) / ref_cd

    res["cd"] = round(cd_mean, 4)
    res["cl_amp"] = round(cl_amp, 4)
    res["st"] = round(st, 4) if math.isfinite(st) else None
    res["st_crossing"] = round(st_cross, 4) if math.isfinite(st_cross) else None
    res["benchmark"] = {
        "ref": {
            "st": ref_st,
            "cd": ref_cd,
            "source": refs["ref"]["source"],
            "provenance": refs["ref"].get("provenance", ""),
        },
        "got": {"st": round(st, 4) if math.isfinite(st) else None, "cd": round(cd_mean, 4)},
        "err": {"st": round(err_st, 4) if math.isfinite(err_st) else None, "cd": round(err_cd, 4)},
        "tol": {"st": tol_st, "cd": tol_cd},
        "pass": {
            "st": bool(err_st < tol_st) if math.isfinite(err_st) else False,
            "cd": bool(err_cd < tol_cd),
        },
    }
    (rd / f"result_D{D}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["benchmark"], indent=2))


if __name__ == "__main__":
    main()
