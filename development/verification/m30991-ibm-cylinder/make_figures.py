"""Generate all report figures from the campaign results (m30991).

Reads ``results/<case>/fields.npz`` and ``results/<case>/result.json`` and
writes PNG figures to ``figures/``.  Run on the cluster (or locally) after
the campaign cases have completed::

    python make_figures.py --results results --out figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ibm_cylinder.plotting import (
    plot_centerline,
    plot_convergence,
    plot_pressure,
    plot_streamlines,
    plot_timeseries,
    plot_vorticity,
)
from ibm_cylinder.references import REFERENCES


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    res = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(key: str):
        with np.load(res / key / "fields.npz") as z:
            fields = {k: z[k] for k in ("ux", "uy", "p", "vort", "cx", "cy", "radius")}
        with open(res / key / "result.json") as fh:
            stat = json.load(fh)
        return fields, stat

    written = []

    # Re = 100, finest grid: vorticity, pressure, streamlines, centerline
    f100, s100 = load("re100_d128")
    cx, cy, R = float(f100["cx"]), float(f100["cy"]), float(f100["radius"])
    written.append(str(plot_vorticity(
        f100["ux"], f100["uy"], cx, cy, R, out / "vorticity_re100_d128.png",
        title=f"Re=100 steady wake, D/dx=128  (Cd={s100['cd_mean']:.3f}, "
              f"Lr/D={s100['lr_over_d']:.2f})")))
    written.append(str(plot_pressure(
        f100["p"], cx, cy, R, out / "pressure_re100_d128.png",
        title="Re=100 pressure field, D/dx=128")))
    written.append(str(plot_streamlines(
        f100["ux"], f100["uy"], cx, cy, R, out / "streamlines_re100_d128.png",
        title="Re=100 streamlines, D/dx=128")))
    written.append(str(plot_centerline(
        f100["ux"], f100["uy"], cx, cy, R, out / "centerline_re100_d128.png",
        title="Re=100 centerline velocity, D/dx=128")))

    # Re = 1000, finest grid: vorticity at the max-|Cl| shedding phase + time series
    f1000, s1000 = load("re1000_d128")
    best = res / "re1000_d128" / "fields_bestcl.npz"
    if best.exists():
        with np.load(best) as z:
            f1000 = {k: z[k] for k in ("ux", "uy", "p", "vort", "cx", "cy", "radius")}
    cx0, cy0, R0 = float(f1000["cx"]), float(f1000["cy"]), float(f1000["radius"])
    written.append(str(plot_vorticity(
        f1000["ux"], f1000["uy"], cx0, cy0, R0, out / "vorticity_re1000_d128.png",
        title=f"Re=1000 vortex shedding, D/dx=128  (Cd={s1000['cd_mean']:.3f}, "
              f"St={s1000['strouhal']:.4f})")))
    written.append(str(plot_timeseries(
        s1000["time"], s1000["cd"], s1000["cl"], out / "timeseries_re1000_d128.png",
        title="Re=1000 drag and lift time series, D/dx=128",
        st=s1000["strouhal"])))

    # grid convergence (all completed cases)
    cases = {}
    for key in ("re100_d32", "re100_d64", "re100_d128",
                "re1000_d32", "re1000_d64", "re1000_d128"):
        p = res / key / "result.json"
        if p.exists():
            with open(p) as fh:
                cases[key] = json.load(fh)
    if cases:
        written.append(str(plot_convergence(
            cases, out / "grid_convergence.png", refs=REFERENCES)))

    with open(out / "figures.json", "w") as fh:
        json.dump(written, fh, indent=1)
    print("FIGURES_DONE", *written, sep="\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
