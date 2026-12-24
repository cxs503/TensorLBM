"""Recompute Cp(theta) from saved fields with a local upstream reference.

Cp must be normalised by the *approach* velocity at the cylinder station, not
by the bulk mean: in a channel the local velocity at the cylinder row is
~1.4x the bulk mean, which alone would inflate Cp by that factor squared.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyl_amr import cp_theta  # noqa: E402


def main(run):
    run = Path(run)
    f = dict(np.load(run / "fields.npz"))
    D = 16
    cx, cy = 5.0 * D, 4.0 * D
    box = f["box"]
    x0, x1, y0, y1 = box
    # upstream window at the cylinder row: 3D..4D
    i0, i1 = int(3 * D), int(4 * D)
    j0, j1 = int(3.5 * D), int(4.5 * D)
    u_loc = float(f["ux_c"][j0:j1, i0:i1].mean())
    p_ref = float(f["rho_c"][j0:j1, i0:i1].mean() / 3.0)
    cp = cp_theta(f, D, cx, cy, u_loc, p_ref)
    th = np.array(cp["theta_deg"])
    cv = np.array(cp["cp"])
    res = json.load(open(run / "result.json"))
    res["U_loc"] = u_loc
    res["p_ref"] = p_ref
    res["Re_loc"] = u_loc * D / res["nu"]
    res["Cp"] = cp
    # angles: 0 = front stagnation, 180 = base
    th_shift = (th + 180.0 + 180.0) % 360.0 - 180.0
    front = cv[np.argmin(np.abs(th_shift))]
    base = cv[np.argmin(np.abs(np.abs(th_shift) - 180.0))]
    res["Cp_stag"] = float(front)
    res["Cp_base"] = float(base)
    res["Cp_min"] = float(cv.min())
    json.dump(res, open(run / "result.json", "w"), indent=1)
    print(run, "U_loc=%.5f Re_loc=%.1f Cp_stag=%.2f Cp_min=%.2f Cp_base=%.2f"
          % (u_loc, res["Re_loc"], res["Cp_stag"], res["Cp_min"], res["Cp_base"]))


if __name__ == "__main__":
    for r in ("/tmp/runs/amr2", "/tmp/runs/uni2"):
        main(r)
