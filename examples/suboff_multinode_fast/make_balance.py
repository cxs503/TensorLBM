"""Build the per-plane cost weights for the weighted z split of the full-node SUBOFF path.

Two sources of weights:

``--from-sres <sres.json>``
    Measured: every rank of a completed full-node run reports ``t_compute`` for its own z-range, so
    ``t_compute / nzl`` is the measured cost of one plane of that slab.  The weights are that
    piecewise-constant profile, which makes the next partition equalise the *measured* cost without
    assuming any model.

``--box-profile``
    Model: the band (soft solid) box of every plane, sampled on a coarse set of z planes, with
    ``weights = 1 + alpha * box_cells(z) / (ny * nx)``.  The report uses this to show how much of
    the cost the band box can explain.

The output JSON (``{"weights": [...], "source": ..., "meta": {...}}``) is read by
``tensorlbm.suboff_fast_dist --balance-file``; every rank derives the same partition from it.
"""

from __future__ import annotations

import argparse
import json
import sys


def from_sres(path: str, smooth: int) -> tuple[list[float], dict]:
    with open(path) as fh:
        d = json.load(fh)
    nz = int(d["shape"][0])
    w = [1.0] * nz
    ranks = sorted(d["ranks"], key=lambda r: r["z0"])
    steps = max(1, int(d.get("steps_done", d.get("steps", 1))))
    for r in ranks:
        per_plane = float(r["t_compute"]) / steps / max(1, int(r["nzl"]))
        for z in range(int(r["z0"]), int(r["z0"]) + int(r["nzl"])):
            w[z] = per_plane
    m = min(w)
    w = [x / m for x in w]
    if smooth > 1:  # moving average over the slab boundaries
        k = smooth // 2
        sm = list(w)
        for z in range(nz):
            lo, hi = max(0, z - k), min(nz, z + k + 1)
            sm[z] = sum(w[lo:hi]) / (hi - lo)
        w = sm
    meta = {
        "source": "measured t_compute per plane",
        "sres": path.split("/")[-1],
        "ranks": len(ranks),
        "min": round(min(w), 6),
        "max": round(max(w), 6),
        "spread": round(max(w) / min(w), 6),
    }
    return w, meta


def box_profile(L: float, step: int, eps: float) -> tuple[list[float], dict]:
    import numpy as np

    sys.path.insert(0, "src")
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

    grid = SuboffGrid.big(float(L))
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    zs = list(range(0, nz, step))
    box = np.zeros(nz)
    solid = np.zeros(nz)
    for z in zs:
        w, _ = fluid_weight_slab(grid.slab(z, 1), dict(BASE_MULTS), eps)
        s = (1.0 - w[0]) > 0.0
        if not s.any():
            continue
        yy = np.where(s.any(1))[0]
        xx = np.where(s.any(0))[0]
        box[z] = float((yy[-1] - yy[0] + 1) * (xx[-1] - xx[0] + 1))
        solid[z] = float(s.sum())
    # linear interpolation of the sampled profile over z
    xs = np.array(zs, dtype=float)
    allz = np.arange(nz, dtype=float)
    box = np.interp(allz, xs, box[zs])
    solid = np.interp(allz, xs, solid[zs])
    meta = {
        "source": "band-box profile",
        "L": L,
        "shape": [nz, ny, nx],
        "z_step": step,
        "planes_sampled": len(zs),
        "box_cells_max": float(box.max()),
        "box_fraction_max": float(box.max() / (ny * nx)),
        "solid_cells_total": float(solid.sum()),
        "solid_fraction_total": float(solid.sum() / (nz * ny * nx)),
    }
    return list(box), meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-sres", default="")
    ap.add_argument("--box-profile", action="store_true")
    ap.add_argument("--L", type=float, default=240.0)
    ap.add_argument("--z-step", type=int, default=16)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--smooth", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.from_sres:
        w, meta = from_sres(a.from_sres, a.smooth)
        doc = {"weights": [round(x, 8) for x in w], "meta": meta}
    elif a.box_profile:
        box, meta = box_profile(a.L, a.z_step, a.eps)
        ny, nx = meta["shape"][1], meta["shape"][2]
        w = [1.0 + a.alpha * b / (ny * nx) for b in box]
        meta["alpha"] = a.alpha
        doc = {"weights": [round(x, 8) for x in w], "meta": meta}
    else:
        raise SystemExit("need --from-sres or --box-profile")
    with open(a.out, "w") as fh:
        json.dump(doc, fh)
    print("BALANCE " + json.dumps({"out": a.out, "n": len(doc["weights"]), "meta": doc["meta"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
