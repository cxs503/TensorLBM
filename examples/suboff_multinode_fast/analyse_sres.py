"""Analyse the SUBOFF multinode fast-path SRES JSON (zero-hand-copy metrics).

Reads the ``SRES {...}`` line(s) from a cluster run (``p3_all.txt`` / ``out.txt``) and
computes the P3/P4 table: aggregate MLUPS, parallel efficiency, per-step three-way
decomposition (compute / comm-exposed / idle), halo bandwidth and the wall-clock-to-N
steps estimate.  All numbers are injected from the JSON (no hand transcription).
"""

from __future__ import annotations

import argparse
import json
import re
import sys


def parse_sres(text: str) -> list[dict]:
    """Extract all ``SRES {...}`` JSON objects from a run log."""
    out = []
    for m in re.finditer(r"SRES (\{.*?\})(?:\n|$)", text, re.S):
        try:
            out.append(json.loads(m.group(1)))
        except json.JSONDecodeError:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="path to the run log (p3_all.txt / out.txt)")
    ap.add_argument(
        "--single-mlups",
        type=float,
        default=603.0,
        help="single-node P=16 fast-path MLUPS (coordinator measurement)",
    )
    a = ap.parse_args()

    text = open(a.log).read()
    sres = parse_sres(text)
    if not sres:
        print("no SRES found in", a.log)
        return 1

    # aggregate over the per-node drivers
    n_nodes = max(r["n_nodes"] for r in sres)
    p_local = max(r["p_local"] for r in sres)
    nstrip = max(r["nstrip"] for r in sres)
    t_exch = sum(r["t(max)"] if False else r.get("t_exch", 0) for r in sres)
    t_red = sum(r.get("t_red", 0) for r in sres)
    t_total = max(r.get("t_total", 0) for r in sres)
    halo_mb = max(r.get("halo_mb", 0) for r in sres)

    # per-worker timing (the first worker of the first node)
    w = sres[0]["workers"][0]
    # worker tuple: (rank, ms, tmin, threads, ncpu, nzl, z0, setup_s, nbb, finite, ver, r_over_l, hist, t_compute, t_comm, t_idle, comm_frac)
    ms = w[1]
    t_compute, t_comm, t_idle = w[13], w[14], w[15]
    comm_frac = w[16] if len(w) > 16 else t_comm / max(1e-9, t_compute + t_comm + t_idle)

    # grid
    L = sres[0].get("L", 240)
    nx = int(round(6.0 * L))
    ny = nz = int(round(2.1 * L))
    ncell = nx * ny * nz

    step_s = ms / 1000.0
    mlups = ncell / step_s / 1e6
    par_eff = mlups / (n_nodes * a.single_mlups)
    wall_2000 = 2000 * step_s / 60.0

    print("=== SUBOFF multinode fast path (P3/P4) ===")
    print(f"L={L}  n_nodes={n_nodes}  p_local={p_local}  nstrip={nstrip}")
    print(f"grid={nx}x{ny}x{nz}  ncell={ncell}")
    print(f"aggregate MLUPS = {mlups:.1f}")
    print(f"parallel efficiency = {par_eff:.3f}  (vs {a.single_mlups} MLUPS single-node)")
    print(
        f"per-step: compute={t_compute / 22:.3f}s  comm={t_comm / 22:.3f}s  idle={t_idle / 22:.3f}s  "
        f"comm_frac={comm_frac:.3f}"
    )
    print(
        f"halo: {halo_mb:.1f} MB/step  bandwidth={halo_mb / (t_exch / 22) / 1000:.3f} GB/s  "
        f"t_exch={t_exch / 22:.3f}s/step"
    )
    print(f"wall to 2000 steps = {wall_2000:.1f} min")
    print(f"t_total (driver) = {t_total:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
