#!/usr/bin/env python3
"""One-click reproduction for benchmark LBM-IB3D-MDF-SPH-RE100.

Runs the TensorLBM 3D diffuse-interface MDF coupled IB-LBM physics stage on
the spec grid (nz,ny,nx)=(24,28,32), D=8, Re=100, kernel=peskin4pt,
n_iter=5, impl=mdf, max_steps=4000, and prints the drag coefficient against
the Schiller-Naumann reference (1.0917 at Re=100).

The per-run artifact is written to
``benchmarks/xval_ib3d_diffuse_interface_mdf/artifacts/physics_<tag>.json``
(every reported number is read back from that JSON, no hand-typing).

Usage:
    python3 benchmarks/LBM-IB3D-MDF-SPH-RE100/run.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
XVAL = ROOT / "benchmarks" / "xval_ib3d_diffuse_interface_mdf" / "run_xval.py"
TAG = "LBM-IB3D-MDF-SPH-RE100"
# artifact is written by run_xval.py to its own artifacts/ dir (HERE/artifacts)
ART = XVAL.parent / "artifacts" / f"physics_{TAG}.json"

# spec grid (nz,ny,nx)=(24,28,32) with D=8 -> lateral=28/8, streamwise=32/8, depth=24/8
CMD = [
    sys.executable, str(XVAL),
    "--stage", "physics",
    "--impl", "mdf",
    "--kernel", "peskin4pt",
    "--n-iter", "5",
    "--diameter", "8",
    "--lateral", "3.5",
    "--streamwise", "4.0",
    "--depth", "3.0",
    "--max-steps", "4000",
    "--report-interval", "400",
    "--threads", "8",
    "--tag", TAG,
    "--dump-field", str(HERE / "runs" / "m31233" / "field_final.npy"),
    "--verbose",
]


def main() -> int:
    (HERE / "runs" / "m31233").mkdir(parents=True, exist_ok=True)
    print("[LBM-IB3D-MDF-SPH-RE100] running:", " ".join(CMD), flush=True)
    rc = subprocess.run(CMD).returncode
    if rc != 0:
        print(f"[LBM-IB3D-MDF-SPH-RE100] run_xval.py exited rc={rc}", file=sys.stderr)
        return rc
    if not ART.exists():
        print(f"[LBM-IB3D-MDF-SPH-RE100] artifact missing: {ART}", file=sys.stderr)
        return 2
    d = json.loads(ART.read_text())
    r = d["results"]
    ref = 1.0917310910948732  # Schiller-Naumann (0.687) at Re=100, verified
    ed = (r["cd_drive_mean"] - ref) / ref
    em = (r["cd_marker_mean"] - ref) / ref
    print(
        f"[LBM-IB3D-MDF-SPH-RE100] Cd_drive={r['cd_drive_mean']:.4f} "
        f"Cd_marker={r['cd_marker_mean']:.4f} ref={ref:.4f} "
        f"err_drive={ed * 100:+.2f}% err_marker={em * 100:+.2f}% "
        f"Re_meas={r['re_measured']:.2f} mass_drift={r['mass_drift_rel']:.2e}",
        flush=True,
    )
    within = lambda e: abs(e) <= 0.08
    print(
        f"[LBM-IB3D-MDF-SPH-RE100] within 8%: drive={within(ed)} marker={within(em)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
