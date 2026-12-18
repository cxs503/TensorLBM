#!/usr/bin/env python3
"""One-click reproduction for benchmark LBM-IB3D-MDF-SPH-RE200-D12.

Runs the TensorLBM 3D diffuse-interface MDF coupled IB-LBM physics stage on
the spec grid (nz,ny,nx)=(36,42,48), D=12, Re=200, kernel=peskin4pt,
n_iter=5, impl=mdf, max_steps=6000, and prints the drag coefficient against
the Schiller-Naumann reference (0.8056146866904639 at Re=200) for BOTH the
drive (periodic-box momentum balance) and marker (IB reaction force) calibers.

Fresh JSON and field data go to ``runs/lbm_ib3d_mdf_sph_re200_d12/`` by default.

Usage (spec suggested command):
    PYTHONPATH=src python3 benchmarks/LBM-IB3D-MDF-SPH-RE200-D12/run.py \
        --stage physics --impl mdf --kernel peskin4pt --n-iter 5 \
        --diameter 12 --re 200 --speed 0.05 --lateral 3.5 --streamwise 4.0 \
        --depth 3.0 --max-steps 6000 --out runs/lbm_ib3d_mdf_sph_re200_d12
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
XVAL = ROOT / "benchmarks" / "xval_ib3d_diffuse_interface_mdf" / "run_xval.py"
TAG = "LBM-IB3D-MDF-SPH-RE200-D12"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "lbm_ib3d_mdf_sph_re200_d12"

# Schiller-Naumann (1933) / Clift-Grace-Weber (1978) at Re=200,
# independently recomputed in-environment: 24/200*(1+0.15*200**0.687)
REF_CD = 0.8056146866904639
REL_TOL = 0.08


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="physics")
    parser.add_argument("--impl", default="mdf")
    parser.add_argument("--kernel", default="peskin4pt")
    parser.add_argument("--n-iter", type=int, default=5)
    parser.add_argument("--diameter", type=float, default=12.0)
    parser.add_argument("--re", type=float, default=200.0)
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--lateral", type=float, default=3.5)
    parser.add_argument("--streamwise", type=float, default=4.0)
    parser.add_argument("--depth", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--report-interval", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gain", type=float, default=0.15)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="output directory (alias --out-dir)"
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or args.out

    artifact = out_dir / f"physics_{TAG}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(XVAL),
        "--stage",
        args.stage,
        "--impl",
        args.impl,
        "--kernel",
        args.kernel,
        "--n-iter",
        str(args.n_iter),
        "--diameter",
        str(args.diameter),
        "--re",
        str(args.re),
        "--speed",
        str(args.speed),
        "--lateral",
        str(args.lateral),
        "--streamwise",
        str(args.streamwise),
        "--depth",
        str(args.depth),
        "--max-steps",
        str(args.max_steps),
        "--report-interval",
        str(args.report_interval),
        "--threads",
        str(args.threads),
        "--gain",
        str(args.gain),
        "--tag",
        TAG,
        "--output",
        str(artifact),
        "--dump-field",
        str(out_dir / "field_final.npy"),
        "--verbose",
    ]
    print(f"[{TAG}] running:", " ".join(command), flush=True)
    rc = subprocess.run(command).returncode
    if rc != 0:
        print(f"[{TAG}] run_xval.py exited rc={rc}", file=sys.stderr)
        return rc
    if not artifact.is_file():
        print(f"[{TAG}] artifact missing: {artifact}", file=sys.stderr)
        return 2
    d = json.loads(artifact.read_text())
    r = d["results"]
    ed = (r["cd_drive_mean"] - REF_CD) / REF_CD
    em = (r["cd_marker_mean"] - REF_CD) / REF_CD
    print(
        f"[{TAG}] Cd_drive={r['cd_drive_mean']:.4f} "
        f"Cd_marker={r['cd_marker_mean']:.4f} ref={REF_CD:.4f} "
        f"err_drive={ed * 100:+.2f}% err_marker={em * 100:+.2f}% "
        f"Re_meas={r['re_measured']:.2f} mass_drift={r['mass_drift_rel']:.2e}",
        flush=True,
    )
    print(
        f"[{TAG}] within {REL_TOL * 100:.0f}%: drive={abs(ed) <= REL_TOL} "
        f"marker={abs(em) <= REL_TOL}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
