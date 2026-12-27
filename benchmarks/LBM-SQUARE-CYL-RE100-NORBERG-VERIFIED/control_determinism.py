#!/usr/bin/env python3
"""Thread-count determinism control for the square-cylinder benchmark kernel.

Confounder addressed: the R2 verification run uses 48 threads on a cluster node,
while any re-run by a reviewer may use a different thread count.  float32
reductions inside the LBM kernel (force sums over the obstacle, moment sums)
can in principle depend on the reduction order, which torch may change with the
thread count.  This control quantifies that effect on a *reduced* case (same
D = 20 / Re = 100 / MRT / sponge physics, 16D x 16D domain, 1000 steps) so it
stays inside the "<8 cores, <10 min" local budget.

It runs ``run.py`` twice (threads = 1 and threads = 4) and reports the largest
deviation of the Cd / Cl histories and of the window means.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/control_determinism.py \
        --out benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/control_determinism.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=str(HERE / "case.json"))
    ap.add_argument("--out", default=str(HERE / "control_determinism.json"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--domain", default="16x16")
    ap.add_argument("--threads", default="1,4")
    args = ap.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    case["code"] = case["code"] + "-CONTROL-DETERMINISM"
    case["params"]["steps"] = int(args.steps)
    case["params"]["domain"] = args.domain
    case["params"]["cyl_x_D"] = 4.0
    case["params"]["sponge_D"] = 4.0
    case["params"]["threads"] = 1

    threads = [int(t) for t in str(args.threads).split(",") if t.strip()]
    runs = {}
    with tempfile.TemporaryDirectory(prefix="norberg_det_") as tmp:
        case_path = Path(tmp) / "case.json"
        case_path.write_text(json.dumps(case, indent=2))
        for t in threads:
            out_dir = Path(tmp) / f"t{t}"
            cmd = [
                sys.executable,
                str(HERE / "run.py"),
                "--case",
                str(case_path),
                "--out",
                str(out_dir),
                "--threads",
                str(t),
                "--checkpoint-every",
                "0",
                "--no-snapshot",
            ]
            env = {"PYTHONPATH": str(HERE.parents[1] / "src")}
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                env={**__import__("os").environ, **env},
            )
            ser = np.load(out_dir / "series.npz")
            res = json.loads((out_dir / "results.json").read_text())
            runs[t] = {
                "cd": ser["cd"],
                "cl": ser["cl"],
                "res": res,
            }

    ref_t = threads[0]
    report = {
        "what": "thread-count determinism control on a reduced case (not the scored case)",
        "case_params": {
            "D": case["params"]["D"],
            "Re": case["params"]["Re"],
            "domain": case["params"]["domain"],
            "steps": case["params"]["steps"],
            "sponge_D": case["params"]["sponge_D"],
            "cyl_x_D": case["params"]["cyl_x_D"],
        },
        "threads_compared": threads,
        "reference_threads": ref_t,
        "comparisons": [],
    }
    for t in threads[1:]:
        d_cd = np.abs(runs[t]["cd"] - runs[ref_t]["cd"])
        d_cl = np.abs(runs[t]["cl"] - runs[ref_t]["cl"])
        scale_cd = float(np.abs(runs[ref_t]["cd"]).max())
        scale_cl = float(np.abs(runs[ref_t]["cl"]).max())
        report["comparisons"].append(
            {
                "threads": t,
                "vs_threads": ref_t,
                "cd_max_abs_diff": float(d_cd.max()),
                "cd_max_rel_diff": float(d_cd.max() / scale_cd) if scale_cd else None,
                "cl_max_abs_diff": float(d_cl.max()),
                "cl_max_rel_diff": float(d_cl.max() / scale_cl) if scale_cl else None,
                "cd_window_mean_t": runs[t]["res"]["cd"],
                "cd_window_mean_ref": runs[ref_t]["res"]["cd"],
                "bitwise_identical": bool(d_cd.max() == 0.0 and d_cl.max() == 0.0),
            }
        )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
