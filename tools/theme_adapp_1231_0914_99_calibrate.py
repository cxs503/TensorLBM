"""Container calibration for the L=120 sharded-AD scale account.

Runs the single-process differentiable SUBOFF rollout (the same construction as
``examples/suboff_ad_shard.py``: fp32 state, fp64 SDF map, GEMM solver, split form,
no checkpointing) at one small ``L`` on the CPU, measures the per-AD-step wall time
(forward + backward divided by the step count) and the process peak RSS, and writes
a JSON record. One ``L`` per invocation so that the peak RSS of each case is measured
in a fresh process.

The record calibrates the per-cell time and memory constants that the account script
(``theme_adapp_1231_0914_99_l120_ad_scale_account.py``) extrapolates to L=120.

Usage (from the repository root):

    PYTHONPATH=src python tools/theme_adapp_1231_0914_99_calibrate.py \
        --L 12 --out docs/theme-adapp-1231-0914-99/calibration_L12.json
"""

import argparse
import json
import os
import sys
import time


def peak_rss_gb() -> float:
    """Peak resident set size of this process in GiB (VmHWM)."""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "src"))
    sys.path.insert(0, os.path.join(root, "examples"))

    import torch

    torch.set_num_threads(args.threads)
    import suboff_ad_shard as ex
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    cfg = SuboffAdConfig(**ex.cfg_dict(args.L, args.steps, "float32"))
    geom = ex.make_geom(cfg, sdf_dtype="float64")
    grid = cfg.grid
    n_cells = grid.nz * grid.ny * grid.nx

    t0 = time.perf_counter()
    run = suboff_bare_hull_rollout(geom, cfg)
    t_forward = time.perf_counter() - t0
    loss = suboff_drag_loss(run, cfg)
    t0 = time.perf_counter()
    loss.backward()
    t_backward = time.perf_counter() - t0

    rec = {
        "L": args.L,
        "n_steps": args.steps,
        "threads": args.threads,
        "dtype": "float32",
        "sdf_dtype": "float64",
        "solver": "gemm",
        "form": "split",
        "checkpoint": False,
        "grid": {"nz": grid.nz, "ny": grid.ny, "nx": grid.nx},
        "n_cells": n_cells,
        "t_forward_s": t_forward,
        "t_backward_s": t_backward,
        "t_ad_step_s": (t_forward + t_backward) / args.steps,
        "peak_rss_gb": peak_rss_gb(),
        "loss": float(loss),
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
