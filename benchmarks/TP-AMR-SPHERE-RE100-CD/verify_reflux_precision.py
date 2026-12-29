"""CPU diagnostic, not a stationary sphere-drag acceptance run.

Usage: PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_reflux_precision.py 64 20 out.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from tensorlbm.amr_shell_contract import ShellAMRConservationLedger
from tensorlbm.amr_shell_workload import ShellWorkload, ShellWorkloadParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dtype", choices=("32", "64"))
    parser.add_argument("steps", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(2)
    params = ShellWorkloadParams(
        population_dtype="float64" if args.dtype == "64" else "float32",
        nx=32,
        ny=24,
        nz=24,
        radius=2.0,
        steps=args.steps,
        warmup_steps=5,
        ramp_steps=3,
        shell_margin=4,
        wake_cells=10,
        l2_margin=2,
        wall_margin=1,
        cv_margin=2,
        sponge_width=4,
        sponge_strength=0.2,
    )
    workload = ShellWorkload(params, torch.device("cpu"))
    ledger = ShellAMRConservationLedger(3)
    started = time.perf_counter()
    limited, maximum_fraction, trace = 0, 0.0, []
    for step in range(1, args.steps + 1):
        reports = workload.step_once(ledger)
        limited += sum(x.limited_directions for x in reports)
        maximum_fraction = max(
            maximum_fraction, *(x.maximum_applied_correction_fraction for x in reports)
        )
        trace.append([ledger.checks_for(i)[-1].to_dict() for i in range(3)])
        print(step, ledger.max_relative_error(), limited, maximum_fraction, flush=True)
    result = dict(
        dtype=args.dtype,
        steps=args.steps,
        seconds=time.perf_counter() - started,
        counts=ledger.counts(),
        all_passed=ledger.all_passed(),
        errors=ledger.max_relative_error(),
        limited_directions=limited,
        max_fraction=maximum_fraction,
        cd=workload.summary()["cd"],
        finite=all(bool(torch.isfinite(x).all()) for x in workload.amr.level_populations),
        trace=trace,
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
