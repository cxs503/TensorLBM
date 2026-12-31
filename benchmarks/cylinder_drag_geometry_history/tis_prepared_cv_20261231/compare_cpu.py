"""Real paired D20 continuation from an identical remeshed initial field.

Short performance/parity experiment only; never a physical acceptance test.
"""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import time

import torch

from tensorlbm.cylinder_bfl_control_volume import (
    CylinderBFLControlVolumeConfig, run_cylinder_bfl_control_volume,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-state", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = CylinderBFLControlVolumeConfig(
        nx=400, ny=400, nz=1, radius=10, reynolds=100, lattice_speed=.08,
        steps=args.steps, warmup_steps=4, ramp_steps=0, sponge_width=40,
        cv_margin=16, collision_model="planar_cumulant_d2q9",
        bfl_backend="sparse_stationary", report_interval=0, device="cpu",
    )
    results, states = {}, {}
    for backend in ("dense", "prepared_sparse"):
        checkpoint = args.out / (backend + ".pt")
        start = time.perf_counter()
        result = run_cylinder_bfl_control_volume(
            replace(config, cv_observer_backend=backend, checkpoint_path=str(checkpoint)),
            initial_state_path=args.initial_state,
        )
        elapsed = time.perf_counter() - start
        states[backend] = torch.load(checkpoint, weights_only=True)
        results[backend] = {
            "elapsed_seconds": elapsed,
            "seconds_per_step": elapsed / args.steps,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "cd": result["result"]["cd_control_volume"],
        }
        print(backend, results[backend], flush=True)
    errors = {
        name: float((states["dense"][name]-states["prepared_sparse"][name]).abs().max())
        for name in ("populations", "drag_force_history", "bfl_drag_history", "lift_force_history")
    }
    admitted = errors["populations"] == 0 and max(errors.values()) <= 2e-12
    report = {
        "schema": "tensorlbm-prepared-cv-cpu-parity-v1",
        "steps": args.steps,
        "threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
        "initial_state_sha256": hashlib.sha256(args.initial_state.read_bytes()).hexdigest(),
        "runs": results,
        "max_absolute_errors": errors,
        "speedup_dense_over_prepared": results["dense"]["elapsed_seconds"] / results["prepared_sparse"]["elapsed_seconds"],
        "parity_admitted": admitted,
        "physical_validation": False,
    }
    (args.out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    if not admitted:
        raise SystemExit("prepared observer parity gate failed")


if __name__ == "__main__":
    main()
