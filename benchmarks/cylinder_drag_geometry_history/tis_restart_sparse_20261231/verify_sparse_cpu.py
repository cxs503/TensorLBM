"""Real 100-step dense/sparse stationary cylinder equivalence experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from tensorlbm.cylinder_bfl_control_volume import (
    CylinderBFLControlVolumeConfig,
    run_cylinder_bfl_control_volume,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    p = parser.parse_args().out
    p.mkdir(parents=True, exist_ok=True)
    reports = []
    for d in (10, 12):
        states = []
        runs = {}
        for backend in ("dense", "sparse_stationary"):
            ck = p / f"D{d}-{backend}.pt"
            r = run_cylinder_bfl_control_volume(CylinderBFLControlVolumeConfig(
                nx=20*d, ny=20*d, nz=1, radius=d/2, reynolds=100,
                lattice_speed=.08, collision_model="planar_cumulant_d2q9",
                bfl_backend=backend, steps=100, warmup_steps=20, ramp_steps=20,
                sponge_width=20, report_interval=0, checkpoint_path=str(ck),
            ))
            states.append(torch.load(ck, weights_only=True))
            runs[backend] = r
            (p / f"D{d}-{backend}.json").write_text(json.dumps(r, indent=2)+"\n")
        fields = ("populations", "drag_force_history", "bfl_drag_history", "lift_force_history")
        exact = {f: torch.equal(states[0][f], states[1][f]) for f in fields}
        report = {
            "diameter": d, "steps": 100, "exact": exact,
            "dense_elapsed_s": runs["dense"]["runtime"]["invocation_elapsed_seconds"],
            "sparse_elapsed_s": runs["sparse_stationary"]["runtime"]["invocation_elapsed_seconds"],
            "tensor_sha256": {
                backend: {f: hashlib.sha256(st[f].contiguous().numpy().tobytes()).hexdigest()
                          for f in fields}
                for backend, st in zip(("dense", "sparse_stationary"), states, strict=True)
            },
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
        if not all(exact.values()):
            raise RuntimeError("dense/sparse cylinder trajectories differ")
    (p / "comparison.json").write_text(json.dumps(reports, indent=2)+"\n")


if __name__ == "__main__":
    main()
