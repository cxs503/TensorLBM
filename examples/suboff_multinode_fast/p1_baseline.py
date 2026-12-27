"""P1 baseline: eager gloo distributed SUBOFF runner (production operator chain).

Runs :class:`~tensorlbm.suboff_torch_distributed.SuboffTorchDistributedRunner`
(``backend="gloo"``) on a z-slab decomposition of the L=240 SUBOFF grid
(``(19, 504, 504, 1440)``), one rank per node (``one rank per node``).
Reports per-rank MLUPS, the halo-exchange time and the force all-reduce, so the
multinode fast path (``suboff_fast_dist``) can be compared against this eager
production baseline on the same cluster.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

import torch
import torch.distributed as dist

from tensorlbm.suboff_cmk_kbc_runner import SuboffCmkKbcConfig
from tensorlbm.suboff_torch_distributed import SuboffTorchDistributedRunner


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=240)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    # default rendezvous host: the IPv4 loopback address (reserved loopback name)
    master = os.environ.get("MASTER_ADDR") or socket.gethostbyname("localhost")
    port = int(os.environ.get("MASTER_PORT", "29500"))

    nx = int(round(6.0 * a.L))
    ny = nz = int(round(2.1 * a.L))
    config = SuboffCmkKbcConfig(
        re=200.0,
        collision="CM",
        turbulence_model="smagorinsky",
        nx=nx,
        ny=ny,
        nz=nz,
        n_steps=a.steps,
        u_in=0.06,
        hull_length=float(a.L),
        device="cpu",
    )

    dist.init_process_group(backend="gloo", init_method=f"tcp://{master}:{port}",
                            rank=rank, world_size=world)
    runner = SuboffTorchDistributedRunner(
        config,
        world_size=world,
        rank=rank,
        device="cpu",
        backend="gloo",
        mass_every=10,
    )
    t0 = time.perf_counter()
    result = runner.run(a.steps + a.warm)
    wall = time.perf_counter() - t0

    ncell = nx * ny * nz
    mlups = ncell * (a.steps + a.warm) / wall / 1e6
    rec = {
        "rank": rank,
        "world": world,
        "L": a.L,
        "grid": [nx, ny, nz],
        "ncell": ncell,
        "steps": a.steps + a.warm,
        "wall_s": round(wall, 3),
        "mlups": round(mlups, 2),
        "finite": result.get("finite"),
        "steps_completed": result.get("steps_completed"),
        "forces": result.get("forces", [])[-3:],
    }
    line = "P1 " + json.dumps(rec)
    print(line, flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(line + "\n")
    print("P1DON", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
