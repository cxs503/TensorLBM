"""Real periodic shear rollout, scalar viscosity gradient and checkpoint timing."""

import argparse
import json
import math
import time

import torch
from torch.utils.checkpoint import checkpoint

from tensorlbm.gemm_collision import collide_bgk_backend


def run(n, steps, device, backend, segment, lattice="D2Q9"):
    if lattice == "D2Q9":
        from tensorlbm.d2q9 import equilibrium, macroscopic
        from tensorlbm.solver import stream

        d = 2
    elif lattice == "D3Q19":
        from tensorlbm.d3q19 import equilibrium3d as equilibrium
        from tensorlbm.d3q19 import macroscopic3d as macroscopic
        from tensorlbm.solver3d import stream3d as stream

        d = 3
    elif lattice == "D3Q27":
        from tensorlbm.d3q27 import (
            equilibrium27 as equilibrium,
        )
        from tensorlbm.d3q27 import (
            macroscopic27 as macroscopic,
        )
        from tensorlbm.d3q27 import (
            stream27_roll as stream,
        )

        d = 3
    else:
        raise ValueError("unsupported lattice")
    y = torch.arange(n, device=device, dtype=torch.float64)
    wave = torch.sin(2 * math.pi * y / n)[:, None].expand(n, n)
    if d == 3:
        wave = wave.unsqueeze(0).expand(n, n, n)
    initial = equilibrium(
        torch.ones_like(wave), 0.02 * wave, *[torch.zeros_like(wave) for _ in range(d - 1)]
    )
    tau = torch.tensor(0.8, device=device, dtype=torch.float64, requires_grad=True)

    def block(f, t, count):
        for _ in range(count):
            f = stream(collide_bgk_backend(f, t, lattice=lattice, backend=backend))
        return f

    def sync():
        if device.type != "cpu":
            getattr(torch, device.type).synchronize()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    sync()
    start = time.perf_counter()
    f = initial
    if segment:
        for i in range(0, steps, segment):
            count = min(segment, steps - i)
            f = checkpoint(lambda x, t, c=count: block(x, t, c), f, tau, use_reentrant=False)
    else:
        f = block(f, tau, steps)
    _, ux, *_ = macroscopic(f)
    amp = (ux * wave).sum() / wave.square().sum()
    sync()
    mid = time.perf_counter()
    (grad,) = torch.autograd.grad(amp, tau)
    sync()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated(device) - base if device.type == "cuda" else None
    with torch.no_grad():
        eps = 1e-5

        def amplitude(t):
            _, u, *_ = macroscopic(block(initial, t, steps))
            return (u * wave).sum() / wave.square().sum()

        fd = (amplitude(0.8 + eps) - amplitude(0.8 - eps)) / (2 * eps)
    return dict(
        lattice=lattice,
        backend=backend,
        segment=segment,
        n=n,
        steps=steps,
        device=str(device),
        amplitude=float(amp.detach()),
        gradient=float(grad),
        finite_difference=float(fd),
        gradient_abs_error=float((grad - fd).abs()),
        forward_s=mid - start,
        backward_s=end - mid,
        total_s=end - start,
        peak_incremental_cuda_bytes=peak,
        physical_validation=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--lattice", choices=["D2Q9", "D3Q19", "D3Q27"], default="D2Q9")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--segment", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.n < 8 or a.steps < 1 or a.segment < 1:
        p.error("invalid grid or rollout length")
    torch.set_num_threads(1)
    rows = [
        run(a.n, a.steps, torch.device(a.device), b, s, a.lattice)
        for b in ("direct", "gemm", "split")
        for s in (0, a.segment)
    ]
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
