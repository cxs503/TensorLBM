"""Periodic shear-wave decay: viscosity, conservation and mixed precision.

Uses public collision and streaming kernels. No production validation claim.
"""

import argparse
import json
import math
import time

import torch

from tensorlbm.gemm_collision import (
    collide_bgk_gemm,
    collide_bgk_gemm_mixed,
    collide_bgk_gemm_mixed_conservative,
)


def run(n, steps, tau, device, low_dtype, lattice="D2Q9"):
    if lattice == "D2Q9":
        from tensorlbm.d2q9 import equilibrium, macroscopic
        from tensorlbm.solver import collide_bgk, stream

        d = 2
    elif lattice == "D3Q19":
        from tensorlbm.d3q19 import equilibrium3d as equilibrium
        from tensorlbm.d3q19 import macroscopic3d as macroscopic
        from tensorlbm.solver3d import collide_bgk3d as collide_bgk
        from tensorlbm.solver3d import stream3d as stream

        d = 3
    elif lattice == "D3Q27":
        from tensorlbm.d3q27 import (
            collide_bgk27 as collide_bgk,
        )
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
    y = torch.arange(n, device=device, dtype=torch.float32)
    wave = torch.sin(2 * math.pi * y / n)[:, None].expand(n, n)
    if d == 3:
        wave = wave.unsqueeze(0).expand(n, n, n)
    rho = torch.ones_like(wave)
    initial = equilibrium(rho, 0.02 * wave, *[torch.zeros_like(wave) for _ in range(d - 1)])
    routes = {
        "direct": lambda f: collide_bgk(f, tau),
        "gemm": lambda f: collide_bgk_gemm(f, tau, lattice=lattice),
        "mixed": lambda f: collide_bgk_gemm_mixed(f, tau, lattice=lattice, gemm_dtype=low_dtype),
        "mixed_conservative": lambda f: collide_bgk_gemm_mixed_conservative(
            f, tau, lattice=lattice, gemm_dtype=low_dtype
        ),
    }

    def sync():
        if device.type != "cpu":
            getattr(torch, device.type).synchronize()

    def metrics(f):
        rho, ux, *transverse = macroscopic(f)
        return [
            float((ux.double() * wave.double()).sum() / wave.double().square().sum()),
            float(f.double().sum()),
            [float((rho.double() * u.double()).sum()) for u in (ux, *transverse)],
            float(f.min()),
        ]

    nu = (tau - 0.5) / 3
    expected = 0.02 * math.exp(-nu * (2 * math.pi / n) ** 2 * steps)
    rows = []
    with torch.no_grad():
        for name, collision in routes.items():
            f = initial.clone()
            start = metrics(f)
            for _ in range(5):
                stream(collision(f))
            sync()
            t = time.perf_counter()
            for _ in range(steps):
                f = stream(collision(f))
            sync()
            elapsed = time.perf_counter() - t
            finite = bool(torch.isfinite(f).all())
            row = dict(
                route=name, finite=finite, elapsed_s=elapsed, mlups=n**d * steps / elapsed / 1e6
            )
            if finite:
                amp, mass, momentum, minimum = metrics(f)
                row.update(
                    amplitude=amp,
                    analytic_amplitude=expected,
                    relative_amplitude_error=abs(amp - expected) / expected,
                    relative_mass_drift=abs(mass - start[1]) / start[1],
                    momentum_drift=[a - b for a, b in zip(momentum, start[2])],
                    min_population=minimum,
                    effective_viscosity=-math.log(amp / start[0]) / ((2 * math.pi / n) ** 2 * steps)
                    if amp > 0
                    else None,
                )
            rows.append(row)
    return dict(
        lattice=lattice,
        n=n,
        steps=steps,
        tau=tau,
        viscosity=nu,
        device=str(device),
        low_dtype=str(low_dtype),
        physical_validation=False,
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lattice", choices=["D2Q9", "D3Q19", "D3Q27"], default="D2Q9")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--low-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.n < 8 or args.steps < 1 or not 0.5 < args.tau < 2:
        ap.error("invalid grid, steps or tau")
    torch.set_num_threads(1)
    result = run(
        args.n,
        args.steps,
        args.tau,
        torch.device(args.device),
        getattr(torch, args.low_dtype),
        args.lattice,
    )
    with open(args.out, "w") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
