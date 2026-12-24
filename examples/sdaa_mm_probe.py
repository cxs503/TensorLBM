"""Where the GEMM-form step loses on an accelerator: micro-benchmark of the step's matmuls and pack/unpack.

Times each building block of the GEMM step on a periodic block of ``19 x nz x ny x nx`` cells and reports
the peak memory.  The populations live either Q-major (``19 x N``, the production layout: the reductions
are ``(k x 19) @ (19 x N)``) or cells-major (``N x 19``: the reductions are ``(N x 19) @ (19 x k)``); both
are timed so that the device's preferred GEMM shape is known.  Every operation runs in its own process so
that a vendor kernel failure or a leaked workspace cannot poison the following lines.  Run with
``PYTHONPATH=src``::

    python examples/sdaa_mm_probe.py --device sdaa
    python examples/sdaa_mm_probe.py --device cuda --only "mm P" --shapes 128x128x128
"""

from __future__ import annotations

import argparse
import resource
import subprocess
import sys
import time

import torch

from tensorlbm import gemm_step as gs
from tensorlbm.autograd_path import differentiable_step

OPS = [
    "elementwise f*2",
    "mm P(4x19)@f(19xN)",
    "mm M[:,19:](19x10)@[rho;K](10xN)",
    "linear f.T(Nx19)@P.T(19x4)",
    "mm fT(Nx19)@P.T(19x4) cells-major",
    "mm XT(Nx29)@M.T(29x19) cells-major",
    "addmm fT, XT[:,19:]@M[:,19:].T cells-major",
    "roll f4 (1,0,0)",
    "stream_",
    "collide gemm split",
    "collide gemm packed",
    "step gemm split",
    "step gemm packed",
    "step eager",
]


class Timer:
    def __init__(self, device: torch.device, reps: int) -> None:
        self.device = device
        self.reps = reps
        self.mod = getattr(torch, device.type, None) if device.type not in ("cpu", "mps") else None

    def sync(self) -> None:
        if self.mod is not None:
            self.mod.synchronize(self.device)

    def peak_gb(self) -> float:
        if self.mod is not None:
            return self.mod.max_memory_allocated(self.device) / 2**30
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

    def run(self, label: str, fn) -> str:
        if self.mod is not None:
            self.mod.reset_peak_memory_stats()
        fn()
        self.sync()
        t0 = time.perf_counter()
        for _ in range(self.reps):
            fn()
        self.sync()
        dt = (time.perf_counter() - t0) / self.reps
        return f"  {label:52s} {1e3 * dt:9.2f} ms   peak {self.peak_gb():6.2f} GB"


def make_op(name: str, k: gs.GemmKernels, f4: torch.Tensor, X: torch.Tensor):
    """The callable timed for *name*; ``f4`` is ``(19, nz, ny, nx)``, ``X`` is ``(29, N)``."""
    f = f4.reshape(19, -1)
    fT = f.t().contiguous()
    XT = X.t().contiguous()
    mc = k.M[:, 19:].contiguous()
    ops = {
        "elementwise f*2": lambda: f * 2.0,
        "mm P(4x19)@f(19xN)": lambda: torch.mm(k.P, f),
        "mm M[:,19:](19x10)@[rho;K](10xN)": lambda: torch.mm(mc, X[19:]),
        "linear f.T(Nx19)@P.T(19x4)": lambda: torch.nn.functional.linear(f.t(), k.P),
        "mm fT(Nx19)@P.T(19x4) cells-major": lambda: torch.mm(fT, k.P.t()),
        "mm XT(Nx29)@M.T(29x19) cells-major": lambda: torch.mm(XT, k.M.t()),
        "addmm fT, XT[:,19:]@M[:,19:].T cells-major": lambda: torch.addmm(
            fT, XT[:, 19:], k.M[:, 19:].t(), beta=2.0
        ),
        "roll f4 (1,0,0)": lambda: torch.roll(f4, (1, 0, 0), dims=(1, 2, 3)),
        "stream_": lambda: gs.stream_(f4),
        "collide gemm split": lambda: gs.collide_gemm(f4, k.P, k.M, split=True),
        "collide gemm packed": lambda: gs.collide_gemm(f4, k.P, k.M, split=False),
        "step gemm split": lambda: gs.differentiable_step_gemm(f4, 0.55, None),
        "step gemm packed": lambda: gs.differentiable_step_gemm(f4, 0.55, None, form="packed"),
        "step eager": lambda: differentiable_step(f4, 0.55, None),
    }
    return ops[name]


def one(device: torch.device, shape: str, name: str, reps: int) -> None:
    nx, ny, nz = (int(v) for v in shape.split("x"))
    n = nx * ny * nz
    with torch.no_grad():
        k = gs.kernels(0.55, device=device)
        f4 = 1.0 + 0.01 * torch.rand(19, nz, ny, nx, device=device)
        X = torch.rand(29, n, device=device)
        line = Timer(device, reps).run(f"{name} [{n / 1e6:.2f} M cells]", make_op(name, k, f4, X))
    print(line, flush=True)


def each(
    device: torch.device, shapes: list[str], names: list[str], reps: int, timeout: int
) -> None:
    for shape in shapes:
        n = 1
        for v in shape.split("x"):
            n *= int(v)
        print(f"== block {shape}: {n / 1e6:.3f} M cells", flush=True)
        for name in names:
            argv = [
                sys.executable,
                __file__,
                "--device",
                str(device),
                "--only",
                name,
                "--shapes",
                shape,
            ]
            argv += ["--reps", str(reps)]
            try:
                p = subprocess.run(argv, timeout=timeout, capture_output=True, text=True)
            except subprocess.TimeoutExpired:
                print(f"  {name:52s} TIMEOUT after {timeout} s", flush=True)
                continue
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("  ")]
            if p.returncode == 0 and lines:
                print(lines[-1], flush=True)
            else:
                tail = (p.stderr.strip().splitlines() or [""])[-1][:150]
                print(f"  {name:52s} CRASH rc={p.returncode} {tail}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--device", default="sdaa")
    ap.add_argument(
        "--shapes", default="128x128x128,240x84x84", help="nx x ny x nz blocks (comma separated)"
    )
    ap.add_argument(
        "--only", default="", help="time this one operation (internal: one process per operation)"
    )
    ap.add_argument(
        "--ops", default="", help="comma separated subset of the operations (default: all)"
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300, help="seconds allowed per operation")
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.only:
        one(device, args.shapes, args.only, args.reps)
        return
    names = [o for o in OPS if not args.ops or o in args.ops.split(",")]
    each(device, args.shapes.split(","), names, args.reps, args.timeout)


if __name__ == "__main__":
    main()
