"""Periodic z-sharded automatic-differentiation probe.

The production SUBOFF shard path has physical z boundaries and therefore only
needs inner halos.  A fully periodic domain also needs the last plane of the
last rank to reach the first rank (and vice versa).  This module implements that
wrap-around halo as an autograd function and checks a small D3Q19 rollout against
an unsharded reference and finite differences.

Only ordinary CPU processes and the ``gloo`` backend are used.  The probe is
intentionally small; it is a correctness gate, not a performance benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .d3q19 import equilibrium3d
from .gemm_step import collide_gemm, kernels, stream_

__all__ = [
    "PeriodicHalo",
    "PeriodicHaloPad",
    "finite_difference_metrics",
    "make_inputs",
    "naive_sharded_rollout",
    "periodic_step",
    "reference_rollout",
    "relative_error",
    "run_probe",
]


@dataclass
class PeriodicHalo:
    """Rendezvous metadata and collectives counters for one rank."""

    rank: int
    world_size: int
    forward_calls: int = 0
    backward_calls: int = 0

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise ValueError("world_size must be positive")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("rank must lie in [0, world_size)")


class _AllReduceSum(torch.autograd.Function):
    """Sum a scalar over ranks; the adjoint copies the upstream gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        out = x.detach().clone()
        dist.all_reduce(out)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        return grad


class PeriodicHaloPad(torch.autograd.Function):
    """Pad a z slab with the periodic neighbour's first/last plane.

    Forward is a gather of edge planes.  Backward is the exact adjoint: the
    gradient of each ghost plane is returned to the rank that owns that plane.
    ``all_gather`` is used in both directions so every rank follows the same
    collective sequence, including the two-rank case where both neighbours are
    the same rank.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, comm: PeriodicHalo):  # type: ignore[override]
        if x.ndim != 4 or x.shape[0] != 19 or x.shape[1] < 1:
            raise ValueError("x must have shape (19, nz, ny, nx) with nz >= 1")
        ctx.comm = comm
        comm.forward_calls += 1
        if comm.world_size == 1:
            return x
        first = x[:, 0:1, :, :].contiguous()
        last = x[:, -1:, :, :].contiguous()
        firsts = [torch.empty_like(first) for _ in range(comm.world_size)]
        lasts = [torch.empty_like(last) for _ in range(comm.world_size)]
        dist.all_gather(firsts, first)
        dist.all_gather(lasts, last)
        lower = (comm.rank - 1) % comm.world_size
        upper = (comm.rank + 1) % comm.world_size
        return torch.cat((lasts[lower], x, firsts[upper]), dim=1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        comm: PeriodicHalo = ctx.comm
        comm.backward_calls += 1
        if comm.world_size == 1:
            return grad_out, None
        grad_lower = grad_out[:, 0:1, :, :].contiguous()
        grad_upper = grad_out[:, -1:, :, :].contiguous()
        grad_lowers = [torch.empty_like(grad_lower) for _ in range(comm.world_size)]
        grad_uppers = [torch.empty_like(grad_upper) for _ in range(comm.world_size)]
        dist.all_gather(grad_lowers, grad_lower)
        dist.all_gather(grad_uppers, grad_upper)
        lower = (comm.rank - 1) % comm.world_size
        upper = (comm.rank + 1) % comm.world_size
        grad = grad_out[:, 1:-1, :, :].clone()
        # The lower neighbour's upper ghost is our first plane.
        grad[:, 0:1, :, :] += grad_uppers[lower]
        # The upper neighbour's lower ghost is our last plane.
        grad[:, -1:, :, :] += grad_lowers[upper]
        return grad, None


def periodic_step(
    f: torch.Tensor, tau: torch.Tensor | float, comm: PeriodicHalo
) -> torch.Tensor:
    """One periodic D3Q19 step on a z slab with an autograd-aware wrap halo."""

    k = kernels(tau, dtype=f.dtype, device=f.device)
    collided = collide_gemm(
        f, k.P, k.M, split=True, backward_precision="float64"
    )
    if comm.world_size == 1:
        return stream_(collided)
    padded = PeriodicHaloPad.apply(collided, comm)
    # Only owned planes are retained.  The local roll is correct there because
    # the two outer planes are exactly the periodic neighbour planes.
    return stream_(padded)[:, 1:-1, :, :]


def reference_rollout(
    f0: torch.Tensor, tau: torch.Tensor | float, steps: int = 3
) -> torch.Tensor:
    """Unsharded periodic reference rollout."""

    if steps < 1:
        raise ValueError("steps must be positive")
    f = f0
    for _ in range(steps):
        k = kernels(tau, dtype=f.dtype, device=f.device)
        f = stream_(collide_gemm(f, k.P, k.M, split=True, backward_precision="float64"))
    return f


def naive_sharded_rollout(
    f0: torch.Tensor, tau: torch.Tensor | float, world_size: int = 2, steps: int = 3
) -> torch.Tensor:
    """Negative control: independent local rolls with no cross-rank halo."""

    if world_size < 1 or world_size > f0.shape[1]:
        raise ValueError("world_size must be positive and no larger than nz")
    nz = f0.shape[1]
    pieces = []
    for rank in range(world_size):
        z0 = rank * nz // world_size
        z1 = (rank + 1) * nz // world_size
        pieces.append(reference_rollout(f0[:, z0:z1, :, :], tau, steps=steps))
    return torch.cat(pieces, dim=1)


def make_inputs(
    shape: tuple[int, int, int] = (6, 5, 7), seed: int = 20261230
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic nonuniform FP64 populations, tau, loss weights and direction."""

    if len(shape) != 3 or any(n < 2 for n in shape):
        raise ValueError("shape must contain three integers >= 2")
    gen = torch.Generator().manual_seed(seed)
    nz, ny, nx = shape
    rho = torch.ones((nz, ny, nx), dtype=torch.float64)
    ux = torch.full_like(rho, 0.03)
    uy = torch.full_like(rho, -0.02)
    uz = torch.full_like(rho, 0.01)
    f0 = equilibrium3d(rho, ux, uy, uz)
    noise = torch.randn(f0.shape, generator=gen, dtype=torch.float64)
    f0 = f0 + 2.0e-3 * noise
    tau = torch.tensor(0.9, dtype=torch.float64)
    weights = torch.randn(f0.shape, generator=gen, dtype=torch.float64)
    direction = torch.randn(f0.shape, generator=gen, dtype=torch.float64)
    direction = direction / direction.abs().max().clamp_min(1.0e-30)
    return f0, tau, weights, direction


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Max absolute error normalised by the reference max magnitude."""

    if actual.shape != expected.shape:
        raise ValueError("tensor shapes must match")
    denom = expected.detach().abs().max().clamp_min(1.0e-30)
    return float((actual.detach() - expected.detach()).abs().max() / denom)


def _loss(f: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (f * weights).sum()


def finite_difference_metrics(
    f0: torch.Tensor,
    tau: torch.Tensor,
    weights: torch.Tensor,
    direction: torch.Tensor,
    steps: int = 3,
    h: float = 1.0e-5,
) -> dict[str, float]:
    """Compare reference AD with centred differences in tau and one field direction."""

    f = f0.detach().clone().requires_grad_(True)
    t = tau.detach().clone().requires_grad_(True)
    loss = _loss(reference_rollout(f, t, steps=steps), weights)
    grad_f, grad_t = torch.autograd.grad(loss, (f, t))
    ad_direction = float((grad_f * direction).sum())
    fd_direction = float(
        (
            _loss(reference_rollout(f0 + h * direction, tau, steps=steps), weights)
            - _loss(reference_rollout(f0 - h * direction, tau, steps=steps), weights)
        )
        / (2.0 * h)
    )
    fd_tau = float(
        (
            _loss(reference_rollout(f0, tau + h, steps=steps), weights)
            - _loss(reference_rollout(f0, tau - h, steps=steps), weights)
        )
        / (2.0 * h)
    )
    return {
        "ad_direction": ad_direction,
        "fd_direction": fd_direction,
        "direction_rel_error": abs(ad_direction - fd_direction)
        / max(abs(fd_direction), 1.0e-30),
        "ad_tau": float(grad_t),
        "fd_tau": fd_tau,
        "tau_rel_error": abs(float(grad_t) - fd_tau) / max(abs(fd_tau), 1.0e-30),
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _distributed_worker(
    rank: int,
    world_size: int,
    port: int,
    out_dir: str,
    f0: torch.Tensor,
    tau: torch.Tensor,
    weights: torch.Tensor,
    steps: int,
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://127.0.0.1:{port}",
    )
    try:
        nz = f0.shape[1]
        z0 = rank * nz // world_size
        z1 = (rank + 1) * nz // world_size
        local_f0 = f0[:, z0:z1, :, :].detach().clone().requires_grad_(True)
        local_tau = tau.detach().clone().requires_grad_(True)
        local_weights = weights[:, z0:z1, :, :]
        comm = PeriodicHalo(rank, world_size)
        f = local_f0
        for _ in range(steps):
            f = periodic_step(f, local_tau, comm)
        local_loss = _loss(f, local_weights)
        loss = _AllReduceSum.apply(local_loss)
        loss.backward()
        record = {
            "rank": rank,
            "z0": z0,
            "z1": z1,
            "loss": float(loss.detach()),
            "final": f.detach().tolist(),
            "grad_f0": local_f0.grad.detach().tolist(),
            "grad_tau": float(local_tau.grad.detach()),
            "halo_forward_calls": comm.forward_calls,
            "halo_backward_calls": comm.backward_calls,
        }
        path = Path(out_dir, f"rank{rank}.json")
        path.write_text(json.dumps(record), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _run_distributed(
    f0: torch.Tensor,
    tau: torch.Tensor,
    weights: torch.Tensor,
    world_size: int,
    steps: int,
    work_dir: Path,
) -> dict[str, Any]:
    if world_size < 2:
        raise ValueError("the distributed probe requires world_size >= 2")
    work_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    mp.spawn(
        _distributed_worker,
        args=(world_size, port, str(work_dir), f0, tau, weights, steps),
        nprocs=world_size,
        join=True,
    )
    records = [
        json.loads(Path(work_dir, f"rank{rank}.json").read_text(encoding="utf-8"))
        for rank in range(world_size)
    ]
    records.sort(key=lambda item: item["z0"])
    return {
        "loss": records[0]["loss"],
        "loss_spread": max(r["loss"] for r in records) - min(r["loss"] for r in records),
        "final": torch.cat([torch.tensor(r["final"], dtype=torch.float64) for r in records], dim=1),
        "grad_f0": torch.cat(
            [torch.tensor(r["grad_f0"], dtype=torch.float64) for r in records], dim=1
        ),
        "grad_tau": sum(r["grad_tau"] for r in records),
        "halo_forward_calls": [r["halo_forward_calls"] for r in records],
        "halo_backward_calls": [r["halo_backward_calls"] for r in records],
        "return_codes": [0] * world_size,
    }


def run_probe(
    shape: tuple[int, int, int] = (6, 5, 7),
    steps: int = 3,
    world_size: int = 2,
    work_dir: str | Path = "periodic_ad_probe_work",
) -> dict[str, Any]:
    """Run reference, negative control, distributed AD and finite differences."""

    if not (dist.is_available() and dist.is_gloo_available()):
        raise RuntimeError("the gloo backend is required")
    f0, tau, weights, direction = make_inputs(shape)
    ref_f = f0.detach().clone().requires_grad_(True)
    ref_tau = tau.detach().clone().requires_grad_(True)
    ref_loss = _loss(reference_rollout(ref_f, ref_tau, steps=steps), weights)
    ref_grad_f, ref_grad_tau = torch.autograd.grad(ref_loss, (ref_f, ref_tau))
    ref_final = reference_rollout(f0, tau, steps=steps)

    naive = naive_sharded_rollout(f0, tau, world_size=world_size, steps=steps)
    distributed = _run_distributed(
        f0, tau, weights, world_size, steps, Path(work_dir)
    )
    fd = finite_difference_metrics(f0, tau, weights, direction, steps=steps)

    metrics = {
        "distributed_final_rel_error": relative_error(distributed["final"], ref_final),
        "distributed_grad_f0_rel_error": relative_error(
            distributed["grad_f0"], ref_grad_f
        ),
        "distributed_grad_tau_rel_error": abs(distributed["grad_tau"] - float(ref_grad_tau))
        / max(abs(float(ref_grad_tau)), 1.0e-30),
        "distributed_loss_rel_error": abs(distributed["loss"] - float(ref_loss.detach()))
        / max(abs(float(ref_loss.detach())), 1.0e-30),
        "distributed_loss_spread": distributed["loss_spread"],
        "naive_local_roll_rel_error": relative_error(naive, ref_final),
        **fd,
    }
    thresholds = {
        "distributed_final_rel_error": 1.0e-12,
        "distributed_grad_f0_rel_error": 1.0e-12,
        "distributed_grad_tau_rel_error": 1.0e-12,
        "distributed_loss_rel_error": 1.0e-12,
        "distributed_loss_spread": 1.0e-12,
        "direction_rel_error": 1.0e-6,
        "tau_rel_error": 1.0e-6,
    }
    checks = {name: bool(metrics[name] <= limit) for name, limit in thresholds.items()}
    checks["naive_negative_control"] = bool(metrics["naive_local_roll_rel_error"] >= 1.0e-3)
    checks["halo_call_counts"] = bool(
        distributed["halo_forward_calls"] == [steps] * world_size
        and distributed["halo_backward_calls"] == [steps] * world_size
    )
    return {
        "schema": "periodic-sharded-ad-probe/v1",
        "config": {
            "shape": list(shape),
            "steps": steps,
            "world_size": world_size,
            "dtype": "float64",
            "collision": "bgk-split",
            "boundary": "periodic-all-axes",
            "backend": "gloo",
            "seed": 20261230,
            "fd_h": 1.0e-5,
        },
        "environment": {
            "torch": torch.__version__,
            "gloo_available": bool(dist.is_gloo_available()),
        },
        "metrics": metrics,
        "thresholds": thresholds,
        "checks": checks,
        "passed": all(checks.values()),
        "return_codes": distributed["return_codes"],
        "halo_forward_calls": distributed["halo_forward_calls"],
        "halo_backward_calls": distributed["halo_backward_calls"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the full probe and enforce gates")
    parser.add_argument("--output", default="periodic_ad_probe.json")
    parser.add_argument("--work-dir", default="periodic_ad_probe_work")
    parser.add_argument("--shape", nargs=3, type=int, default=(6, 5, 7))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--world-size", type=int, default=2)
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    result = run_probe(
        shape=tuple(args.shape),
        steps=args.steps,
        world_size=args.world_size,
        work_dir=args.work_dir,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "metrics": result["metrics"],
                "checks": result["checks"],
                "output": str(output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
