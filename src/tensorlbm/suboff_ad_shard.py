"""Differentiable SUBOFF bare-hull drag on a z-slab NUMA decomposition (one process per domain).

:mod:`tensorlbm.suboff_ad` differentiates the single-process GEMM step of :mod:`tensorlbm.gemm_step`
on the production grid.  The state ``(19, nz, ny, nx)`` of the large cases does not fit one process
(and at the largest size not one node), while the forward-only NUMA-sharded executor
(:mod:`tensorlbm.suboff_fast_cpu`) shows that sixteen one-domain processes on one node are an order
of magnitude faster than one process over four domains.  This module is the differentiable
counterpart: the same z-slab decomposition, driven by :func:`differentiable_step_gemm` unchanged, with
an autograd-aware halo exchange.

Design
------
* Every rank owns the slab ``z in [z0, z0 + nzl)`` of the populations and of the fluid weight.
  The x (inlet / outlet) and y (wall) closures stay local to a rank; the physical z closures belong
  to the first / last rank only.
* Before every step a rank pads its slab with one ghost plane per inner side
  (:class:`HaloPad`): ``f_ext = [ghost_lo, f_loc, ghost_hi]``.  The step then runs unchanged on
  ``f_ext``: its periodic pull streaming lets the local edge cells read the neighbour's plane, and its
  z closures land on the ghost planes of an inner rank (garbage that is dropped after the step) and
  on the physical planes of the first / last rank.  Nothing inside the step needs a hook.
* :class:`HaloPad` is an ``autograd.Function``: its backward sends the gradient of a ghost plane back
  to its owner, which adds it to the gradient of the edge plane it came from (the adjoint of a
  gather / copy).
* The fluid weight is padded the same way, so the band plan of the soft operators is the plan of the
  padded slab and the weight gradient of a neighbour's edge plane is routed back to that neighbour.
* The Ladd force is evaluated per rank on the local probe and summed with :class:`AllReduceSum`
  (adjoint of a sum = the upstream gradient copied to every rank); the parameter gradients are
  partial sums over ranks and are summed once after ``backward()``.

Nothing here is specific to a machine: ranks are ordinary processes of one ``gloo`` group.  The
in-process launcher uses loopback; a per-rank launcher may instead export the four standard
PyTorch distributed environment variables, in which case ``run_rank`` joins the supplied TCP
rendezvous and the same halo/autograd path is used across nodes.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import os
import resource
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint as _checkpoint

from .autograd_path import obstacle_force
from .diff_voxelize import DIFF_PARAM_NAMES
from .gemm_step import band_plan, differentiable_step_gemm
from .suboff_ad import SuboffAdConfig, SuboffAdGeometry, initial_field

__all__ = [
    "AllReduceSum",
    "HaloExchange",
    "HaloPad",
    "ShardPlan",
    "ShardRollout",
    "collect_fx",
    "free_port",
    "launch_sharded",
    "merge_results",
    "plan_shards",
    "run_rank",
    "sharded_backward",
    "sharded_drag_loss",
    "sharded_rollout",
    "spawn_sharded",
]


# --------------------------------------------------------------------------- #
# decomposition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShardPlan:
    """The z-slab owned by one rank."""

    rank: int
    world_size: int
    z0: int
    nzl: int

    @property
    def pad_lo(self) -> bool:
        """An inner (ghost) plane is prepended: a lower neighbour exists."""
        return self.rank > 0

    @property
    def pad_hi(self) -> bool:
        """An inner (ghost) plane is appended: an upper neighbour exists."""
        return self.rank < self.world_size - 1

    @property
    def lo(self) -> int:
        """Offset of the owned slab inside the padded tensor."""
        return 1 if self.pad_lo else 0


def plan_shards(nz: int, world_size: int) -> list[ShardPlan]:
    """Split ``[0, nz)`` into *world_size* contiguous slabs (``nzl`` differs by at most one)."""
    if world_size < 1 or world_size > nz:
        raise ValueError(f"cannot split nz={nz} into {world_size} slabs")
    return [
        ShardPlan(
            r,
            world_size,
            (r * nz) // world_size,
            ((r + 1) * nz) // world_size - (r * nz) // world_size,
        )
        for r in range(world_size)
    ]


# --------------------------------------------------------------------------- #
# halo exchange (autograd-aware)
# --------------------------------------------------------------------------- #
_TRACE = bool(os.environ.get("TENSORLBM_AD_SHARD_TRACE"))


def _trace_line(comm, text: str) -> None:
    path = os.environ.get("TENSORLBM_AD_SHARD_TRACE_FILE")
    if path:
        with open(f"{path}.{comm.rank}", "a") as fh:
            fh.write("## " + text + "\n")
    else:
        print(f"[halo rank={comm.rank}] ## {text}", flush=True)


class HaloExchange:
    """Point-to-point exchange of z edge planes between neighbouring ranks of one process group.

    ``exchange(send_lo, send_hi)`` sends *send_lo* (the owned first plane) to the lower neighbour and
    *send_hi* (the owned last plane) to the upper neighbour, and returns the planes received from
    them.  In the forward pass of :class:`HaloPad` the received planes are the ghost planes; in its
    backward pass the roles are mirrored (each rank sends back the gradient of the ghost plane it
    holds and receives the gradient of the edge plane it had sent), which is why the same primitive
    serves both directions.
    """

    def __init__(self, plan: ShardPlan) -> None:
        self.plan = plan
        self.rank = plan.rank
        self.pad_lo = plan.pad_lo
        self.pad_hi = plan.pad_hi
        self._tag = 0
        self.phase = "fwd"
        self.halo_s = 0.0
        self.halo_bytes = 0
        self.calls = 0

    def exchange(self, send_lo, send_hi, plane_shape, dtype, device):
        """One round of sends / receives; ``(recv_lo, recv_hi)`` are ``None`` where no neighbour."""
        tag = self._tag
        self._tag += 1
        if _TRACE:  # debugging aid: TENSORLBM_AD_SHARD_TRACE=1 prints every exchange
            line = (
                f"tag={tag} {self.phase} lo={None if send_lo is None else tuple(send_lo.shape)} "
                f"hi={None if send_hi is None else tuple(send_hi.shape)} recv={plane_shape}\n"
            )
            path = os.environ.get("TENSORLBM_AD_SHARD_TRACE_FILE")
            if path:
                with open(f"{path}.{self.rank}", "a") as fh:
                    fh.write(line)
            else:
                print(f"[halo rank={self.rank}] " + line, end="", flush=True)
        t0 = time.perf_counter()
        reqs = []
        recv_lo = recv_hi = None
        if self.pad_lo:
            recv_lo = torch.empty(plane_shape, dtype=dtype, device=device)
            reqs.append(dist.irecv(recv_lo, self.rank - 1, tag=tag))
            reqs.append(dist.isend(send_lo.contiguous(), self.rank - 1, tag=tag))
        if self.pad_hi:
            recv_hi = torch.empty(plane_shape, dtype=dtype, device=device)
            reqs.append(dist.irecv(recv_hi, self.rank + 1, tag=tag))
            reqs.append(dist.isend(send_hi.contiguous(), self.rank + 1, tag=tag))
        for req in reqs:
            req.wait()
        self.halo_s += time.perf_counter() - t0
        self.calls += 1
        self.halo_bytes += 2 * sum(
            t.numel() * t.element_size() for t in (recv_lo, recv_hi) if t is not None
        )
        return recv_lo, recv_hi

    def pad(self, f_loc: torch.Tensor) -> torch.Tensor:
        """``f_loc`` with one ghost plane per inner side (identity for a single rank)."""
        return HaloPad.apply(f_loc, self)


class HaloPad(torch.autograd.Function):
    """Pad the owned z-slab with the neighbours' edge planes; the adjoint routes ghost gradients home."""

    @staticmethod
    def forward(ctx, f_loc: torch.Tensor, comm: HaloExchange) -> torch.Tensor:  # type: ignore[override]
        ctx.comm = comm
        comm.phase = "fwd"
        # planes keep their z axis (length 1) so that they concatenate with (Q, nz, ny, nx) and (nz, ny, nx)
        shape = tuple(f_loc.shape[:-3]) + (1,) + tuple(f_loc.shape[-2:])
        ghost_lo, ghost_hi = comm.exchange(
            f_loc[..., 0:1, :, :], f_loc[..., -1:, :, :], shape, f_loc.dtype, f_loc.device
        )
        parts = []
        if comm.pad_lo:
            parts.append(ghost_lo)
        parts.append(f_loc)
        if comm.pad_hi:
            parts.append(ghost_hi)
        return torch.cat(parts, dim=f_loc.dim() - 3)  # z axis: (Q, nz, ny, nx) or (nz, ny, nx)

    @staticmethod
    def backward(ctx, g_ext: torch.Tensor):  # type: ignore[override]
        comm: HaloExchange = ctx.comm
        comm.phase = "bwd"
        lo, nzl = comm.plan.lo, comm.plan.nzl
        send_lo = g_ext[..., 0:1, :, :] if comm.pad_lo else None
        send_hi = g_ext[..., -1:, :, :] if comm.pad_hi else None
        shape = tuple(g_ext.shape[:-3]) + (1,) + tuple(g_ext.shape[-2:])
        recv_lo, recv_hi = comm.exchange(send_lo, send_hi, shape, g_ext.dtype, g_ext.device)
        g_loc = g_ext[..., lo : lo + nzl, :, :].clone()
        # the lower neighbour holds our first plane as its upper ghost and returns that gradient
        if comm.pad_lo:
            g_loc[..., 0, :, :] += recv_lo[..., 0, :, :]
        # the upper neighbour holds our last plane as its lower ghost and returns that gradient
        if comm.pad_hi:
            g_loc[..., -1, :, :] += recv_hi[..., 0, :, :]
        return g_loc, None


class AllReduceSum(torch.autograd.Function):
    """Sum a scalar over the ranks; the adjoint hands the upstream gradient to every rank unchanged."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, comm: HaloExchange | None) -> torch.Tensor:  # type: ignore[override]
        out = x.detach().clone()
        dist.all_reduce(out)
        return out

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        return g, None


class _MeanNormalization(torch.autograd.Function):
    """Identity forward; average the local normalisation gradient before the rank sum.

    Every rank evaluates the same global ``Cd`` normalisation, while ``sharded_backward`` sums
    parameter gradients.  Scaling only this branch by ``1 / world_size`` prevents the denominator
    contribution from being counted once per rank; the geometry/force branch is not scaled.
    """

    @staticmethod
    def forward(ctx, r: torch.Tensor, world_size: int) -> torch.Tensor:  # type: ignore[override]
        ctx.world_size = world_size
        return r.clone()

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        return g / ctx.world_size, None


# --------------------------------------------------------------------------- #
# sharded differentiable rollout
# --------------------------------------------------------------------------- #
def _validate_integer(name: str, value: Any, *, minimum: int) -> int:
    """Return a plain integer after rejecting bools and non-integral runtime values."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_fd_params(fd_params: Any) -> tuple[str, ...]:
    """Validate finite-difference parameter names before any rollout is built."""
    if fd_params is None or isinstance(fd_params, (str, bytes)):
        raise ValueError("fd_params must be an iterable of parameter names")
    try:
        params = tuple(fd_params)
    except TypeError as exc:
        raise ValueError("fd_params must be an iterable of parameter names") from exc
    if any(not isinstance(name, str) or name not in DIFF_PARAM_NAMES for name in params):
        raise ValueError(f"fd_params must contain only {DIFF_PARAM_NAMES}")
    if len(set(params)) != len(params):
        raise ValueError("fd_params must not contain duplicates")
    return params


def _validate_fd_rel(fd_rel: Any) -> tuple[float, ...]:
    """Parse one or more finite, strictly positive relative FD steps."""
    if isinstance(fd_rel, bool) or not isinstance(fd_rel, (numbers.Real, str)):
        raise ValueError("fd_rel must be a positive finite number or comma-separated string")
    tokens = str(fd_rel).split(",") if isinstance(fd_rel, str) else [str(fd_rel)]
    if not tokens or any(token.strip() == "" for token in tokens):
        raise ValueError("fd_rel must not contain empty entries")
    try:
        values = tuple(float(token) for token in tokens)
    except (TypeError, ValueError) as exc:
        raise ValueError("fd_rel must contain only numbers") from exc
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("fd_rel entries must be finite and strictly positive")
    return values


def _validate_runtime_request(
    steps: int | None,
    fwd_steps: int,
    fd_params: Any,
    fd_rel: Any,
) -> tuple[int | None, int, tuple[str, ...], tuple[float, ...]]:
    checked_steps = None if steps is None else _validate_integer("steps", steps, minimum=1)
    checked_fwd_steps = _validate_integer("fwd_steps", fwd_steps, minimum=0)
    checked_fd_params = _validate_fd_params(fd_params)
    checked_fd_rel = _validate_fd_rel(fd_rel)
    return checked_steps, checked_fwd_steps, checked_fd_params, checked_fd_rel


@dataclass
class ShardRollout:
    """Local result of a sharded rollout."""

    f: torch.Tensor
    probes: list[torch.Tensor]
    weight: torch.Tensor
    fx_local: list[torch.Tensor]
    geom: SuboffAdGeometry
    plan: ShardPlan
    w_touch: torch.Tensor | None = None  # zero-valued term that keeps the weight halo in the graph
    halo_calls_start: int = 0
    checkpointed: bool = False


def sharded_rollout(
    cfg: SuboffAdConfig,
    plan: ShardPlan,
    comm: HaloExchange | None,
    *,
    n_steps: int | None = None,
    checkpoint: bool | None = None,
    geom: SuboffAdGeometry | None = None,
    f0: torch.Tensor | None = None,
    sdf_dtype: str | None = None,
) -> ShardRollout:
    """Roll the local slab for ``n_steps`` GEMM steps, keeping the graph (and the local probe forces).

    The step itself is :func:`tensorlbm.gemm_step.differentiable_step_gemm` on the padded slab; the
    weight and its band plan are evaluated once per window, as the single-process rollout does.
    """
    steps = cfg.n_steps if n_steps is None else _validate_integer("n_steps", n_steps, minimum=1)
    ckpt = cfg.checkpoint if checkpoint is None else checkpoint
    if cfg.solver != "gemm":
        raise ValueError(
            "sharded_rollout supports only solver='gemm'; the eager step has no halo-aware "
            f"slab implementation, got solver={cfg.solver!r}"
        )
    if geom is None:
        # sdf_dtype: evaluate the SDF -> weight map in another precision than the state (the weight is
        # cast to the state dtype); its derivative is then accumulated in that precision.
        geom = SuboffAdGeometry(
            cfg.grid.slab(plan.z0, plan.nzl),
            cfg.mults,
            epsilon=cfg.epsilon,
            device=cfg.device,
            dtype=cfg.dt if sdf_dtype is None else getattr(torch, sdf_dtype),
        )
    dev = torch.device(cfg.device)
    if sdf_dtype is None or getattr(torch, sdf_dtype) == cfg.dt:
        w_loc = geom.fluid_weight(dtype=cfg.dt, device=dev)
    else:  # SDF -> weight map in *sdf_dtype*, state weight in the state dtype
        w_loc = geom.fluid_weight(dtype=getattr(torch, sdf_dtype), device=dev).to(cfg.dt)
    if cfg.weight_mode == "field":
        w_loc = w_loc.detach().requires_grad_(True)
    f = initial_field(w_loc, cfg) if f0 is None else f0
    if comm is not None and not f.requires_grad:
        # A slab without a solid cell gets an initial field that does not depend on the weight, so
        # the first step's padded tensor would not be part of the graph and its halo exchange would
        # be missing from the backward pass (the sequence must be the same on every rank).  The
        # zero-valued term makes the field graph-connected without changing its value or gradient.
        f = f + w_loc.sum() * 0.0
    halo_calls_start = comm.calls if comm is not None else 0
    w_ext = w_loc if comm is None else comm.pad(w_loc)
    band = band_plan(1.0 - w_ext)
    # A rank whose padded slab holds no solid cell receives no gradient through the band plan.  The
    # point-to-point sequence must nevertheless be identical on every rank (the tags are a call
    # counter), so a zero-valued term keeps the weight halo exchange in the graph of every rank.  Its
    # second term makes that exchange depend on the gradient of the first step's padded tensor, i.e.
    # on the last state exchange of the backward pass: the weight exchange is always the last one.
    w_touch = None if comm is None else w_ext.sum() * 0.0
    f_ext_first = None
    inlet, outlet, walls = cfg.specs
    sl = slice(plan.lo, plan.lo + plan.nzl)

    def step(f_loc: torch.Tensor):
        nonlocal f_ext_first
        f_ext = f_loc if comm is None else comm.pad(f_loc)
        if f_ext_first is None:
            f_ext_first = f_ext
        if (
            _TRACE and f_ext.requires_grad
        ):  # debugging aid: which step's padded gradient is computed
            step_index = len(probes)
            f_ext.register_hook(
                lambda g, k=step_index: _trace_line(
                    comm, f"grad of padded f of step {k} (shape {tuple(g.shape)})"
                )
            )
        f_new, probe = differentiable_step_gemm(
            f_ext,
            cfg.tau,
            None,
            return_probe=True,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
            weight=w_ext,
            band=band,
            form=cfg.form,
            backward_precision=cfg.backward_precision,
        )
        return f_new[:, sl], probe[:, sl]

    solid = 1.0 - w_loc
    probes: list[torch.Tensor] = []
    fx: list[torch.Tensor] = []
    for k in range(steps):
        if ckpt:
            f, probe = _checkpoint(step, f, use_reentrant=False)
        else:
            f, probe = step(f)
        if k == 0 and w_touch is not None:
            w_touch = w_touch + f_ext_first.sum() * 0.0
        probes.append(probe)
        fx.append(obstacle_force(probe, solid)[0])
    return ShardRollout(f, probes, w_loc, fx, geom, plan, w_touch, halo_calls_start, bool(ckpt))


def sharded_drag_loss(
    run: ShardRollout, cfg: SuboffAdConfig, comm: HaloExchange | None
) -> torch.Tensor:
    """Window-mean drag coefficient: local probe forces summed over the ranks (one all-reduce)."""
    fx_loc = torch.stack(run.fx_local).mean()
    fx = fx_loc if comm is None else AllReduceSum.apply(fx_loc, comm)
    r_norm = _MeanNormalization.apply(run.geom.params.r_over_l, run.plan.world_size)
    loss = cfg.drag_coefficient(fx, r_over_l=r_norm)
    return loss if run.w_touch is None else loss + run.w_touch


def sharded_backward(loss: torch.Tensor, run: ShardRollout, comm: HaloExchange | None) -> None:
    """``loss.backward()`` followed by the sum of the per-rank parameter gradients."""
    loss.backward()
    if comm is not None:
        # every rank must have exchanged exactly once per step in each direction plus twice for the
        # weight (forward and backward); a mismatch would have desynchronised the tags
        calls = torch.tensor([comm.calls - run.halo_calls_start], dtype=torch.int64)
        lo, hi = calls.clone(), calls.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        # a checkpointed step exchanges once more: its recomputation pads the slab again
        expected = (3 if run.checkpointed else 2) * len(run.fx_local) + 2
        if int(lo) != expected or int(hi) != expected:
            raise RuntimeError(
                f"halo exchange count {int(lo)}..{int(hi)} differs from the expected {expected}"
            )
        for name in DIFF_PARAM_NAMES:
            p = getattr(run.geom.params, name)
            if p.grad is not None:
                dist.all_reduce(p.grad)


def collect_fx(run: ShardRollout, comm: HaloExchange | None) -> list[float]:
    """Per-step global force ``fx`` (the local contributions summed over the ranks)."""
    vals = torch.tensor([float(v.detach()) for v in run.fx_local], dtype=torch.float64)
    if comm is not None and vals.numel():
        dist.all_reduce(vals)
    return vals.tolist()


# --------------------------------------------------------------------------- #
# one rank
# --------------------------------------------------------------------------- #
def free_port() -> int:
    """A free TCP port on the loopback interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _barrier(comm: HaloExchange | None) -> None:
    if comm is not None:
        dist.barrier()


def _max_over_ranks(value: float, comm: HaloExchange | None) -> float:
    if comm is None:
        return float(value)
    t = torch.tensor([value], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t[0])


def run_rank(
    cfg: SuboffAdConfig,
    rank: int,
    world_size: int,
    *,
    steps: int | None = None,
    fwd_steps: int = 0,
    threads: int = 0,
    fd_params: tuple[str, ...] = (),
    fd_rel: float | str = 1e-2,
    sdf_dtype: str | None = None,
    master_addr: str = "127.0.0.1",
    master_port: int | None = None,
) -> dict[str, Any]:
    """Run one rank of the sharded rollout and return its result record.

    Phases: (1) *fwd_steps* graph-free steps (throughput of the sharded forward), (2) the AD step —
    *steps* steps with graph, the drag loss, ``backward()`` and the gradient sum —, (3) optional
    central differences of the loss w.r.t. *fd_params* at relative step *fd_rel*.
    """
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} is outside the world of size {world_size}")
    if cfg.solver != "gemm":
        # fail before the process group is created, otherwise the other ranks would block
        raise ValueError(
            f"the sharded rollout supports only solver='gemm'; got solver={cfg.solver!r}"
        )
    steps, fwd_steps, fd_params, fd_rel_values = _validate_runtime_request(
        steps, fwd_steps, fd_params, fd_rel
    )
    if threads:
        torch.set_num_threads(int(threads))
    env_names = ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    env_values = {name: os.environ.get(name) for name in env_names}
    env_initialized = all(value is not None for value in env_values.values())
    if env_initialized:
        try:
            env_rank = int(env_values["RANK"])
            env_world_size = int(env_values["WORLD_SIZE"])
            env_port = int(env_values["MASTER_PORT"])
        except (TypeError, ValueError) as exc:
            raise ValueError("RANK, WORLD_SIZE and MASTER_PORT must be integers") from exc
        if env_rank < 0 or env_world_size < 1 or not 0 < env_port < 65536:
            raise ValueError("invalid distributed environment rank, world size or port")
        if rank != env_rank or world_size != env_world_size:
            raise ValueError(
                f"rank/world_size arguments {(rank, world_size)} disagree with "
                f"environment {(env_rank, env_world_size)}"
            )
        if not env_values["MASTER_ADDR"]:
            raise ValueError("MASTER_ADDR must not be empty")
        rank, world_size = env_rank, env_world_size
        master_addr = env_values["MASTER_ADDR"]
        master_port = env_port
    plan = plan_shards(cfg.grid.nz, world_size)[rank]
    comm: HaloExchange | None = None
    pg_initialized = False
    if world_size > 1 or env_initialized:
        port = master_port or free_port()
        dist.init_process_group(
            "gloo", rank=rank, world_size=world_size, init_method=f"tcp://{master_addr}:{port}"
        )
        pg_initialized = True
        if world_size > 1:
            comm = HaloExchange(plan)
    out: dict[str, Any] = {
        "rank": rank,
        "world_size": world_size,
        "L": float(cfg.L),
        "grid": [int(cfg.grid.nz), int(cfg.grid.ny), int(cfg.grid.nx)],
        "z0": plan.z0,
        "nzl": plan.nzl,
        "dtype": cfg.dtype,
        "solver": cfg.solver,
        "form": cfg.form,
        "checkpoint": bool(cfg.checkpoint),
        "init": cfg.init,
        "steps": int(cfg.n_steps if steps is None else steps),
        "threads": int(torch.get_num_threads()),
        "sdf_dtype": sdf_dtype or cfg.dtype,
    }
    try:
        cells = float(cfg.grid.nz * cfg.grid.ny * cfg.grid.nx)
        if fwd_steps > 0:
            with torch.no_grad():
                _barrier(comm)
                t0 = time.perf_counter()
                run_f = sharded_rollout(cfg, plan, comm, n_steps=fwd_steps, checkpoint=False)
                t_f = _max_over_ranks(time.perf_counter() - t0, comm)
            out["fwd_steps"] = int(fwd_steps)
            out["fwd_s"] = t_f
            out["fwd_step_s"] = t_f / fwd_steps
            out["fwd_mlups"] = cells * fwd_steps / t_f / 1e6
            out["fwd_halo_s"] = comm.halo_s if comm else 0.0
            del run_f
        _barrier(comm)
        halo0 = comm.halo_s if comm else 0.0
        t0 = time.perf_counter()
        run = sharded_rollout(cfg, plan, comm, n_steps=steps, sdf_dtype=sdf_dtype)
        loss = sharded_drag_loss(run, cfg, comm)
        out["ad_fwd_s"] = _max_over_ranks(time.perf_counter() - t0, comm)
        t1 = time.perf_counter()
        sharded_backward(loss, run, comm)
        out["ad_bwd_s"] = _max_over_ranks(time.perf_counter() - t1, comm)
        out["ad_s"] = out["ad_fwd_s"] + out["ad_bwd_s"]
        out["halo_s"] = (comm.halo_s - halo0) if comm else 0.0
        out["halo_bytes"] = (comm.halo_bytes) if comm else 0
        out["halo_calls"] = (comm.calls) if comm else 0
        out["loss"] = float(loss.detach())
        out["fx"] = collect_fx(run, comm)
        grads = {}
        for name in DIFF_PARAM_NAMES:
            g = getattr(run.geom.params, name).grad
            grads[name] = None if g is None else float(g)
        out["grads"] = grads
        if fd_params:
            fd: dict[str, dict[str, Any]] = {}
            base = {n: float(getattr(run.geom.params, n)) for n in DIFF_PARAM_NAMES}
            cfg_fields = {f.name: getattr(cfg, f.name) for f in fields(cfg)}
            for rel_step in fd_rel_values:
                for name in fd_params:
                    vals = []
                    for sgn in (+1.0, -1.0):
                        mults = dict(base)
                        mults[name] = base[name] * (1.0 + sgn * rel_step)
                        cfg_fd = SuboffAdConfig(**{**cfg_fields, "mults": mults})
                        with torch.no_grad():
                            r = sharded_rollout(
                                cfg_fd,
                                plan,
                                comm,
                                n_steps=steps,
                                checkpoint=False,
                                sdf_dtype=sdf_dtype,
                            )
                            # the loss normalisation stays that of the unperturbed config (the AD
                            # gradient is taken with cfg.mults empty, i.e. with a fixed Cd denominator)
                            vals.append(float(sharded_drag_loss(r, cfg, comm)))
                    h = base[name] * rel_step
                    g_fd = (vals[0] - vals[1]) / (2.0 * h)
                    g_ad = grads[name]
                    fd.setdefault(name, {})[f"{rel_step:g}"] = {
                        "rel_step": rel_step,
                        "loss_plus": vals[0],
                        "loss_minus": vals[1],
                        "g_fd": g_fd,
                        "g_ad": g_ad,
                        "rel_err": None
                        if g_ad is None
                        else abs(g_fd - g_ad) / max(abs(g_ad), 1e-300),
                    }
            out["fd"] = fd
        out["peak_rss_mb"] = _peak_rss_mb()
    finally:
        if pg_initialized:
            dist.destroy_process_group()
    return out


# --------------------------------------------------------------------------- #
# launchers
# --------------------------------------------------------------------------- #
def merge_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the per-rank records: worst-rank wall clocks, halo share, RSS and MLUPS spread."""
    merged = dict(results[0])
    merged["ranks"] = results
    for key in ("fwd_s", "ad_fwd_s", "ad_bwd_s", "ad_s", "halo_s"):
        if key in merged:
            merged[key] = max(float(r.get(key, 0.0)) for r in results)
    if merged.get("ad_s", 0.0) > 0.0:
        merged["halo_fraction"] = merged["halo_s"] / merged["ad_s"]
    if any("peak_rss_mb" in r for r in results):
        rss = [float(r.get("peak_rss_mb", 0.0)) for r in results]
        merged["peak_rss_mb_max"] = max(rss)
        merged["peak_rss_mb_min"] = min(rss)
    if "fwd_s" in merged and merged["fwd_s"] > 0.0:
        g = merged["grid"]
        merged["fwd_mlups"] = (
            float(g[0] * g[1] * g[2]) * merged["fwd_steps"] / merged["fwd_s"] / 1e6
        )
    return merged


def _spawn_worker(rank: int, world_size: int, cfg_dict: dict, opts: dict, out_dir: str) -> None:
    cfg = SuboffAdConfig(**cfg_dict)
    res = run_rank(
        cfg,
        rank,
        world_size,
        steps=opts.get("steps"),
        fwd_steps=opts.get("fwd_steps", 0),
        threads=opts.get("threads", 2),
        fd_params=tuple(opts.get("fd_params", ())),
        fd_rel=opts.get("fd_rel", 1e-2),
        sdf_dtype=opts.get("sdf_dtype"),
        master_port=opts.get("port"),
    )
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as fh:
        json.dump(res, fh)


def _clear_rank_outputs(out_dir: str, world_size: int) -> None:
    """Remove only this launcher's rank records so a failed run cannot reuse stale results."""
    for rank in range(world_size):
        Path(out_dir, f"rank{rank}.json").unlink(missing_ok=True)


def spawn_sharded(
    cfg_dict: dict[str, Any], world_size: int, out_dir: str, **opts: Any
) -> dict[str, Any]:
    """Run *world_size* ranks with ``torch.multiprocessing.spawn`` and return the merged record."""
    if world_size < 1:
        raise ValueError("world_size must be positive")
    opts = dict(opts)
    checked_steps, checked_fwd_steps, checked_fd_params, _ = _validate_runtime_request(
        opts.get("steps"),
        opts.get("fwd_steps", 0),
        opts.get("fd_params", ()),
        opts.get("fd_rel", 1e-2),
    )
    if "steps" in opts:
        opts["steps"] = checked_steps
    opts["fwd_steps"] = checked_fwd_steps
    opts["fd_params"] = checked_fd_params
    os.makedirs(out_dir, exist_ok=True)
    _clear_rank_outputs(out_dir, world_size)
    if world_size == 1:
        _spawn_worker(0, 1, cfg_dict, opts, out_dir)
    else:
        opts["port"] = opts.get("port") or free_port()
        mp.spawn(
            _spawn_worker, args=(world_size, cfg_dict, opts, out_dir), nprocs=world_size, join=True
        )
    results = []
    missing = []
    for r in range(world_size):
        path = os.path.join(out_dir, f"rank{r}.json")
        if not os.path.exists(path):
            missing.append(r)
            continue
        with open(path) as fh:
            results.append(json.load(fh))
    if missing:
        raise RuntimeError(f"ranks {missing} did not produce a result record")
    return merge_results(results)


def _validate_launcher_extra_args(extra_args: tuple[str, ...]) -> None:
    """Reject invalid runtime overrides before ``launch_sharded`` starts child processes."""
    flags = ("--steps", "--fwd-steps", "--fd", "--fd-rel")
    values: dict[str, str] = {}
    index = 0
    while index < len(extra_args):
        token = extra_args[index]
        if token in flags:
            if index + 1 >= len(extra_args):
                raise ValueError(f"{token} requires a value")
            values[token] = extra_args[index + 1]
            index += 2
            continue
        matched = next((flag for flag in flags if token.startswith(flag + "=")), None)
        if matched is not None:
            values[matched] = token.split("=", 1)[1]
        index += 1
    if "--steps" in values:
        try:
            steps = int(values["--steps"])
        except ValueError as exc:
            raise ValueError("steps must be an integer >= 1") from exc
        _validate_integer("steps", steps, minimum=1)
    if "--fwd-steps" in values:
        try:
            fwd_steps = int(values["--fwd-steps"])
        except ValueError as exc:
            raise ValueError("fwd_steps must be an integer >= 0") from exc
        _validate_integer("fwd_steps", fwd_steps, minimum=0)
    if "--fd" in values:
        _validate_fd_params(tuple(value for value in values["--fd"].split(",") if value))
    if "--fd-rel" in values:
        _validate_fd_rel(values["--fd-rel"])


def launch_sharded(
    cfg_dict: dict[str, Any],
    world_size: int,
    out_dir: str,
    *,
    threads: int,
    bind: str = "none",
    port: int | None = None,
    extra_args: tuple[str, ...] = (),
    sdf_dtype: str | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """One operating-system process per rank (optionally ``numactl``-bound).

    For the measurements on a NUMA machine: every rank is a fresh interpreter whose memory policy and
    CPU affinity are that of one domain, with the thread count fixed per process.  ``bind="numa"``
    puts rank *r* on NUMA domain *r*; ``bind="numa4"`` puts every rank on the first four domains
    with memory interleaved across them (the single-process baseline of a four-domain machine);
    ``bind="none"`` leaves the placement to the operating system.
    """
    if world_size < 1:
        raise ValueError("world_size must be positive")
    _validate_launcher_extra_args(extra_args)
    os.makedirs(out_dir, exist_ok=True)
    _clear_rank_outputs(out_dir, world_size)
    port = port or free_port()
    procs = []
    use_numactl = bind in ("numa", "numa4") and shutil.which("numactl") is not None
    for r in range(world_size):
        cmd: list[str] = []
        if use_numactl:
            if bind == "numa":
                cmd += ["numactl", f"--cpunodebind={r}", f"--membind={r}"]
            else:  # "numa4": CPUs of the first four domains, memory interleaved across them (a
                # one-process baseline whose threads would otherwise all allocate on the first one)
                cmd += ["numactl", "--cpunodebind=0-3", "--interleave=0-3"]
        cmd += [sys.executable, "-m", "tensorlbm.suboff_ad_shard", *_cli_args(cfg_dict)]
        cmd += [
            "--rank",
            str(r),
            "--world-size",
            str(world_size),
            "--master-port",
            str(port),
            "--out-dir",
            out_dir,
            "--threads",
            str(threads),
            *extra_args,
        ]
        if sdf_dtype:
            cmd += ["--sdf-dtype", sdf_dtype]
        env = os.environ.copy()
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(threads)
        # the ranks import the package this module was loaded from, whatever the working directory
        pkg_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env["PYTHONPATH"] = os.pathsep.join(x for x in (pkg_parent, env.get("PYTHONPATH", "")) if x)
        procs.append(subprocess.Popen(cmd, env=env))
    deadline = None if timeout_s is None else time.time() + float(timeout_s)
    aborted = ""
    while True:
        codes = [p.poll() for p in procs]
        if all(c is not None for c in codes):
            break
        if deadline is not None and time.time() > deadline:
            aborted = "timeout after %ss" % timeout_s
        elif any(c not in (None, 0) for c in codes):
            aborted = "a rank exited with a non-zero status; the others would wait for it"
        if aborted:  # never leave ranks behind: they hold memory and gloo connections
            time.sleep(1.0)
            for p in procs:
                if p.poll() is None:
                    p.kill()
            for p in procs:
                p.wait()
            break
        time.sleep(0.5)
    rcs = [p.returncode for p in procs]
    failed = [rank for rank, rc in enumerate(rcs) if rc != 0]
    if aborted or failed:
        detail = aborted or f"ranks {failed} exited with a non-zero status"
        raise RuntimeError(f"sharded launch failed: {detail}; return codes {rcs}")
    results = []
    missing = []
    for r in range(world_size):
        path = os.path.join(out_dir, f"rank{r}.json")
        if not os.path.exists(path):
            missing.append(r)
            continue
        with open(path) as fh:
            results.append(json.load(fh))
    if missing:
        raise RuntimeError(f"ranks {missing} did not produce a result record; return codes {rcs}")
    merged = merge_results(results)
    merged["return_codes"] = rcs
    merged["numactl"] = use_numactl
    merged["bind"] = bind
    return merged


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def _cli_args(cfg_dict: dict[str, Any]) -> list[str]:
    args = ["--L", str(cfg_dict.get("L", 60.0))]
    for key in ("dtype", "form", "init", "solver", "backward_precision"):
        if key in cfg_dict:
            args += [f"--{key.replace('_', '-')}", str(cfg_dict[key])]
    if not cfg_dict.get("checkpoint", True):
        args.append("--no-checkpoint")
    if cfg_dict.get("mults"):
        args += ["--mults", json.dumps(cfg_dict["mults"])]
    return args


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=None, help="steps of the AD window")
    ap.add_argument(
        "--fwd-steps", type=int, default=0, help="graph-free steps timed before the AD step"
    )
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--form", default="split", choices=["split", "packed"])
    ap.add_argument("--init", default="rest", choices=["rest", "uniform"])
    ap.add_argument("--solver", default="gemm", choices=["gemm", "eager"])
    ap.add_argument("--backward-precision", default="float64")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--mults", default="", help="JSON object of geometry multipliers")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument(
        "--fd", default="", help="comma-separated parameter names for central differences"
    )
    ap.add_argument(
        "--fd-rel",
        default="1e-2",
        help="relative step(s) of the central differences, comma separated",
    )
    ap.add_argument(
        "--sdf-dtype",
        default="",
        help="precision of the SDF -> weight map (default: the state dtype)",
    )
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=-1, help="this process' rank (default: launch all)")
    ap.add_argument("--master-port", type=int, default=0)
    ap.add_argument("--out-dir", default="ad_shard_out")
    ap.add_argument("--bind", default="none", choices=["none", "numa"])
    args = ap.parse_args(argv)

    cfg_dict: dict[str, Any] = {
        "L": args.L,
        "n_steps": args.steps if args.steps is not None else 4,
        "device": "cpu",
        "dtype": args.dtype,
        "form": args.form,
        "init": args.init,
        "solver": args.solver,
        "backward_precision": args.backward_precision,
        "checkpoint": not args.no_checkpoint,
        "mults": json.loads(args.mults) if args.mults else {},
    }
    os.makedirs(args.out_dir, exist_ok=True)
    # A failed CLI rerun must not leave a previous summary that downstream readers could trust.
    Path(args.out_dir, "summary.json").unlink(missing_ok=True)
    fd = tuple(x for x in args.fd.split(",") if x)
    if args.rank < 0:
        if args.world_size == 1:
            merged = spawn_sharded(
                cfg_dict,
                1,
                args.out_dir,
                steps=args.steps,
                fwd_steps=args.fwd_steps,
                threads=args.threads or 0,
                fd_params=fd,
                fd_rel=args.fd_rel,
                sdf_dtype=args.sdf_dtype or None,
            )
        else:
            merged = launch_sharded(
                cfg_dict,
                args.world_size,
                args.out_dir,
                threads=args.threads,
                bind=args.bind,
                port=args.master_port or None,
                extra_args=(
                    "--steps",
                    str(cfg_dict["n_steps"]),
                    "--fwd-steps",
                    str(args.fwd_steps),
                    "--fd",
                    args.fd,
                    "--fd-rel",
                    str(args.fd_rel),
                ),
                sdf_dtype=args.sdf_dtype or None,
            )
    else:
        cfg = SuboffAdConfig(**cfg_dict)
        res = run_rank(
            cfg,
            args.rank,
            args.world_size,
            steps=args.steps,
            fwd_steps=args.fwd_steps,
            threads=args.threads,
            fd_params=fd,
            fd_rel=args.fd_rel,
            sdf_dtype=args.sdf_dtype or None,
            master_port=args.master_port or None,
        )
        with open(os.path.join(args.out_dir, f"rank{args.rank}.json"), "w") as fh:
            json.dump(res, fh)
        merged = res
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(merged, fh, indent=1)
    print(json.dumps({k: v for k, v in merged.items() if k != "ranks"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
