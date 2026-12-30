"""Optimized checkpointed gradient with in-memory checkpoints.

This module provides an optimized version of ``checkpointed_gradient`` that
keeps segment checkpoints in memory instead of serializing them to disk.  The
segment interiors are regenerated deterministically during the reverse sweep.
"""

from __future__ import annotations

import time
from typing import Callable

import torch

from tensorlbm.diff3d import (
    GradResult,
    _leaf,
    checkpoint_disk_plan_shape,
    constants,
    kinetic_energy,
    memory_model_bytes_shape,
    step3d,
)

__all__ = ["checkpointed_gradient_mem", "memory_model_bytes_mem_shape"]


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def memory_model_bytes_mem_shape(
    shape, steps: int, segment: int = 1, dtype=torch.float64, q: int = 19
) -> int:
    """Conservative peak-memory model for the in-memory checkpoint variant.

    Unlike disk checkpoints, RAM checkpoints remain resident, so the model
    grows with ``ceil(steps / segment)``.  The exact checkpoint payload is
    added to the shape-aware reverse-workspace envelope used by the disk
    variant.  The result is intentionally conservative rather than a claim of
    exact allocator behaviour.
    """
    steps = _positive_int(steps, "steps")
    segment = _positive_int(segment, "segment")
    plan = checkpoint_disk_plan_shape(shape, steps, segment, dtype=dtype, q=q)
    workspace = memory_model_bytes_shape(shape, segment, dtype=dtype, q=q)
    return int(workspace + plan["payload_bytes"])


def checkpointed_gradient_mem(
    f0,
    tau,
    steps,
    loss_fn: Callable = kinetic_energy,
    segment: int = 1,
    dtype=torch.float64,
    device=None,
    want_grad_f0: bool = True,
) -> GradResult:
    """Reverse-mode gradient through ``steps`` D3Q19 steps with RAM checkpoints.

    Peak population-state storage is ``O(steps / segment + segment)``: only
    segment-boundary states are retained, and each segment interior is
    regenerated during the reverse sweep.  ``bytes_model`` uses the actual
    population shape and includes the resident checkpoint payload.
    """
    steps = _positive_int(steps, "steps")
    segment = _positive_int(segment, "segment")
    device = device if device is not None else f0.device
    dtype = dtype if dtype is not None else f0.dtype
    c, w = constants(device=device, dtype=dtype)
    f0 = f0.to(dtype=dtype, device=device)
    shape = tuple(f0.shape)
    plan = checkpoint_disk_plan_shape(shape, steps, segment, dtype=dtype)
    n = int(shape[-1])
    model_bytes = memory_model_bytes_mem_shape(shape, steps, segment, dtype=dtype)

    t_start = time.perf_counter()

    # ---- forward sweep: retain segment-boundary states only ----------------
    f = f0.detach().clone()
    bounds: list[int] = []
    checkpoint_states: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for n_step in range(steps):
            if n_step % segment == 0:
                bounds.append(n_step)
                checkpoint_states[n_step] = f.detach().clone()
            f = step3d(f, tau, c, w)
    f_T = f

    # ---- terminal seed: one shallow graph on the final state ---------------
    f_leaf = f_T.detach().clone().requires_grad_(True)
    value = loss_fn(f_leaf)
    if value.dim() != 0:
        raise ValueError("loss_fn must return a scalar")
    lam = torch.autograd.grad(value, f_leaf)[0].detach()

    grad_tau = torch.zeros((), dtype=dtype, device=device)
    grad_f0 = None
    n_fwd = steps

    # ---- reverse sweep: recompute one segment at a time --------------------
    for b in reversed(bounds):
        ck = checkpoint_states.pop(b)
        e = min(b + segment, steps)
        seg_states = [ck]
        with torch.no_grad():
            cur = ck
            for _k in range(e - 1 - b):
                cur = step3d(cur, tau, c, w)
                seg_states.append(cur)
        n_fwd += e - 1 - b

        # ``lam`` is the adjoint at state ``e``.  Walk every transition in
        # this segment exactly once, including the transition out of state 0.
        for k in range(e - 1 - b, -1, -1):
            f_n = seg_states[k].detach().clone().requires_grad_(True)
            tau_leaf = _leaf(tau, dtype, device)
            f_next = step3d(f_n, tau_leaf, c, w)
            g_f, g_tau = torch.autograd.grad(
                f_next, (f_n, tau_leaf), grad_outputs=lam
            )
            grad_tau = grad_tau + g_tau.detach()
            lam = g_f.detach()
        if b == 0 and want_grad_f0:
            grad_f0 = lam.detach().clone()

        seg_states.clear()
        del ck, cur

    seconds = time.perf_counter() - t_start
    result = GradResult(
        value=float(value),
        grad={"tau": float(grad_tau)},
        steps=steps,
        segment=segment,
        seconds=seconds,
        dtype=str(dtype).replace("torch.", ""),
        grid=n,
        checkpoints=len(bounds),
        mode="mem",
        n_forward_steps=n_fwd,
        bytes_model=float(model_bytes),
    )
    if grad_f0 is not None:
        result.extra["grad_f0_norm"] = float(grad_f0.norm())
    result.extra.update(
        {
            "checkpoint_state_shape": list(shape),
            "checkpoint_state_bytes": int(plan["state_bytes"]),
            "checkpoint_payload_bytes": int(plan["payload_bytes"]),
            "checkpoint_cache_states": len(bounds),
            "segment_cache_states_max": segment,
            "logical_peak_population_states": len(bounds) + segment,
        }
    )
    return result
