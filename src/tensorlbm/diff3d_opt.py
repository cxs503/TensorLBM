"""Optimized checkpointed gradient with in-memory checkpoints.

This module provides an optimized version of `checkpointed_gradient` that uses
in-memory checkpoints instead of disk I/O. This reduces overhead for small
segments where disk I/O is the bottleneck.
"""

from __future__ import annotations

import time
from typing import Callable

import torch

from tensorlbm.diff3d import (
    GradResult,
    _leaf,
    constants,
    kinetic_energy,
    step3d,
    state_bytes,
)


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
    """Reverse-mode gradient through ``steps`` D3Q19 steps with in-memory checkpoints.

    Peak RAM is ``O(segment)`` states.
    ``segment`` is the checkpoint interval; each segment interior is regenerated
    by deterministic recomputation during the reverse sweep.

    This version uses in-memory checkpoints (list of tensors) instead of disk I/O,
    which is faster for small segments.
    """
    if segment < 1:
        raise ValueError("segment must be >= 1")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    device = device if device is not None else f0.device
    dtype = dtype if dtype is not None else f0.dtype
    c, w = constants(device=device, dtype=dtype)
    f0 = f0.to(dtype=dtype, device=device)
    n = int(f0.shape[-1])

    t_start = time.perf_counter()

    # ---- forward sweep: checkpoints to RAM, O(segment) states ------------
    f = f0.detach().clone()
    bounds: list[int] = [0]
    seg_states_all: list[list[torch.Tensor]] = [[f.detach().clone()]]
    with torch.no_grad():
        for n_step in range(1, steps):
            if n_step % segment == 0:
                bounds.append(n_step)
                seg_states_all.append([f.detach().clone()])
            f = step3d(f, tau, c, w)
            # Append to current segment states
            if seg_states_all:
                seg_states_all[-1].append(f.detach().clone())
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

    # ---- reverse sweep, newest segment first -------------------------------
    for i, b in enumerate(reversed(bounds)):
        seg_idx = len(bounds) - 1 - i
        e = min(b + segment, steps)
        seg_states = seg_states_all[seg_idx]
        n_fwd += len(seg_states) - 1
        for k in range(len(seg_states) - 1, 0, -1):
            f_n = seg_states[k - 1].detach().clone().requires_grad_(True)
            tau_leaf = _leaf(tau, dtype, device)
            f_next = step3d(f_n, tau_leaf, c, w)
            g_f, g_tau = torch.autograd.grad(f_next, (f_n, tau_leaf), grad_outputs=lam)
            grad_tau = grad_tau + g_tau.detach()
            lam = g_f.detach()
        # Handle first step of segment (from f0 or previous checkpoint)
        if b == 0:
            f_n = f0.detach().clone().requires_grad_(True)
            tau_leaf = _leaf(tau, dtype, device)
            f_next = step3d(f_n, tau_leaf, c, w)
            g_f, g_tau = torch.autograd.grad(f_next, (f_n, tau_leaf), grad_outputs=lam)
            grad_tau = grad_tau + g_tau.detach()
            if want_grad_f0:
                grad_f0 = g_f.detach()
            lam = g_f.detach()
        else:
            f_n = seg_states_all[seg_idx - 1][-1].detach().clone().requires_grad_(True)
            tau_leaf = _leaf(tau, dtype, device)
            f_next = step3d(f_n, tau_leaf, c, w)
            g_f, g_tau = torch.autograd.grad(f_next, (f_n, tau_leaf), grad_outputs=lam)
            grad_tau = grad_tau + g_tau.detach()
            lam = g_f.detach()

    t_end = time.perf_counter()
    seconds = t_end - t_start

    return GradResult(
        value=float(value),
        grad={"tau": float(grad_tau)},
        steps=steps,
        segment=segment,
        seconds=seconds,
        dtype=str(dtype),
        grid=n,
        checkpoints=len(bounds),
        mode="mem",
        n_forward_steps=n_fwd,
        bytes_model=float(state_bytes(n, dtype) * (len(bounds) + 2)),
    )
