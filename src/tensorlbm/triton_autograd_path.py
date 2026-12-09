"""Differentiable D3Q19 step with Triton kernels, in the production phase order.

:func:`tensorlbm.autograd_path.differentiable_step` is the eager chain the
SUBOFF production runs record: collide (NoDynamics in the solid) -> stream ->
boundary closures -> bounce-back.  Every operator in it is an audited torch
primitive, so autograd differentiates it exactly; the price is the eager
graph, which materialises ~19 gathers per streaming step and a dozen
elementwise nodes per collision in DRAM.

:mod:`tensorlbm.triton_fused_diff` pairs the fused *periodic*
stream-then-collide kernel with an adjoint kernel, but it knows nothing of
walls, inlet, outlet or the solid.  This module closes that gap by putting
the two heavy operators of the *production* chain on Triton kernels and
leaving everything else eager:

* **collision** -- the audited ``triton_fused._collide_only_kernel`` forward,
  a new ``_collide_adjoint_kernel`` backward (the collision half of the
  fused adjoint of :mod:`tensorlbm.triton_fused_diff`, same derivation);
* **streaming** -- the audited ``triton_fused._stream_pull_kernel`` forward;
  its adjoint is the *same kernel launched with the lattice velocities
  negated*, because streaming is a permutation and the adjoint of a
  permutation is its inverse;
* **the rest** -- the solid blend, the boundary closures
  (:func:`tensorlbm.autograd_path.apply_boundaries`: free-slip / freestream
  walls, per-face overrides, equilibrium / Zou-He inlet, copy / convective
  outlet) and the bounce-back blend are the eager operators of the eager
  step.  They touch boundary planes and one weight field per step and carry
  their exact autograd adjoints, so no closure had to be differentiated by
  hand and the hard mask and the soft solid
  (:class:`tensorlbm.soft_geometry.SoftGeometry` and its sampled / functional
  relatives) are both supported.

Collision adjoint
-----------------
With ``k = 1/tau``, ``g_q = f_q - k (f_q - f^eq_q)`` and ``G[p, q] = c_p . c_q``
the lattice Gram matrix, the adjoint reads

.. math::

    \\bar f_p = (1-k)\\,\\bar g_p + k\\Big(S_0 - S_2 + \\sum_q G[p, q]\\,h_q
        - 3\\,(c_p\\!\\cdot\\!u)\\,S_t + 3\\,u^2 S_t\\Big),

.. math::

    h_q = \\bar g_q w_q (3 + 9 c_q\\!\\cdot\\!u), \\quad
    S_0 = \\sum_q \\bar g_q w_q A_q, \\quad
    S_2 = \\sum_q h_q (c_q\\!\\cdot\\!u), \\quad
    S_t = \\sum_q \\bar g_q w_q,

and ``dL/dtau = tau^-2 sum_i sum_q gbar_q(i) (f_q(i) - f^eq_q(i))``.  The Gram
contraction is a 19x19 matrix product per cell block (``tl.dot`` in IEEE
precision); per-program partials of the tau term are reduced with ``torch.sum``,
so ``dL/dtau`` is bitwise reproducible for a fixed grid and block.

Scope
-----
D3Q19, BGK, fp32, same grid/block conventions as :mod:`tensorlbm.triton_fused`
(square tile per program, one ``z`` slice per program).  ``TRITON_INTERPRET=1``
runs the very same kernel source through Triton's NumPy interpreter on CPU;
``tests/test_triton_autograd_path.py`` compares the step with the eager step
forward, adjoint and against finite differences there.

Public API
----------
:func:`triton_differentiable_step`, :func:`triton_rollout`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    apply_boundaries,
)
from .d3q19 import OPPOSITE
from .soft_geometry import SoftGeometry
from .triton_fused import _Q_PAD, _collide_only_kernel, _stream_pull_kernel, make_lattice_tensors
from .triton_fused_diff import DEFAULT_BLOCK, _gram_matrix, _grid, interpreter_mode, is_available

__all__ = [
    "triton_differentiable_step",
    "triton_rollout",
    "DEFAULT_BLOCK",
    "interpreter_mode",
    "is_available",
]


# ---------------------------------------------------------------------------
# Backward kernel: adjoint of the BGK collision
# ---------------------------------------------------------------------------


@triton.jit
def _collide_adjoint_kernel(
    f_ptr,
    gout_ptr,
    df_ptr,
    dtau_part_ptr,
    cxf_ptr,
    cyf_ptr,
    czf_ptr,
    w_ptr,
    gram_ptr,
    tau_inv,
    nz,
    ny,
    nx,
    stride_q,
    stride_z,
    stride_y,
    stride_x,
    npy,
    npx,
    Q_PAD: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    """Reverse-mode adjoint of ``_collide_only_kernel`` (read/write at the own cell)."""
    pid_y = tl.program_id(0)
    pid_x = tl.program_id(1)
    pid_z = tl.program_id(2)
    pid = pid_z * npy * npx + pid_y * npx + pid_x

    offs_y = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)
    offs_x = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    offs_q = tl.arange(0, Q_PAD)

    mask_q = offs_q < 19
    spatial_mask = (offs_y < ny)[:, None] & (offs_x < nx)[None, :]
    rw_mask = mask_q[:, None, None] & spatial_mask[None, :, :]

    base = (
        pid_z.to(tl.int64) * stride_z
        + offs_y.to(tl.int64)[:, None] * stride_y
        + offs_x.to(tl.int64)[None, :] * stride_x
    )
    offs = offs_q.to(tl.int64)[:, None, None] * stride_q + base[None, :, :]

    # --- 1. replay the collision input's macroscopic state
    f = tl.load(f_ptr + offs, mask=rw_mask, other=0.0)
    cx_b = tl.load(cxf_ptr + offs_q, mask=mask_q, other=0.0)[:, None, None]
    cy_b = tl.load(cyf_ptr + offs_q, mask=mask_q, other=0.0)[:, None, None]
    cz_b = tl.load(czf_ptr + offs_q, mask=mask_q, other=0.0)[:, None, None]
    w_b = tl.load(w_ptr + offs_q, mask=mask_q, other=0.0)[:, None, None]

    rho = tl.sum(f, axis=0)
    rho_safe = tl.where(rho > 1e-12, rho, 1e-12)
    ux = tl.sum(cx_b * f, axis=0) / rho_safe
    uy = tl.sum(cy_b * f, axis=0) / rho_safe
    uz = tl.sum(cz_b * f, axis=0) / rho_safe
    usq = ux * ux + uy * uy + uz * uz
    cu = cx_b * ux[None, :, :] + cy_b * uy[None, :, :] + cz_b * uz[None, :, :]
    a_q = 1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq[None, :, :]
    feq = rho_safe[None, :, :] * w_b * a_q

    # --- 2. collision adjoint (d feq_q / d f_p = w_q A_q + w_q (3+9cu_q)
    #     (G[p,q] - cu_q) - 3 w_q (cu_p - u^2); G is the lattice Gram matrix,
    #     NOT cu_p -- contracted with h in IEEE precision)
    g = tl.load(gout_ptr + offs, mask=rw_mask, other=0.0)
    w_a = w_b * a_q
    h = g * w_b * (3.0 + 9.0 * cu)
    s0 = tl.sum(g * w_a, axis=0)
    s2 = tl.sum(h * cu, axis=0)
    s_t = tl.sum(g * w_b, axis=0)
    gram = tl.load(gram_ptr + offs_q[:, None] * Q_PAD + offs_q[None, :])
    h2 = tl.reshape(h, (Q_PAD, BLOCK_Y * BLOCK_X))
    gram_h = tl.reshape(tl.dot(gram, h2, input_precision="ieee"), (Q_PAD, BLOCK_Y, BLOCK_X))
    dfeq = (
        s0[None, :, :]
        - s2[None, :, :]
        + gram_h
        - 3.0 * cu * s_t[None, :, :]
        + 3.0 * usq[None, :, :] * s_t[None, :, :]
    )
    df = (1.0 - tau_inv) * g + tau_inv * dfeq
    tl.store(df_ptr + offs, df, mask=rw_mask)

    # --- 3. tau adjoint partial sum (one slot per program, no atomics)
    part = tl.sum(tl.sum(g * (f - feq), axis=0))
    tl.store(dtau_part_ptr + pid, part)


# ---------------------------------------------------------------------------
# Autograd wiring
# ---------------------------------------------------------------------------

_NEGATED_LATTICE_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _negated_lattice(device: str) -> dict[str, torch.Tensor]:
    """Lattice velocities with the sign flipped (the inverse stream shift)."""
    if device not in _NEGATED_LATTICE_CACHE:
        lat = make_lattice_tensors(device)
        _NEGATED_LATTICE_CACHE[device] = {name: -lat[name] for name in ("cxi", "cyi", "czi")}
    return _NEGATED_LATTICE_CACHE[device]


def _launch_stream(
    source: torch.Tensor, out: torch.Tensor, lattice: dict[str, torch.Tensor], block: int
) -> None:
    _Q, nz, ny, nx = source.shape
    _stream_pull_kernel[_grid(ny, nx, nz, block)](
        source,
        out,
        lattice["cxi"],
        lattice["cyi"],
        lattice["czi"],
        nz,
        ny,
        nx,
        source.stride(0),
        source.stride(1),
        source.stride(2),
        source.stride(3),
        Q_PAD=_Q_PAD,
        BLOCK_X=block,
        BLOCK_Y=block,
    )


class _TritonStream(torch.autograd.Function):
    """Periodic pull-streaming; the backward is the same kernel with ``-c``."""

    @staticmethod
    def forward(ctx, f: torch.Tensor, block: int) -> torch.Tensor:
        out = torch.empty_like(f)
        _launch_stream(f, out, make_lattice_tensors(str(f.device)), block)
        ctx.block = block
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad_out.contiguous()
        df = torch.empty_like(grad)
        _launch_stream(grad, df, _negated_lattice(str(grad.device)), ctx.block)
        return df, None


def _launch_collide(f: torch.Tensor, out: torch.Tensor, tau: float, block: int) -> None:
    lat = make_lattice_tensors(str(f.device))
    _Q, nz, ny, nx = f.shape
    _collide_only_kernel[_grid(ny, nx, nz, block)](
        f,
        out,
        lat["cxf"],
        lat["cyf"],
        lat["czf"],
        lat["w"],
        1.0 / tau,
        nz,
        ny,
        nx,
        f.stride(0),
        f.stride(1),
        f.stride(2),
        f.stride(3),
        Q_PAD=_Q_PAD,
        BLOCK_X=block,
        BLOCK_Y=block,
    )


def _launch_collide_adjoint(
    f: torch.Tensor, grad_out: torch.Tensor, tau: float, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``_collide_adjoint_kernel``; return ``(dL/df, dL/dtau)``."""
    _Q, nz, ny, nx = f.shape
    grid = _grid(ny, nx, nz, block)
    nprog = grid[0] * grid[1] * grid[2]
    df = torch.empty_like(f)
    dtau_part = torch.zeros(nprog, dtype=f.dtype, device=f.device)
    lat = make_lattice_tensors(str(f.device))
    _collide_adjoint_kernel[grid](
        f,
        grad_out,
        df,
        dtau_part,
        lat["cxf"],
        lat["cyf"],
        lat["czf"],
        lat["w"],
        _gram_matrix(f.device),
        1.0 / tau,
        nz,
        ny,
        nx,
        f.stride(0),
        f.stride(1),
        f.stride(2),
        f.stride(3),
        grid[0],
        grid[1],
        Q_PAD=_Q_PAD,
        BLOCK_X=block,
        BLOCK_Y=block,
    )
    return df, dtau_part.sum() / (tau * tau)


class _TritonCollide(torch.autograd.Function):
    """BGK collision everywhere; the backward is ``_collide_adjoint_kernel``."""

    @staticmethod
    def forward(ctx, f: torch.Tensor, tau: torch.Tensor, block: int) -> torch.Tensor:
        tau_value = float(tau)
        if not tau_value > 0.5:
            raise ValueError(f"tau must be > 0.5 for the BGK kernel, got {tau_value}")
        if f.dtype != torch.float32:
            raise TypeError(
                "the Triton collision kernel is fp32-only; use "
                "tensorlbm.autograd_path.differentiable_step for fp64 reference runs"
            )
        source = f.contiguous()
        out = torch.empty_like(source)
        _launch_collide(source, out, tau_value, block)
        ctx.save_for_backward(source)
        ctx.tau = tau_value
        ctx.block = block
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        (f,) = ctx.saved_tensors
        df, dtau = _launch_collide_adjoint(f, grad_out.detach().contiguous(), ctx.tau, ctx.block)
        return df, torch.as_tensor(dtau, dtype=f.dtype, device=f.device), None


# ---------------------------------------------------------------------------
# The step and the rollout
# ---------------------------------------------------------------------------


def _tau_tensor(tau: float | torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    tau_t = torch.as_tensor(tau, dtype=f.dtype, device=f.device)
    if tau_t.ndim != 0:
        raise ValueError(f"tau must be a scalar, got shape {tuple(tau_t.shape)}")
    if not tau_t.requires_grad and torch.is_grad_enabled():
        # keep the node: the adjoint kernel computes dL/dtau anyway
        tau_t = tau_t.detach().requires_grad_(True)
    return tau_t


def triton_differentiable_step(
    f: torch.Tensor,
    tau: float | torch.Tensor = 0.9,
    mask: torch.Tensor | None = None,
    *,
    return_probe: bool = False,
    inlet: InletSpec | None = None,
    outlet: OutletSpec | None = None,
    walls: WallSpec | None = None,
    outlet_prev: torch.Tensor | None = None,
    soft: SoftGeometry | None = None,
    block: int = DEFAULT_BLOCK,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``differentiable_step`` with Triton collision and streaming kernels.

    Same composition, phase order included: collide (skipped in the solid)
    -> periodic stream -> walls, inlet, outlet -> full-way bounce-back.  The
    collision and the streaming run as Triton kernels with adjoint kernels;
    the solid blend, the boundary closures and the bounce-back are the eager
    operators of :func:`tensorlbm.autograd_path.differentiable_step`.  The
    arguments mean what they mean there; this function adds ``block`` (the
    square tile side of the kernels) and accepts the sampled / functional
    geometries of :mod:`tensorlbm.soft_geometry` through ``soft``.

    fp32 only (the kernels): finite-difference references run in fp64 on the
    eager step.

    Returns:
        The stepped distribution; with ``return_probe=True`` the pair
        ``(f_new, f_probe)`` of the eager step (probe = post-stream /
        post-boundary / pre-bounce-back, the force sampling point).
    """
    if f.ndim != 4 or f.shape[0] != 19:
        raise ValueError(f"f must have shape (19, nz, ny, nx), got {tuple(f.shape)}")
    tau_t = _tau_tensor(tau, f)
    nz, ny, nx = f.shape[1], f.shape[2], f.shape[3]

    weight = None
    if soft is not None:
        if mask is not None:
            raise ValueError("pass either mask (hard solid) or soft (soft geometry), not both")
        weight = soft.fluid_weight(nz, ny, nx, dtype=f.dtype, device=f.device).unsqueeze(0)

    f = f.contiguous()
    f_col = _TritonCollide.apply(f, tau_t, block)
    if weight is not None:
        f_col = weight * f_col + (1.0 - weight) * f
    elif mask is not None:
        f_col = torch.where(mask.unsqueeze(0), f, f_col)

    probe = apply_boundaries(
        _TritonStream.apply(f_col.contiguous(), block),
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        outlet_prev=f[..., -1:] if outlet_prev is None else outlet_prev,
    )

    if mask is not None:
        f_new = torch.where(mask.unsqueeze(0), probe[OPPOSITE.to(probe.device)], probe)
    elif weight is not None:
        f_new = weight * probe + (1.0 - weight) * probe[OPPOSITE.to(probe.device)]
    else:
        return (probe, probe) if return_probe else probe
    return (f_new, probe) if return_probe else f_new


def triton_rollout(
    f: torch.Tensor,
    n_steps: int,
    tau: float | torch.Tensor = 0.9,
    mask: torch.Tensor | None = None,
    *,
    return_probes: bool = False,
    inlet: InletSpec | None = None,
    outlet: OutletSpec | None = None,
    walls: WallSpec | None = None,
    probe_start: int = 0,
    soft: SoftGeometry | None = None,
    block: int = DEFAULT_BLOCK,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """:func:`triton_differentiable_step` chained *n_steps* times, graph kept.

    The convective outlet recurses on its own previous post-boundary face,
    chained inside the loop exactly as in :func:`tensorlbm.autograd_path.rollout`
    (the first step seeds from the initial state's outlet plane).  No gradient
    checkpointing: the Triton steps save one distribution per step (the
    collision input), so activation memory is already ~one ``(19, nz, ny,
    nx)`` tensor per step plus the eager boundary closures.

    Returns:
        The final distribution; with ``return_probes=True`` the pair
        ``(f_final, probes)`` with the probes of steps ``probe_start .. n_steps - 1``.
    """
    if return_probes and not 0 <= probe_start < n_steps:
        raise ValueError(
            f"probe_start must be in [0, {n_steps}) when return_probes=True, got {probe_start}"
        )
    probes: list[torch.Tensor] | None = [] if return_probes else None
    convective = outlet is not None and outlet.method == "convective"
    outlet_face: torch.Tensor | None = None
    for step in range(n_steps):
        out = triton_differentiable_step(
            f,
            tau,
            mask,
            return_probe=return_probes or convective,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
            outlet_prev=outlet_face,
            soft=soft,
            block=block,
        )
        if return_probes or convective:
            f, probe = out
            if return_probes and step >= probe_start:
                probes.append(probe)
            if convective:
                outlet_face = probe[..., -1:]
        else:
            f = out
    if return_probes:
        return f, probes
    return f
