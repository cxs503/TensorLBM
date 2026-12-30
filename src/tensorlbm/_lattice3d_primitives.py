"""Shared vectorized 3D lattice primitives; direction ordering is caller-owned."""

from collections.abc import Sequence
from functools import lru_cache

import torch


def equilibrium_3d(
    rho: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    uz: torch.Tensor,
    c: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    q = c.shape[0]
    cx, cy, cz = (c[:, axis].view(q, 1, 1, 1) for axis in range(3))
    # Keep the directional term ahead of the speed term in the AD graph.
    cu = cx * ux + cy * uy + cz * uz
    result = (
        w.view(q, 1, 1, 1)
        * rho.unsqueeze(0)
        * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy + uz * uz).unsqueeze(0))
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


def moments_3d(
    f: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = c.shape[0]
    rho = f.sum(dim=0)
    # A shared clamp combines the three density adjoints before adding
    # them to the direct density gradient. Preserve component-wise order
    # in reverse mode, but keep one clamp for forward-only simulations.
    rho_safe = None if rho.requires_grad else rho.clamp_min(1e-12)
    ux, uy, uz = (
        (f * c[:, axis].view(q, 1, 1, 1)).sum(dim=0)
        / (rho.clamp_min(1e-12) if rho_safe is None else rho_safe)
        for axis in range(3)
    )
    return rho, ux, uy, uz


def bgk_3d(f, tau, moments, equilibrium):
    """BGK using the selected lattice's moments and equilibrium."""
    return f - (f - equilibrium(*moments(f))) / tau


def stream_shift_pieces(
    shape: tuple[int, int, int], shifts: Sequence[tuple[int, int, int]]
) -> list[list[tuple[tuple[slice, ...], tuple[slice, ...]]]]:
    """Index pieces of the periodic pull shift ``out[q] = roll(f[q], shifts[q], (0, 1, 2))``.

    Per direction, a list of ``(dst, src)`` pairs of index-slice triples that partition the
    direction's spatial extent, so that the shift and its inverse are each one pass of slice copies.
    """
    tables = []
    for shift in shifts:
        axes = []
        for ax, s in enumerate(shift):
            n = shape[ax]
            if s == 0:
                axes.append(((slice(None), slice(None)),))
            elif s > 0:
                axes.append(((slice(s, n), slice(0, n - s)), (slice(0, s), slice(n - s, n))))
            else:
                axes.append(((slice(0, n + s), slice(-s, n)), (slice(n + s, n), slice(0, -s))))
        pieces = [()]
        for ax in axes:
            pieces = [piece + (pair,) for piece in pieces for pair in ax]
        tables.append([(tuple(d for d, _ in p), tuple(s for _, s in p)) for p in pieces])
    return tables


def _copy_pieces(dst: torch.Tensor, src: torch.Tensor, tables) -> None:
    for q, pieces in enumerate(tables):
        for d, s in pieces:
            dst[(q, *d)] = src[(q, *s)]


def _inverse(tables):
    return tuple(tuple((s, d) for d, s in pieces) for pieces in tables)


def _freeze_stream_tables(tables):
    """Return a deeply immutable snapshot of streaming slice metadata."""
    return tuple(tuple((dst, src) for dst, src in pieces) for pieces in tables)


@lru_cache(maxsize=128)
def stream_shift_pieces_cached(shape, shifts):
    """Cached immutable table variant for repeated fixed-grid streaming calls.

    ``shape`` and ``shifts`` must be hashable tuples.  The returned nested
    tuples are read-only: slice objects are immutable, so neither the forward
    nor inverse metadata can be poisoned by a caller and reused by a later
    graph.  Callers that need a mutable copy should use
    :func:`stream_shift_pieces`.
    """
    return _freeze_stream_tables(stream_shift_pieces(shape, shifts))


@lru_cache(maxsize=128)
def _stream_tables_cached(shape, shifts):
    """Build forward and inverse slice tables once per grid/shift contract.

    The returned nested lists are private and read-only to callers.  They contain
    only Python slices, never tensors or autograd state, so a bounded cache is
    safe across devices, dtypes and independent graphs.
    """
    tables = stream_shift_pieces_cached(shape, shifts)
    return tables, _inverse(tables)


class _StreamPermute(torch.autograd.Function):
    """Periodic streaming as a pure permutation.

    An ``out[q] = ...`` assignment into a fresh buffer is a ``CopySlices`` node whose backward
    clones the whole ``(Q, nz, ny, nx)`` gradient (61 of them for the slice-piece form of D3Q19).
    Here the forward is one pass of slice copies and the backward is one pass of the inverse
    copies: nothing is saved, nothing is cloned, and the backward is itself a permutation, so
    double backward works.
    """

    @staticmethod
    def forward(ctx, f, tables, inverse_tables):
        ctx.backward_tables = inverse_tables
        ctx.forward_tables = tables
        out = torch.empty_like(f)
        _copy_pieces(out, f, tables)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        # Reuse both cached tables.  Keeping the forward table as the second
        # non-tensor argument also makes the backward permutation differentiable
        # for double backward without rebuilding Python slice metadata.
        return _StreamPermute.apply(grad_out, ctx.backward_tables, ctx.forward_tables), None, None


def stream_permute(f: torch.Tensor, shifts: Sequence[tuple[int, int, int]]) -> torch.Tensor:
    """Periodic pull streaming ``out[q] = roll(f[q], shifts[q])``; see :class:`_StreamPermute`.

    Slice tables depend only on the spatial shape and shifts, not on tensor
    values, dtype or device.  A bounded cache removes their Python construction
    from both the forward call and soft-solid VJP calls that stream a gradient.
    """
    shape = tuple(f.shape[1:])
    shift_key = tuple(tuple(int(s) for s in shift) for shift in shifts)
    tables, inverse_tables = _stream_tables_cached(shape, shift_key)
    return _StreamPermute.apply(f, tables, inverse_tables)


def roll_stream_3d(f, shifts):
    """Memory-light periodic streaming in caller's direction order ``((sx, sy, sz), ...)``.

    One pass of slice copies forward and one pass of the inverse copies backward (the gradient of a
    permutation is its inverse) instead of a clone of the whole gradient per assigned direction.
    """
    return stream_permute(f, [(sz, sy, sx) for sx, sy, sz in shifts])
