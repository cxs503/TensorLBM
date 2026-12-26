"""Consume external geometry without a mandatory TensorCAD dependency."""

from __future__ import annotations

import torch

from .d2q9 import C
from .interpolated_bc import bouzidi_bounce_back


def apply_external_bfl(
    f: torch.Tensor, f_prev: torch.Tensor, mask: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Apply existing BFL to external link data; reject unsafe upstream access.

    q is measured from fluid toward solid in the solver's C ordering.
    Inactive entries may be NaN. Fixed masks only are differentiable.
    Caller is responsible for supplying physically consistent solid topology.
    """
    if f.ndim != 3 or f.shape[0] != 9 or f_prev.shape != f.shape:
        raise ValueError("expected matching D2Q9 populations")
    if mask.shape != f.shape or q.shape != f.shape or mask.dtype != torch.bool:
        raise ValueError("expected matching boundary mask and q")
    if any(t.device != f.device for t in (f_prev, mask, q)):
        raise ValueError("device mismatch")
    if q.dtype != f.dtype or f_prev.dtype != f.dtype or not f.is_floating_point():
        raise ValueError("floating population and q dtype must match")
    active = q[mask]
    if not bool((torch.isfinite(active) & (active > 0) & (active <= 1)).all()):
        raise ValueError("invalid active q")
    if bool(mask[0].any()):
        raise ValueError("rest direction cannot intersect a boundary")
    ny, nx = f.shape[1:]
    out = f
    for d in range(1, 9):
        y, x = torch.where(mask[d])
        dx, dy = C[d].tolist()
        linear = q[d][mask[d]] < 0.5
        unsafe = (x - dx < 0) | (x - dx >= nx) | (y - dy < 0) | (y - dy >= ny)
        if bool((linear & unsafe).any()):
            raise ValueError("linear BFL upstream node outside nonperiodic domain")
        out = bouzidi_bounce_back(out, f_prev, mask[d], q[d], d)
    return out
