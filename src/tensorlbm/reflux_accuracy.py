"""Independent per-reflux closure diagnostic; not an industrial certification gate.

Gross transport is a physical absolute scale; the local corrected population
inventory accounts for roundoff incurred while storing increments.  The
32-epsilon FP64 envelope is an explicit candidate diagnostic, not a proven
global error bound. Existing certification is intentionally unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

RELATIVE_TOLERANCE = 1e-6
ROUND_OFF_FACTOR = 32 * torch.finfo(torch.float64).eps


@dataclass(frozen=True)
class RefluxAccuracy:
    # mass, x momentum, y momentum, z momentum, in local parent cell units
    gross_transport: tuple[float, ...]
    correction_inventory: tuple[float, ...]
    net_mismatch: tuple[float, ...]
    absolute_residual: tuple[float, ...]
    roundoff_envelope: tuple[float, ...]
    gross_relative_residual: tuple[float, ...]
    limited_directions: int
    valid: bool
    candidate_passed: bool


def assess_reflux_accuracy(
    transfers: Sequence[torch.Tensor],
    raw_mismatch: torch.Tensor,
    applied: torch.Tensor,
    correction_inventory: torch.Tensor,
    velocities: torch.Tensor,
    limited_directions: int,
) -> RefluxAccuracy:
    """Compare actual stored correction with raw transport, before projection.

    Evaluate each moment independently; no mixing mass and momentum scales.
    Reject nonphysical transport, missing gross scale or limiter activation.
    Never use a caller-provided tolerance or change existing acceptance.
    """
    q = raw_mismatch.numel()
    vectors = (*transfers, raw_mismatch, applied, correction_inventory)
    if len(transfers) != 4 or any(t.shape != (q,) for t in vectors):
        raise ValueError("four Q-vector transfers and Q-vector correction evidence required")
    c = velocities.to(device=raw_mismatch.device, dtype=torch.float64)
    if c.shape != (q, 3):
        raise ValueError("velocity table must have shape (Q,3)")
    basis = torch.cat((torch.ones((q, 1), device=c.device, dtype=c.dtype), c), dim=1)
    absolute_basis = basis.abs()
    gross = torch.stack([t.double().abs() for t in transfers]).sum(0) @ absolute_basis
    inventory = correction_inventory.double() @ absolute_basis
    net = (raw_mismatch.double() @ basis).abs()
    residual = ((raw_mismatch.double() - applied.double()) @ basis).abs()
    envelope = ROUND_OFF_FACTOR * (gross + inventory)
    # Avoid NaN/inf diagnostics for zero/missing scale; valid remains false.
    gross_ratio = residual / gross.clamp_min(1e-300)
    valid = (
        all(bool(torch.isfinite(t).all()) for t in vectors)
        and all(bool((t >= 0).all()) for t in (*transfers, correction_inventory))
        and bool(torch.isfinite(c).all())
        and bool((gross > 0).all())
        and all(
            bool(torch.isfinite(t).all())
            for t in (gross, inventory, net, residual, envelope, gross_ratio)
        )
        and limited_directions >= 0
    )
    passes = (
        valid
        and limited_directions == 0
        and bool(
            (
                (gross_ratio <= RELATIVE_TOLERANCE)
                & ((residual <= RELATIVE_TOLERANCE * net) | (residual <= envelope))
            ).all()
        )
    )

    def as_tuple(x: torch.Tensor) -> tuple[float, ...]:
        return tuple(float(v) for v in x.tolist())

    return RefluxAccuracy(
        as_tuple(gross),
        as_tuple(inventory),
        as_tuple(net),
        as_tuple(residual),
        as_tuple(envelope),
        as_tuple(gross_ratio),
        limited_directions,
        valid,
        passes,
    )


def summarize_reflux_accuracy(samples: Sequence[RefluxAccuracy]) -> dict:
    """Summarize per-substep samples without cancellation or empty passes."""
    valid = bool(samples) and all(s.valid for s in samples)
    return {
        "sample_count": len(samples),
        "candidate_passed_count": sum(s.candidate_passed for s in samples),
        "candidate_all_passed": valid and all(s.candidate_passed for s in samples),
        "limited_sample_count": sum(s.limited_directions > 0 for s in samples),
        "valid": valid,
        "max_absolute_residual": [
            max((s.absolute_residual[i] for s in samples), default=0.0) for i in range(4)
        ],
        "max_gross_relative_residual": [
            max((s.gross_relative_residual[i] for s in samples), default=0.0) for i in range(4)
        ],
        "max_roundoff_envelope": [
            max((s.roundoff_envelope[i] for s in samples), default=0.0) for i in range(4)
        ],
    }
