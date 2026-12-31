"""Discrete kinetic control-volume force observation for LBM.

The observer uses an interior Cartesian control volume and the populations
that actually cross its outer faces during streaming.  It is independent of
the particular immersed/voxel wall rule inside the volume and is therefore a
useful cross-check for link momentum exchange, wall functions and IBM.

For a fixed body contained by the control volume,

``force_on_body = net_momentum_import - change_of_fluid_momentum``.

Both terms are evaluated in lattice units over one time step.  The control
volume must be strictly interior and its outer shell must contain fluid only;
physical boundary conditions and sponge forcing must remain outside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


def _lattice_velocities(q: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if q == 19:
        from .d3q19 import C
    elif q == 27:
        from .d3q27 import C
    else:
        raise ValueError("only D3Q19 and D3Q27 are supported")
    return C.to(device=device, dtype=dtype)


def _validate(
    f: torch.Tensor,
    control_volume: torch.Tensor,
    periodic_axes: tuple[str, ...] = (),
) -> None:
    if f.ndim != 4 or f.shape[0] not in (19, 27):
        raise ValueError("populations must have shape (19|27,nz,ny,nx)")
    if control_volume.shape != f.shape[1:] or control_volume.dtype is not torch.bool:
        raise ValueError("control_volume must be bool with the spatial grid shape")
    if control_volume.device != f.device:
        raise ValueError("populations and control_volume must share a device")
    if not set(periodic_axes) <= {"x", "y", "z"}:
        raise ValueError("periodic_axes may contain only x, y, z")
    touches_nonperiodic = (
        (
            "z" not in periodic_axes
            and (bool(control_volume[0].any()) or bool(control_volume[-1].any()))
        )
        or (
            "y" not in periodic_axes
            and (bool(control_volume[:, 0].any()) or bool(control_volume[:, -1].any()))
        )
        or (
            "x" not in periodic_axes
            and (bool(control_volume[:, :, 0].any()) or bool(control_volume[:, :, -1].any()))
        )
    )
    if touches_nonperiodic:
        raise ValueError("control volume must be strictly interior")


def fluid_momentum(
    f: torch.Tensor,
    control_volume: torch.Tensor,
    *,
    solid: torch.Tensor | None = None,
    periodic_axes: tuple[str, ...] = (),
) -> torch.Tensor:
    """Return the total fluid momentum inside a control volume."""
    _validate(f, control_volume, periodic_axes)
    owned = control_volume
    if solid is not None:
        if solid.shape != owned.shape or solid.dtype is not torch.bool:
            raise ValueError("solid must be bool with the spatial grid shape")
        if solid.device != f.device:
            raise ValueError("solid and populations must share a device")
        owned = owned & ~solid
    # Force is a small residual of large momentum inventories.  Accumulate
    # float32 populations in float64 to avoid cancellation at production
    # control-volume sizes.
    accumulator_dtype = torch.float64 if f.dtype == torch.float32 else f.dtype
    c = _lattice_velocities(f.shape[0], f.device, accumulator_dtype)
    inventory = (f * owned).sum(dim=(1, 2, 3), dtype=accumulator_dtype)
    return (inventory[:, None] * c).sum(dim=0)


def fluid_momentum_change(
    f_old: torch.Tensor,
    f_new: torch.Tensor,
    control_volume: torch.Tensor,
    *,
    solid: torch.Tensor | None = None,
    periodic_axes: tuple[str, ...] = (),
) -> torch.Tensor:
    """Accumulate local population changes without subtracting large totals."""
    if f_old.shape != f_new.shape:
        raise ValueError("old and new populations must share shape")
    _validate(f_old, control_volume, periodic_axes)
    owned = control_volume
    if solid is not None:
        if solid.shape != owned.shape or solid.dtype is not torch.bool:
            raise ValueError("solid must be bool with the spatial grid shape")
        if solid.device != f_old.device:
            raise ValueError("solid and populations must share a device")
        owned = owned & ~solid
    accumulator_dtype = torch.float64 if f_old.dtype == torch.float32 else f_old.dtype
    c = _lattice_velocities(f_old.shape[0], f_old.device, accumulator_dtype)
    change = ((f_new - f_old) * owned).sum(dim=(1, 2, 3), dtype=accumulator_dtype)
    return (change[:, None] * c).sum(dim=0)


def streaming_momentum_import(
    f_post_collision: torch.Tensor,
    control_volume: torch.Tensor,
    *,
    periodic_axes: tuple[str, ...] = (),
) -> torch.Tensor:
    """Net momentum imported through the outer control-volume faces.

    Positive values enter the control volume.  Populations are sampled from
    their source cells in the post-collision, pre-stream state.
    """
    _validate(f_post_collision, control_volume, periodic_axes)
    accumulator_dtype = (
        torch.float64 if f_post_collision.dtype == torch.float32 else f_post_collision.dtype
    )
    c = _lattice_velocities(
        f_post_collision.shape[0],
        f_post_collision.device,
        accumulator_dtype,
    )
    # Batched over all directions in one pass.  ``torch.roll`` per direction
    # (26 rolls + 52 mask ops + 52 indexed sums) dominates this observer on
    # SDAA.  A zero-padded shift replaces the roll on non-periodic axes and
    # is bitwise-equivalent there because the control volume is strictly
    # interior (``_validate``), so the periodic wrap never reaches a
    # control-volume cell; periodic axes keep true wrap-around via modulo
    # indexing.  One padded gather gives the shifted volume for every
    # direction at once.
    f_post_collision.shape[0]
    cv = control_volume
    nz, ny, nx = cv.shape
    z = torch.arange(nz, device=cv.device)
    y = torch.arange(ny, device=cv.device)
    x = torch.arange(nx, device=cv.device)
    cv_pad = torch.nn.functional.pad(cv, (1, 1, 1, 1, 1, 1))
    cz = c[:, 2].to(torch.int64)
    cy = c[:, 1].to(torch.int64)
    cx = c[:, 0].to(torch.int64)
    z_src = z[None, :, None, None] + cz[:, None, None, None]
    y_src = y[None, None, :, None] + cy[:, None, None, None]
    x_src = x[None, None, None, :] + cx[:, None, None, None]
    if "z" in periodic_axes:
        z_src = z_src % nz
    if "y" in periodic_axes:
        y_src = y_src % ny
    if "x" in periodic_axes:
        x_src = x_src % nx
    destination = cv_pad[
        z_src + 1,
        y_src + 1,
        x_src + 1,
    ]
    incoming = ~cv & destination
    outgoing = cv & ~destination
    flux = (f_post_collision * incoming).sum(dim=(1, 2, 3), dtype=accumulator_dtype) - (
        f_post_collision * outgoing
    ).sum(dim=(1, 2, 3), dtype=accumulator_dtype)
    return (flux[:, None] * c).sum(dim=0)


@dataclass(frozen=True)
class ControlVolumeForceResult:
    force_on_body: torch.Tensor
    momentum_import: torch.Tensor
    fluid_momentum_change: torch.Tensor

    @property
    def force_tuple(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self.force_on_body.tolist())


class PreparedControlVolumeObserver:
    """Static-geometry sparse kinetic observer for finite populations.

    Precomputes fluid inventory and incoming/outgoing source indices once.
    The original dense observer remains the independent reference. Geometry
    is snapshotted at construction; rebuild after any mask or lattice change.
    FP32 population differences are evaluated before FP64 accumulation, as
    in the dense observer. Finite populations are a caller precondition.
    """

    def __init__(
        self,
        example: torch.Tensor,
        control_volume: torch.Tensor,
        *,
        solid: torch.Tensor | None = None,
        periodic_axes: tuple[str, ...] = (),
    ) -> None:
        _validate(example, control_volume, periodic_axes)
        if example.dtype not in (torch.float32, torch.float64):
            raise ValueError("prepared observer requires FP32 or FP64 populations")
        if solid is not None and (
            solid.shape != control_volume.shape or solid.dtype != torch.bool
            or solid.device != example.device
        ):
            raise ValueError("solid must be bool with the spatial grid shape and device")
        self.shape = tuple(example.shape)
        self.dtype = example.dtype
        self.device = example.device
        self.c = _lattice_velocities(example.shape[0], example.device, torch.float64)
        cv = control_volume
        owned = cv if solid is None else cv & ~solid
        self.owned = owned.flatten().nonzero().flatten()
        self.incoming, self.outgoing = [], []
        for cx, cy, cz in self.c.to(torch.int64).tolist():
            # For nonperiodic axes the strictly interior CV guarantees that
            # any rolled neighbour at the domain edge is false.
            destination = torch.roll(cv, shifts=(-cz, -cy, -cx), dims=(0, 1, 2))
            self.incoming.append((~cv & destination).flatten().nonzero().flatten())
            self.outgoing.append((cv & ~destination).flatten().nonzero().flatten())

    def __call__(
        self, old: torch.Tensor, new: torch.Tensor, post: torch.Tensor
    ) -> ControlVolumeForceResult:
        for x in (old, new, post):
            if tuple(x.shape) != self.shape or x.dtype != self.dtype or x.device != self.device:
                raise ValueError("prepared observer population layout changed")
        old, new, post = (x.flatten(1) for x in (old, new, post))
        change = (
            new.index_select(1, self.owned) - old.index_select(1, self.owned)
        ).sum(dim=1, dtype=torch.float64)
        flux = torch.stack([
            post[q].index_select(0, inc).sum(dtype=torch.float64)
            - post[q].index_select(0, out).sum(dtype=torch.float64)
            for q, (inc, out) in enumerate(zip(self.incoming, self.outgoing))
        ])
        change_vector = (change[:, None] * self.c).sum(dim=0)
        import_vector = (flux[:, None] * self.c).sum(dim=0)
        return ControlVolumeForceResult(
            import_vector - change_vector, import_vector, change_vector
        )


@dataclass(frozen=True)
class NestedControlVolumeAssessment:
    """Invariance evidence for one primary and multiple enclosing CVs."""

    auxiliary_count: int
    differences_pct: tuple[float, ...]
    maximum_difference_pct: float
    finite: bool

    def meets(self, target_pct: float, *, minimum_auxiliary_count: int = 2) -> bool:
        if target_pct < 0.0 or minimum_auxiliary_count < 1:
            raise ValueError("targets must be non-negative with at least one auxiliary CV")
        return (
            self.finite
            and self.auxiliary_count >= minimum_auxiliary_count
            and self.maximum_difference_pct <= target_pct
        )


def assess_nested_control_volume_invariance(
    primary_force: float,
    auxiliary_forces: Sequence[float],
) -> NestedControlVolumeAssessment:
    """Compare independently enclosed force balances without selecting one."""
    auxiliary = tuple(float(value) for value in auxiliary_forces)
    finite = math.isfinite(primary_force) and all(math.isfinite(value) for value in auxiliary)
    if finite:
        denominator = max(abs(primary_force), 1e-30)
        differences = tuple(abs(value - primary_force) / denominator * 100.0 for value in auxiliary)
        maximum = max(differences, default=math.inf)
    else:
        differences = tuple(math.inf for _ in auxiliary)
        maximum = math.inf
    return NestedControlVolumeAssessment(
        auxiliary_count=len(auxiliary),
        differences_pct=differences,
        maximum_difference_pct=maximum,
        finite=finite,
    )


def observe_control_volume_force(
    f_old: torch.Tensor,
    f_new: torch.Tensor,
    f_post_collision: torch.Tensor,
    control_volume: torch.Tensor,
    *,
    solid: torch.Tensor | None = None,
    periodic_axes: tuple[str, ...] = (),
) -> ControlVolumeForceResult:
    """Observe force on an enclosed body over one complete LBM step."""
    if f_old.shape != f_new.shape or f_old.shape != f_post_collision.shape:
        raise ValueError("all population tensors must have the same shape")
    change = fluid_momentum_change(
        f_old,
        f_new,
        control_volume,
        solid=solid,
        periodic_axes=periodic_axes,
    )
    imported = streaming_momentum_import(
        f_post_collision,
        control_volume,
        periodic_axes=periodic_axes,
    )
    return ControlVolumeForceResult(imported - change, imported, change)


def box_control_volume(
    shape: tuple[int, int, int],
    *,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z0: int,
    z1: int,
    device: torch.device | str = "cpu",
    periodic_axes: tuple[str, ...] = (),
) -> torch.Tensor:
    """Create a strictly interior Cartesian control-volume mask."""
    nz, ny, nx = shape
    valid_x = 0 <= x0 < x1 <= nx if "x" in periodic_axes else 0 < x0 < x1 < nx - 1
    valid_y = 0 <= y0 < y1 <= ny if "y" in periodic_axes else 0 < y0 < y1 < ny - 1
    valid_z = 0 <= z0 < z1 <= nz if "z" in periodic_axes else 0 < z0 < z1 < nz - 1
    if not set(periodic_axes) <= {"x", "y", "z"}:
        raise ValueError("periodic_axes may contain only x, y, z")
    if not (valid_x and valid_y and valid_z):
        raise ValueError("control-volume bounds must be strictly interior")
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    mask[z0:z1, y0:y1, x0:x1] = True
    return mask


__all__ = [
    "ControlVolumeForceResult",
    "PreparedControlVolumeObserver",
    "NestedControlVolumeAssessment",
    "assess_nested_control_volume_invariance",
    "box_control_volume",
    "fluid_momentum",
    "fluid_momentum_change",
    "observe_control_volume_force",
    "streaming_momentum_import",
    "union_box_control_volume",
]


def union_box_control_volume(
    shape: tuple[int, int, int],
    boxes: Sequence[tuple[int, int, int, int, int, int]],
    *,
    device: torch.device | str = "cpu",
    periodic_axes: tuple[str, ...] = (),
) -> torch.Tensor:
    """Union of strictly interior Cartesian control-volume boxes.

    Each member is ``(x0, x1, y0, y1, z0, z1)`` half-open, validated with
    exactly the :func:`box_control_volume` rules; the returned mask is the
    boolean OR of the member masks.  This is the surface-shell control
    volume: a ring of blocks hugging a body tiles its neighbourhood
    without covering the interior, and :func:`observe_control_volume_force`
    applies unchanged — its streaming import only sees faces where the
    mask flips, so faces shared by member boxes carry no net discrete
    flux and the union outer face set is the disjoint face union of the
    members.  Overlapping members simply OR.

    Every member must satisfy the same physical requirements as a single
    box (strictly interior; the layer just outside its faces fluid only).
    """
    if not boxes:
        raise ValueError("boxes must contain at least one control-volume box")
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    for x0, x1, y0, y1, z0, z1 in boxes:
        mask |= box_control_volume(
            shape,
            x0=int(x0),
            x1=int(x1),
            y0=int(y0),
            y1=int(y1),
            z0=int(z0),
            z1=int(z1),
            device=device,
            periodic_axes=periodic_axes,
        )
    return mask
