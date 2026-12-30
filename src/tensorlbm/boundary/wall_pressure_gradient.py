"""Solid-aware pressure-gradient sampling at wall exchange nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# cuSOLVER's batched symmetric eigensolver rejects large batches
# (CUSOLVER_STATUS_INVALID_VALUE observed for ~3.3e4 matrices of size 3x3
# on torch 2.11/cu128, RTX 5090).  Eigen decomposition and LU solve are
# per-matrix operations, so chunking the batch is result-identical.
LINALG_MAX_BATCH = 16384


def _eigvalsh3_pure_torch(matrix: torch.Tensor) -> torch.Tensor:
    """Eigenvalues of batched symmetric 3×3 matrices without LAPACK.

    Cyclic Jacobi rotations use only elementary tensor operations.  The fixed
    sweep count avoids host synchronisation in the diagnostic path; twelve
    sweeps are ample for a 3×3 symmetric system.
    """
    if matrix.shape[-2:] != (3, 3):
        raise ValueError("pure-torch eigvalsh fallback requires 3×3 matrices")
    scale = matrix.abs().amax(dim=(-2, -1), keepdim=True)
    scale = scale.clamp_min(torch.finfo(matrix.dtype).tiny)
    work = matrix / scale
    for _ in range(12):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            app = work[..., p, p]
            aqq = work[..., q, q]
            apq = work[..., p, q]
            safe_apq = torch.where(apq == 0, torch.ones_like(apq), apq)
            tau = (aqq - app) / (2.0 * safe_apq)
            sign = torch.where(tau >= 0, torch.ones_like(tau), -torch.ones_like(tau))
            tangent = sign / (torch.abs(tau) + torch.hypot(tau, torch.ones_like(tau)))
            tangent = torch.where(apq == 0, torch.zeros_like(tangent), tangent)
            cosine = 1.0 / torch.sqrt(1.0 + tangent * tangent)
            sine = tangent * cosine

            updated = work.clone()
            updated[..., p, p] = app - tangent * apq
            updated[..., q, q] = aqq + tangent * apq
            updated[..., p, q] = 0.0
            updated[..., q, p] = 0.0
            for r in range(3):
                if r == p or r == q:
                    continue
                arp = work[..., r, p]
                arq = work[..., r, q]
                updated[..., r, p] = cosine * arp - sine * arq
                updated[..., p, r] = updated[..., r, p]
                updated[..., r, q] = sine * arp + cosine * arq
                updated[..., q, r] = updated[..., r, q]
            work = updated
    values = torch.sort(torch.diagonal(work, dim1=-2, dim2=-1), dim=-1).values
    return values * scale.squeeze(-1)


def _solve3_spd_pure_torch(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve batched SPD 3×3 systems with a pure-torch Cholesky path."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError("pure-torch solve fallback requires 3×3 matrices")
    squeeze_rhs = rhs.shape[-1] == 1
    vector = rhs.squeeze(-1) if squeeze_rhs else rhs
    if vector.shape != matrix.shape[:-1]:
        raise ValueError("rhs shape must match the leading matrix dimensions")

    l00 = torch.sqrt(matrix[..., 0, 0])
    l10 = matrix[..., 1, 0] / l00
    l20 = matrix[..., 2, 0] / l00
    l11 = torch.sqrt(matrix[..., 1, 1] - l10 * l10)
    l21 = (matrix[..., 2, 1] - l20 * l10) / l11
    l22 = torch.sqrt(matrix[..., 2, 2] - l20 * l20 - l21 * l21)

    y0 = vector[..., 0] / l00
    y1 = (vector[..., 1] - l10 * y0) / l11
    y2 = (vector[..., 2] - l20 * y0 - l21 * y1) / l22
    x2 = y2 / l22
    x1 = (y1 - l21 * x2) / l11
    x0 = (y0 - l10 * x1 - l20 * x2) / l00
    result = torch.stack((x0, x1, x2), dim=-1)
    return result.unsqueeze(-1) if squeeze_rhs else result


def _eigvalsh_impl(matrix: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.eigvalsh(matrix)
    except (AttributeError, RuntimeError, NotImplementedError):
        return _eigvalsh3_pure_torch(matrix)


def _solve_impl(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.solve(matrix, rhs)
    except (AttributeError, RuntimeError, NotImplementedError):
        return _solve3_spd_pure_torch(matrix, rhs)


def _eigvalsh_chunked(matrix: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.eigvalsh`` in result-identical, batch-size-safe chunks."""
    rows = matrix.shape[0]
    if rows <= LINALG_MAX_BATCH:
        return _eigvalsh_impl(matrix)
    return torch.cat(
        [
            _eigvalsh_impl(matrix[start : start + LINALG_MAX_BATCH])
            for start in range(0, rows, LINALG_MAX_BATCH)
        ]
    )


def _solve_chunked(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.solve`` in result-identical, batch-size-safe chunks."""
    rows = matrix.shape[0]
    if rows <= LINALG_MAX_BATCH:
        return _solve_impl(matrix, rhs)
    return torch.cat(
        [
            _solve_impl(
                matrix[start : start + LINALG_MAX_BATCH],
                rhs[start : start + LINALG_MAX_BATCH],
            )
            for start in range(0, rows, LINALG_MAX_BATCH)
        ],
        dim=0,
    )


@dataclass(frozen=True)
class WallTangentialPressureGradientSamples:
    """Tangential-gradient magnitudes aligned with active wall nodes."""

    vector: torch.Tensor
    magnitude: torch.Tensor
    valid: torch.Tensor
    requested_nodes: int
    valid_nodes: int

    @property
    def rejected_fraction(self) -> float:
        if not self.requested_nodes:
            return 0.0
        return (self.requested_nodes - self.valid_nodes) / self.requested_nodes


@dataclass(frozen=True)
class WallPressureGradientAggregate:
    """Count-weighted aggregate without inventing combined quantiles."""

    observations: int
    requested_sample_exposures: int
    valid_sample_exposures: int
    rejected_fraction: float
    minimum: float | None
    mean: float | None
    maximum: float | None
    le_one_sample_exposures: int
    gt_ten_sample_exposures: int
    fraction_le_one: float
    fraction_gt_ten: float
    gradient_scheme: str

    def to_dict(self) -> dict[str, float | int | str | None]:
        return dict(vars(self))


def aggregate_wall_pressure_gradient_summaries(
    summaries: Sequence[Mapping[str, float | int | str | None]],
) -> WallPressureGradientAggregate:
    """Aggregate repeated gradient summaries using exact sample counts."""
    if not summaries:
        raise ValueError("at least one pressure-gradient summary is required")
    scheme = str(summaries[0]["gradient_scheme"])
    if any(str(item["gradient_scheme"]) != scheme for item in summaries[1:]):
        raise ValueError("cannot aggregate different pressure-gradient schemes")

    def count(item: Mapping, single: str, aggregate: str) -> int:
        return int(item[single] if single in item else item[aggregate])

    requested = sum(
        count(item, "requested_samples", "requested_sample_exposures") for item in summaries
    )
    valid = sum(count(item, "valid_samples", "valid_sample_exposures") for item in summaries)
    le_one = sum(count(item, "le_one_samples", "le_one_sample_exposures") for item in summaries)
    gt_ten = sum(count(item, "gt_ten_samples", "gt_ten_sample_exposures") for item in summaries)
    weighted_means = [
        (
            count(item, "valid_samples", "valid_sample_exposures"),
            float(item["mean"]),
        )
        for item in summaries
        if count(item, "valid_samples", "valid_sample_exposures") and item["mean"] is not None
    ]
    minima = [float(item["minimum"]) for item in summaries if item["minimum"] is not None]
    maxima = [float(item["maximum"]) for item in summaries if item["maximum"] is not None]
    return WallPressureGradientAggregate(
        observations=sum(int(item.get("observations", 1)) for item in summaries),
        requested_sample_exposures=requested,
        valid_sample_exposures=valid,
        rejected_fraction=(requested - valid) / requested if requested else 0.0,
        minimum=min(minima) if minima else None,
        mean=(
            sum(count_value * mean for count_value, mean in weighted_means) / valid
            if valid
            else None
        ),
        maximum=max(maxima) if maxima else None,
        le_one_sample_exposures=le_one,
        gt_ten_sample_exposures=gt_ten,
        fraction_le_one=le_one / valid if valid else 0.0,
        fraction_gt_ten=gt_ten / valid if valid else 0.0,
        gradient_scheme=scheme,
    )


def summarize_axial_pressure_gradient(
    axial_coordinate: torch.Tensor,
    magnitude_parameter: torch.Tensor,
    signed_parameter: torch.Tensor,
    *,
    bins: int = 20,
) -> list[dict[str, float | int]]:
    """Summarize pressure-gradient exposure along a body's lattice-x extent."""
    if bins < 1:
        raise ValueError("bins must be positive")
    if not (axial_coordinate.ndim == magnitude_parameter.ndim == signed_parameter.ndim == 1):
        raise ValueError("axial coordinate and parameters must be one-dimensional")
    if not (axial_coordinate.numel() == magnitude_parameter.numel() == signed_parameter.numel()):
        raise ValueError("axial coordinate and parameters must have equal lengths")
    if not axial_coordinate.numel():
        return []
    finite = (
        torch.isfinite(axial_coordinate)
        & torch.isfinite(magnitude_parameter)
        & torch.isfinite(signed_parameter)
    )
    coordinate = axial_coordinate[finite].to(dtype=torch.float64)
    magnitude = magnitude_parameter[finite].to(dtype=torch.float64)
    signed = signed_parameter[finite].to(dtype=torch.float64)
    if not coordinate.numel():
        return []
    lower = coordinate.min()
    upper = coordinate.max()
    span = (upper - lower).clamp_min(1.0)
    normalized = (coordinate - lower) / span
    bin_index = torch.clamp((normalized * bins).to(torch.long), max=bins - 1)
    result = []
    for index in range(bins):
        selected = bin_index == index
        count = int(selected.sum().item())
        if not count:
            continue
        local_magnitude = magnitude[selected]
        local_signed = signed[selected]
        magnitude_quantiles = torch.quantile(
            local_magnitude,
            torch.tensor((0.5, 0.95), device=coordinate.device, dtype=torch.float64),
        )
        signed_quantiles = torch.quantile(
            local_signed,
            torch.tensor((0.5, 0.95), device=coordinate.device, dtype=torch.float64),
        )
        result.append(
            {
                "bin": index,
                "normalized_x_lower": index / bins,
                "normalized_x_upper": (index + 1) / bins,
                "sample_count": count,
                "magnitude_median": float(magnitude_quantiles[0].item()),
                "magnitude_percentile95": float(magnitude_quantiles[1].item()),
                "signed_median": float(signed_quantiles[0].item()),
                "signed_percentile95": float(signed_quantiles[1].item()),
                "strong_adverse_fraction": float(
                    (local_signed > 1.0).to(torch.float64).mean().item(),
                ),
                "strong_favourable_fraction": float(
                    (local_signed < -1.0).to(torch.float64).mean().item(),
                ),
            }
        )
    return result


def sample_wall_tangential_pressure_gradient(
    pressure: torch.Tensor,
    solid: torch.Tensor,
    active: torch.Tensor,
    normals: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    periodic_axes: tuple[int, ...] = (),
) -> WallTangentialPressureGradientSamples:
    """Fit a local 3-D pressure gradient using only fluid neighbours.

    A weighted least-squares fit over the 26-cell Moore neighbourhood avoids
    reading arbitrary populations inside a curved solid, which can strongly
    contaminate Cartesian central differences at a boundary node.  The result
    is projected onto the local wall tangent plane.  Rank-deficient and
    non-finite samples fail closed through the returned validity mask.
    """
    if pressure.ndim != 3 or not pressure.is_floating_point():
        raise ValueError("pressure must be a floating 3-D tensor")
    if solid.shape != pressure.shape or solid.dtype is not torch.bool:
        raise ValueError("solid must be bool with the pressure shape")
    if active.shape != pressure.shape or active.dtype is not torch.bool:
        raise ValueError("active must be bool with the pressure shape")
    if any(component.shape != pressure.shape for component in normals):
        raise ValueError("wall normals must share the pressure shape")
    devices = {pressure.device, solid.device, active.device}
    devices.update(component.device for component in normals)
    if len(devices) != 1:
        raise ValueError("pressure and wall geometry tensors must share a device")
    if any(axis not in (0, 1, 2) for axis in periodic_axes):
        raise ValueError("periodic axes must use spatial indices 0, 1 or 2")
    if len(set(periodic_axes)) != len(periodic_axes):
        raise ValueError("periodic axes must be unique")

    indices = active.nonzero(as_tuple=False)
    requested = int(indices.shape[0])
    vectors = torch.zeros(
        (requested, 3),
        dtype=pressure.dtype,
        device=pressure.device,
    )
    magnitudes = torch.zeros(requested, dtype=pressure.dtype, device=pressure.device)
    valid = torch.zeros(requested, dtype=torch.bool, device=pressure.device)
    if not requested:
        return WallTangentialPressureGradientSamples(
            vectors,
            magnitudes,
            valid,
            requested,
            0,
        )

    nz, ny, nx = pressure.shape
    sizes = (nz, ny, nx)
    interior = torch.ones(requested, dtype=torch.bool, device=pressure.device)
    for axis, size in enumerate(sizes):
        if axis not in periodic_axes:
            interior &= (indices[:, axis] > 0) & (indices[:, axis] < size - 1)
    selected = interior.nonzero(as_tuple=False).flatten()
    if not int(selected.numel()):
        return WallTangentialPressureGradientSamples(
            vectors,
            magnitudes,
            valid,
            requested,
            0,
        )
    centers = indices[selected]
    offsets_zyx = torch.tensor(
        [
            (dz, dy, dx)
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dz, dy, dx) != (0, 0, 0)
        ],
        device=pressure.device,
        dtype=torch.long,
    )
    neighbours = centers[:, None, :] + offsets_zyx[None, :, :]
    for axis in periodic_axes:
        neighbours[:, :, axis].remainder_(sizes[axis])
    z, y, x = neighbours.unbind(dim=2)
    neighbour_pressure = pressure[z, y, x]
    center_pressure = pressure[centers[:, 0], centers[:, 1], centers[:, 2]]
    usable = ~solid[z, y, x]
    usable &= torch.isfinite(neighbour_pressure)
    usable &= torch.isfinite(center_pressure)[:, None]

    design = offsets_zyx[:, (2, 1, 0)].to(dtype=pressure.dtype)
    inverse_distance_squared = design.square().sum(dim=1).reciprocal()
    weights = usable.to(dtype=pressure.dtype) * inverse_distance_squared
    matrix = torch.einsum("no,oi,oj->nij", weights, design, design)
    delta = neighbour_pressure - center_pressure[:, None]
    right_hand_side = torch.einsum("no,oi,no->ni", weights, design, delta)
    eigenvalues = _eigvalsh_chunked(matrix)
    scale = eigenvalues[:, -1].clamp_min(torch.finfo(pressure.dtype).eps)
    solvable = (
        (eigenvalues[:, 0] > 1.0e-6 * scale)
        & torch.isfinite(matrix).all(dim=(1, 2))
        & torch.isfinite(right_hand_side).all(dim=1)
    )
    local_positions = solvable.nonzero(as_tuple=False).flatten()
    if int(local_positions.numel()):
        gradient = _solve_chunked(
            matrix[local_positions],
            right_hand_side[local_positions].unsqueeze(2),
        ).squeeze(2)
        active_centers = centers[local_positions]
        normal = torch.stack(
            [
                component[
                    active_centers[:, 0],
                    active_centers[:, 1],
                    active_centers[:, 2],
                ]
                for component in normals
            ],
            dim=1,
        )
        normal_norm = torch.linalg.vector_norm(normal, dim=1)
        finite_normal = torch.isfinite(normal).all(dim=1) & (normal_norm > 1.0e-8)
        normal = normal / normal_norm[:, None].clamp_min(1.0e-8)
        tangential = gradient - (gradient * normal).sum(dim=1)[:, None] * normal
        finite_gradient = torch.isfinite(tangential).all(dim=1)
        accepted = finite_normal & finite_gradient
        global_positions = selected[local_positions]
        accepted_positions = global_positions[accepted]
        vectors[accepted_positions] = tangential[accepted]
        magnitudes[accepted_positions] = torch.linalg.vector_norm(
            tangential[accepted],
            dim=1,
        )
        valid[accepted_positions] = True

    return WallTangentialPressureGradientSamples(
        vector=vectors,
        magnitude=magnitudes,
        valid=valid,
        requested_nodes=requested,
        valid_nodes=int(valid.sum().item()),
    )


__all__ = [
    "LINALG_MAX_BATCH",
    "WallPressureGradientAggregate",
    "WallTangentialPressureGradientSamples",
    "aggregate_wall_pressure_gradient_summaries",
    "sample_wall_tangential_pressure_gradient",
    "summarize_axial_pressure_gradient",
]
