"""Off-lattice Spalding wall model with an exchange-location velocity.

The model follows the reusable algorithm documented by OpenLB:

1. apply the curved-wall population reconstruction separately;
2. sample velocity at an exchange location ``y2`` in the fluid;
3. solve Spalding's unified wall law for friction velocity ``u_tau``;
4. evaluate the modelled tangential velocity at the boundary node ``y1``;
5. assimilate that velocity while retaining a configurable fraction of the
   local non-equilibrium populations.

It is geometry- and collision-agnostic and operates only on sparse boundary
nodes.  D3Q19 and D3Q27 are supported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

SPALDING_KAPPA = 0.4
SPALDING_A = 0.1108


def _spalding_damping(ku: torch.Tensor) -> torch.Tensor:
    """Evaluate ``exp(ku)-1-ku-ku^2/2-ku^3/6`` without small-ku cancellation."""
    direct = torch.exp(ku) - 1.0 - ku - 0.5 * ku.square() - ku.pow(3) / 6.0
    series = ku.pow(4) * (
        1.0 / 24.0
        + ku
        * (
            1.0 / 120.0
            + ku
            * (
                1.0 / 720.0
                + ku * (1.0 / 5040.0 + ku * (1.0 / 40320.0 + ku / 362880.0))
            )
        )
    )
    return torch.where(ku < 1.0e-3, series, direct)


def _spalding_damping_derivative(ku: torch.Tensor) -> torch.Tensor:
    """Derivative of the damping term with respect to ``ku``."""
    direct = torch.exp(ku) - 1.0 - ku - 0.5 * ku.square()
    series = ku.pow(3) * (
        1.0 / 6.0
        + ku
        * (
            1.0 / 24.0
            + ku
            * (
                1.0 / 120.0
                + ku * (1.0 / 720.0 + ku * (1.0 / 5040.0 + ku / 40320.0))
            )
        )
    )
    return torch.where(ku < 1.0e-3, series, direct)


def spalding_y_plus(u_plus: torch.Tensor) -> torch.Tensor:
    """Spalding unified law ``y+ = f(u+)``."""
    ku = SPALDING_KAPPA * u_plus.clamp(min=0.0, max=60.0)
    return u_plus + SPALDING_A * _spalding_damping(ku)


class _SpaldingUPlus(torch.autograd.Function):
    """Bisection inverse with the analytic derivative of the monotone law."""

    @staticmethod
    def forward(ctx, y_plus, iterations):
        target = y_plus.clamp_min(0.0)
        low = torch.zeros_like(target)
        high = torch.full_like(target, 60.0)
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            below = spalding_y_plus(mid) < target
            low = torch.where(below, mid, low)
            high = torch.where(below, high, mid)
        root = 0.5 * (low + high)
        ctx.save_for_backward(y_plus, root)
        return root

    @staticmethod
    def backward(ctx, grad_output):
        y_plus, root = ctx.saved_tensors
        ku = SPALDING_KAPPA * root
        dy_du_plus = 1.0 + SPALDING_A * SPALDING_KAPPA * _spalding_damping_derivative(ku)
        upper = spalding_y_plus(torch.full_like(y_plus, 60.0))
        active = (y_plus >= 0.0) & (y_plus < upper)
        grad = torch.where(active, grad_output / dy_du_plus, torch.zeros_like(grad_output))
        return grad, None


def spalding_u_plus_from_y_plus(y_plus: torch.Tensor, iterations: int = 40) -> torch.Tensor:
    """Invert Spalding's monotone law by vectorised bisection.

    The bisection algorithm and ordinary-range values are unchanged; the
    custom backward differentiates the inverse law analytically instead of the
    Boolean bracket selections.  Small-argument damping uses a stable series.
    """
    return _SpaldingUPlus.apply(y_plus, iterations)


class _SpaldingFrictionVelocity(torch.autograd.Function):
    """Bisection forward with the implicit derivative of the Spalding root."""

    @staticmethod
    def forward(ctx, tangential_speed, wall_distance, nu, iterations):
        speed = tangential_speed.clamp_min(0.0)
        active = speed > 0.0
        # Keep the established forward algorithm unchanged for ordinary
        # speeds.  Below the former 1e-14 activation floor, scale the bracket
        # with the viscous root estimate instead of silently returning zero.
        # Differentiating these Boolean bisection selections directly does not
        # produce the derivative of the root: the final bracket can retain only
        # a fraction of the initial upper-bound gradient (and zero for ``nu``).
        viscous = torch.sqrt(nu * speed / wall_distance)
        low = torch.where(
            active,
            torch.minimum(torch.full_like(speed, 1e-12), 0.25 * viscous),
            torch.zeros_like(speed),
        )
        high = torch.where(
            active,
            torch.maximum(speed, viscous),
            torch.full_like(speed, 1e-10),
        )
        safe = torch.ones_like(speed)
        for _ in range(8):
            denominator = torch.where(active, high, safe)
            g_high = spalding_y_plus(speed / denominator) - wall_distance * high / nu
            high = torch.where(g_high > 0.0, 2.0 * high, high)
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            denominator = torch.where(active, mid, safe)
            g_mid = spalding_y_plus(speed / denominator) - wall_distance * mid / nu
            low = torch.where(g_mid > 0.0, mid, low)
            high = torch.where(g_mid > 0.0, high, mid)
        root = torch.where(active, 0.5 * (low + high), torch.zeros_like(speed))
        ctx.save_for_backward(tangential_speed, wall_distance, nu, root)
        return root

    @staticmethod
    def backward(ctx, grad_output):
        speed, distance, nu, root = ctx.saved_tensors
        active = speed > 0.0
        ones = torch.ones_like(root)
        x = torch.where(active, root, ones)
        z = distance * x / nu
        # At the solved root, the wall-law argument is exactly speed / root.
        # Using that identity avoids a second bisection whose absolute bracket
        # floor would corrupt gradients at very small positive speeds.
        u_plus = speed / x
        ku = SPALDING_KAPPA * u_plus
        dy_du_plus = 1.0 + SPALDING_A * SPALDING_KAPPA * _spalding_damping_derivative(ku)
        # The production inverse clamps u+ to 60.  Beyond that range the
        # forward is constant with respect to y+, so its local derivative is
        # zero rather than the analytic inverse slope.
        saturated = z >= spalding_y_plus(torch.full_like(z, 60.0))
        f_z = torch.where(saturated, torch.zeros_like(z), 1.0 / dy_du_plus)
        f = u_plus

        # R(x; theta) = x f(y x / nu) - u = 0.
        r_x = f + x * f_z * distance / nu
        r_y = x.square() * f_z / nu
        r_nu = -x * f_z * z / nu
        safe_r_x = torch.where(active, r_x, ones)
        factor = torch.where(active, -grad_output / safe_r_x, torch.zeros_like(grad_output))
        grad_speed = torch.where(active, grad_output / safe_r_x, torch.zeros_like(grad_output))
        grad_distance = factor * r_y
        grad_nu = factor * r_nu
        return (
            grad_speed.sum_to_size(speed.shape),
            grad_distance.sum_to_size(distance.shape),
            grad_nu.sum_to_size(nu.shape),
            None,
        )


def solve_spalding_friction_velocity(
    tangential_speed: torch.Tensor,
    wall_distance: torch.Tensor | float,
    nu: float | torch.Tensor,
    *,
    iterations: int = 48,
) -> torch.Tensor:
    """Solve ``u2/u_tau`` and ``y2*u_tau/nu`` on the Spalding curve.

    The production vectorised bisection is retained.  Ordinary-speed forward
    values remain bitwise unchanged, while positive speeds below the former
    activation floor use a scaled bracket.  A custom backward applies the
    implicit function theorem, so a scalar learnable ``nu`` receives the
    derivative of the physical root rather than the derivative of the
    bracket-selection algorithm.
    """
    if not isinstance(tangential_speed, torch.Tensor):
        raise TypeError("tangential_speed must be a torch.Tensor")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    speed = tangential_speed
    distance = torch.as_tensor(
        wall_distance,
        dtype=speed.dtype,
        device=speed.device,
    ).expand_as(speed)
    nu_t = torch.as_tensor(nu, dtype=speed.dtype, device=speed.device)
    if not bool(torch.isfinite(speed).all()):
        raise ValueError("tangential_speed must be finite")
    if not bool(torch.isfinite(distance).all()):
        raise ValueError("wall_distance must be finite")
    if not bool(torch.isfinite(nu_t).all()):
        raise ValueError("nu must be finite")
    if bool((nu_t <= 0.0).any()):
        raise ValueError("nu must be positive")
    if bool((distance <= 0.0).any()):
        raise ValueError("wall_distance must be positive")
    return _SpaldingFrictionVelocity.apply(speed, distance, nu_t, iterations)


def effective_bfl_wall_distance(
    fluid_boundary_mask: torch.Tensor,
    q_field: torch.Tensor,
    normals: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Estimate normal wall distance ``y1`` from all crossing BFL links."""
    if fluid_boundary_mask.shape != q_field.shape or fluid_boundary_mask.ndim != 4:
        raise ValueError("BFL mask and q field must share shape (Q,nz,ny,nx)")
    q_count = fluid_boundary_mask.shape[0]
    if q_count == 19:
        from .d3q19 import C
    elif q_count == 27:
        from .d3q27 import C
    else:
        raise ValueError("only D3Q19 and D3Q27 are supported")
    nx_n, ny_n, nz_n = normals
    if any(component.shape != q_field.shape[1:] for component in normals):
        raise ValueError("normal fields must have the spatial grid shape")
    c = C.to(device=q_field.device, dtype=q_field.dtype)
    # Accumulate one direction at a time.  Broadcasting all Q projections and
    # their weighted q values at once needs several Q×nz×ny×nx temporaries;
    # on a four-level L120 hull that exceeded a 24-GiB GPU by 1.7 GiB.  The
    # directional reduction is algebraically identical and has O(nz*ny*nx)
    # peak temporary storage.
    denominator = torch.zeros_like(q_field[0])
    numerator = torch.zeros_like(denominator)
    for direction in range(1, q_count):
        boundary = fluid_boundary_mask[direction]
        projection = (
            c[direction, 0] * nx_n + c[direction, 1] * ny_n + c[direction, 2] * nz_n
        ).abs()
        weight = projection * boundary.to(dtype=q_field.dtype)
        denominator.add_(weight)
        numerator.add_(q_field[direction] * weight)
    distance = numerator / denominator.clamp_min(1e-12)
    return torch.where(denominator > 0.0, distance.clamp_min(1e-4), torch.zeros_like(distance))


def _sample_sparse_trilinear(
    field: torch.Tensor,
    z: torch.Tensor,
    y: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    nz, ny, nx = field.shape
    z = z.clamp(0.0, nz - 1.0)
    y = y.clamp(0.0, ny - 1.0)
    x = x.clamp(0.0, nx - 1.0)
    z0, y0, x0 = z.floor().long(), y.floor().long(), x.floor().long()
    z1, y1, x1 = (z0 + 1).clamp_max(nz - 1), (y0 + 1).clamp_max(ny - 1), (x0 + 1).clamp_max(nx - 1)
    wz, wy, wx = z - z0, y - y0, x - x0
    result = torch.zeros_like(z)
    for zz, az in ((z0, 1.0 - wz), (z1, wz)):
        for yy, ay in ((y0, 1.0 - wy), (y1, wy)):
            for xx, ax in ((x0, 1.0 - wx), (x1, wx)):
                result = result + field[zz, yy, xx] * az * ay * ax
    return result


def _normalized_weights(w: torch.Tensor) -> torch.Tensor:
    """Renormalize lattice weights so that their sum is one to double precision.

    The shared lattice constants are stored as float32, so their cast sum is
    1 + 1.49e-8 (D3Q19) or 1 + 7.45e-9 (D3Q27).  The exchange-wall assimilation
    advertises a mass-conservative (zero zeroth moment) population source; that
    identity is exactly ``rho * (sum(w) - 1)`` per boundary node per step, so the
    float32 bias is a *systematic* spurious mass source rather than a rounding
    artefact.  Renormalizing removes it without touching the shared constants.
    """
    return w / w.sum()


def _lattice(q: int, device: torch.device, dtype: torch.dtype):
    if q == 19:
        from .d3q19 import C, W, macroscopic3d

        return (
            C.to(device=device, dtype=dtype),
            _normalized_weights(W.to(device=device, dtype=dtype)),
            macroscopic3d,
        )
    if q == 27:
        from .d3q27 import C, W, macroscopic27

        return (
            C.to(device=device, dtype=dtype),
            _normalized_weights(W.to(device=device, dtype=dtype)),
            macroscopic27,
        )
    raise ValueError("only D3Q19 and D3Q27 are supported")


def _equilibrium_sparse(
    rho: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    uz: torch.Tensor,
    c: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    cu = c[:, 0, None] * ux + c[:, 1, None] * uy + c[:, 2, None] * uz
    u2 = ux.square() + uy.square() + uz.square()
    return w[:, None] * rho[None, :] * (1.0 + 3.0 * cu + 4.5 * cu.square() - 1.5 * u2)


@dataclass(frozen=True)
class WallExchangeInterfaceClearance:
    exchange_distance_cells: float
    available_buffer_cells: int
    interpolation_radius_cells: int
    required_buffer_cells: int
    remaining_clearance_cells: int
    admitted: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "exchange_distance_cells": self.exchange_distance_cells,
            "available_buffer_cells": self.available_buffer_cells,
            "interpolation_radius_cells": self.interpolation_radius_cells,
            "required_buffer_cells": self.required_buffer_cells,
            "remaining_clearance_cells": self.remaining_clearance_cells,
            "admitted": self.admitted,
        }


def assess_wall_exchange_interface_clearance(
    *,
    exchange_distance_cells: float,
    available_buffer_cells: int,
    interpolation_radius_cells: int = 1,
) -> WallExchangeInterfaceClearance:
    """Fail closed when a wall sample can touch an AMR interface stencil."""
    if not math.isfinite(exchange_distance_cells) or exchange_distance_cells <= 0.0:
        raise ValueError("exchange_distance_cells must be finite and positive")
    if available_buffer_cells < 0 or interpolation_radius_cells < 0:
        raise ValueError("buffer and interpolation radius must be non-negative")
    required = math.ceil(exchange_distance_cells) + interpolation_radius_cells
    remaining = available_buffer_cells - required
    return WallExchangeInterfaceClearance(
        exchange_distance_cells=exchange_distance_cells,
        available_buffer_cells=available_buffer_cells,
        interpolation_radius_cells=interpolation_radius_cells,
        required_buffer_cells=required,
        remaining_clearance_cells=remaining,
        admitted=remaining >= 0,
    )


@dataclass(frozen=True)
class WallExchangeSamples:
    boundary: torch.Tensor
    y1: torch.Tensor
    y2: torch.Tensor
    normal_x: torch.Tensor
    normal_y: torch.Tensor
    normal_z: torch.Tensor
    velocity_x: torch.Tensor
    velocity_y: torch.Tensor
    velocity_z: torch.Tensor


def sample_wall_exchange_velocity(
    velocity: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    fluid_boundary_mask: torch.Tensor,
    q_field: torch.Tensor,
    normals: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    exchange_distance: float,
    boundary_mask: torch.Tensor | None = None,
    fluid_mask: torch.Tensor | None = None,
) -> WallExchangeSamples:
    """Sample velocity sparsely at a wall-normal exchange location ``y2``.

    Samples outside the domain, or whose trilinear interpolation stencil
    contains non-fluid values when ``fluid_mask`` is supplied, are excluded
    from the returned boundary mask.  The caller can therefore fail closed at
    concave corners and geometry intersections instead of consuming a
    clipped or solid-contaminated velocity.
    """
    if exchange_distance <= 0.0:
        raise ValueError("exchange_distance must be positive")
    ux, uy, uz = velocity
    if any(field.shape != q_field.shape[1:] for field in velocity):
        raise ValueError("velocity fields must have the spatial grid shape")
    nx_n, ny_n, nz_n = (component.to(device=ux.device, dtype=ux.dtype) for component in normals)
    y1_field = effective_bfl_wall_distance(
        fluid_boundary_mask,
        q_field,
        (nx_n, ny_n, nz_n),
    )
    boundary = fluid_boundary_mask.any(dim=0) & (y1_field > 0.0)
    if boundary_mask is not None:
        if boundary_mask.shape != boundary.shape or boundary_mask.dtype is not torch.bool:
            raise ValueError("boundary_mask must be bool with the spatial grid shape")
        boundary = boundary & boundary_mask
    if fluid_mask is not None:
        if fluid_mask.shape != boundary.shape or fluid_mask.dtype is not torch.bool:
            raise ValueError("fluid_mask must be bool with the spatial grid shape")
    indices = boundary.nonzero(as_tuple=False)
    if not indices.numel():
        empty = torch.empty(0, device=ux.device, dtype=ux.dtype)
        return WallExchangeSamples(
            boundary,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
        )
    iz, iy, ix = indices[:, 0], indices[:, 1], indices[:, 2]
    nxb, nyb, nzb = nx_n[boundary], ny_n[boundary], nz_n[boundary]
    y1 = y1_field[boundary]
    y2 = torch.maximum(torch.full_like(y1, exchange_distance), y1 + 0.5)
    offset = y2 - y1
    sample_z = iz.to(ux.dtype) + offset * nzb
    sample_y = iy.to(ux.dtype) + offset * nyb
    sample_x = ix.to(ux.dtype) + offset * nxb
    valid = (
        (sample_z >= 0.0)
        & (sample_z <= ux.shape[0] - 1.0)
        & (sample_y >= 0.0)
        & (sample_y <= ux.shape[1] - 1.0)
        & (sample_x >= 0.0)
        & (sample_x <= ux.shape[2] - 1.0)
    )
    if not bool(valid.all()):
        invalid_indices = indices[~valid]
        boundary = boundary.clone()
        boundary[invalid_indices[:, 0], invalid_indices[:, 1], invalid_indices[:, 2]] = False
        y1, y2 = y1[valid], y2[valid]
        nxb, nyb, nzb = nxb[valid], nyb[valid], nzb[valid]
        sample_z, sample_y, sample_x = (sample_z[valid], sample_y[valid], sample_x[valid])
        indices = indices[valid]
    if fluid_mask is not None and sample_x.numel():
        fluid_fraction = _sample_sparse_trilinear(
            fluid_mask.to(device=ux.device, dtype=ux.dtype),
            sample_z,
            sample_y,
            sample_x,
        )
        valid_fluid_support = fluid_fraction >= 1.0 - 1e-6
        if not bool(valid_fluid_support.all()):
            invalid_indices = indices[~valid_fluid_support]
            boundary = boundary.clone()
            boundary[invalid_indices[:, 0], invalid_indices[:, 1], invalid_indices[:, 2]] = False
            y1, y2 = y1[valid_fluid_support], y2[valid_fluid_support]
            nxb, nyb, nzb = (
                nxb[valid_fluid_support],
                nyb[valid_fluid_support],
                nzb[valid_fluid_support],
            )
            sample_z, sample_y, sample_x = (
                sample_z[valid_fluid_support],
                sample_y[valid_fluid_support],
                sample_x[valid_fluid_support],
            )
    return WallExchangeSamples(
        boundary,
        y1,
        y2,
        nxb,
        nyb,
        nzb,
        _sample_sparse_trilinear(ux, sample_z, sample_y, sample_x),
        _sample_sparse_trilinear(uy, sample_z, sample_y, sample_x),
        _sample_sparse_trilinear(uz, sample_z, sample_y, sample_x),
    )


@dataclass(frozen=True)
class SpaldingWallDiagnostics:
    boundary_nodes: int
    mean_y1: float
    mean_y2_plus: float
    mean_u_tau: float
    shear_force: tuple[float, float, float]
    y_plus_summary: dict[str, float | int | bool | None] | None = None


def apply_spalding_exchange_wall_model(
    f: torch.Tensor,
    fluid_boundary_mask: torch.Tensor,
    q_field: torch.Tensor,
    normals: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    nu: float | torch.Tensor,
    *,
    exchange_distance: float = 3.0,
    nonequilibrium_scale: float | torch.Tensor = 0.5,
    area_weight: torch.Tensor | None = None,
    activation: float = 1.0,
    solid_mask: torch.Tensor | None = None,
    y_plus_lower_bound: float = 30.0,
    y_plus_upper_bound: float = 1000.0,
    minimum_y_plus_in_range_fraction: float = 0.9,
) -> tuple[torch.Tensor, SpaldingWallDiagnostics]:
    """Assimilate a Spalding-modelled boundary velocity after curved BFL."""
    if exchange_distance <= 0.0:
        raise ValueError("exchange_distance must be positive")
    if not 0.0 <= nonequilibrium_scale <= 1.0:
        raise ValueError("nonequilibrium_scale must be in [0,1]")
    if not 0.0 <= activation <= 1.0:
        raise ValueError("activation must be in [0,1]")
    c, w, macro = _lattice(f.shape[0], f.device, f.dtype)
    rho, ux, uy, uz = macro(f)
    nx_n, ny_n, nz_n = (component.to(device=f.device, dtype=f.dtype) for component in normals)
    samples = sample_wall_exchange_velocity(
        (ux, uy, uz),
        fluid_boundary_mask,
        q_field,
        (nx_n, ny_n, nz_n),
        exchange_distance=exchange_distance,
        fluid_mask=(~solid_mask if solid_mask is not None else None),
    )
    boundary = samples.boundary
    count = int(boundary.sum().item())
    if count == 0:
        zero = (0.0, 0.0, 0.0)
        return f, SpaldingWallDiagnostics(0, 0.0, 0.0, 0.0, zero, None)
    nxb, nyb, nzb = samples.normal_x, samples.normal_y, samples.normal_z
    y1, y2 = samples.y1, samples.y2
    u2x, u2y, u2z = samples.velocity_x, samples.velocity_y, samples.velocity_z
    u2n = u2x * nxb + u2y * nyb + u2z * nzb
    t2x, t2y, t2z = u2x - u2n * nxb, u2y - u2n * nyb, u2z - u2n * nzb
    u2mag = torch.sqrt(t2x.square() + t2y.square() + t2z.square()).clamp_min(1e-20)
    tx, ty, tz = t2x / u2mag, t2y / u2mag, t2z / u2mag
    u_tau = solve_spalding_friction_velocity(u2mag, y2, nu)
    y2_plus = y2 * u_tau / nu
    y1_plus = y1 * u_tau / nu
    u1 = spalding_u_plus_from_y_plus(y1_plus) * u_tau

    uxb, uyb, uzb = ux[boundary], uy[boundary], uz[boundary]
    ubn = uxb * nxb + uyb * nyb + uzb * nzb
    target_x = ubn * nxb + u1 * tx
    target_y = ubn * nyb + u1 * ty
    target_z = ubn * nzb + u1 * tz
    rho_b = rho[boundary]
    old_eq = _equilibrium_sparse(rho_b, uxb, uyb, uzb, c, w)
    new_eq = _equilibrium_sparse(rho_b, target_x, target_y, target_z, c, w)
    old_values = f[:, boundary]
    modelled_values = new_eq + nonequilibrium_scale * (old_values - old_eq)
    # Ramp the complete population assimilation.  In particular, activation
    # zero must not damp non-equilibrium content left by BFL/streaming.
    values = old_values + activation * (modelled_values - old_values)
    out = f.clone()
    out[:, boundary] = values

    tau_w = u_tau.square() * activation
    if area_weight is None:
        area = torch.ones_like(tau_w)
    else:
        if area_weight.shape != boundary.shape:
            raise ValueError("area_weight must have the spatial grid shape")
        area = area_weight.to(device=f.device, dtype=f.dtype)[boundary]
    shear = torch.stack(
        (
            (tau_w * tx * area).sum(),
            (tau_w * ty * area).sum(),
            (tau_w * tz * area).sum(),
        )
    )
    from .wall_exchange_yplus import summarize_wall_exchange_yplus

    y_plus_summary = summarize_wall_exchange_yplus(
        y2_plus,
        lower_bound=y_plus_lower_bound,
        upper_bound=y_plus_upper_bound,
        minimum_in_range_fraction=minimum_y_plus_in_range_fraction,
    )
    diagnostics = SpaldingWallDiagnostics(
        boundary_nodes=count,
        mean_y1=float(y1.mean().item()),
        mean_y2_plus=float(y2_plus.mean().item()),
        mean_u_tau=float(u_tau.mean().item()),
        shear_force=tuple(float(value) for value in shear.tolist()),
        y_plus_summary=y_plus_summary.to_dict(),
    )
    return out, diagnostics


__all__ = [
    "SPALDING_A",
    "SPALDING_KAPPA",
    "SpaldingWallDiagnostics",
    "WallExchangeInterfaceClearance",
    "WallExchangeSamples",
    "assess_wall_exchange_interface_clearance",
    "apply_spalding_exchange_wall_model",
    "effective_bfl_wall_distance",
    "solve_spalding_friction_velocity",
    "sample_wall_exchange_velocity",
    "spalding_u_plus_from_y_plus",
    "spalding_y_plus",
]
