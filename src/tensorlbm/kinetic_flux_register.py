"""Face-local conservative coarse/fine flux accounting for lattice Boltzmann AMR.

The register observes populations *after collision and before streaming* on
links that cross a refinement boundary.  Each discrete link is counted once,
including diagonal links leaving through an edge or corner.  Fine transfers
are integrated over substeps and scaled by the fine-cell physical volume.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .reflux_accuracy import RefluxAccuracy, assess_reflux_accuracy, fp32_storage_quantum


def _lattice_velocities(q: int, device: torch.device) -> torch.Tensor:
    if q == 19:
        from .d3q19 import C
    elif q == 27:
        from .d3q27 import C
    else:
        raise ValueError("only D3Q19 and D3Q27 are supported")
    return C.to(device=device)


def _lattice_weights(q: int, device: torch.device) -> torch.Tensor:
    if q == 19:
        from .d3q19 import W_EXACT64 as W
    elif q == 27:
        from .d3q27 import W_EXACT64 as W
    else:
        raise ValueError("only D3Q19 and D3Q27 are supported")
    return W.to(device=device)


@dataclass(frozen=True)
class KineticInterfaceLinks:
    """Origin-cell masks for every population crossing one closed interface."""

    inside: torch.Tensor
    outgoing_origins: torch.Tensor
    incoming_origins: torch.Tensor

    @property
    def q(self) -> int:
        return int(self.outgoing_origins.shape[0])


@dataclass(frozen=True)
class KineticInterfaceTransfer:
    """Population inventory transported across a closed interface."""

    outgoing: torch.Tensor
    incoming: torch.Tensor

    @property
    def net_outgoing(self) -> torch.Tensor:
        return self.outgoing - self.incoming

    def __add__(self, other: object) -> KineticInterfaceTransfer:
        if not isinstance(other, KineticInterfaceTransfer):
            return NotImplemented
        return KineticInterfaceTransfer(
            self.outgoing + other.outgoing,
            self.incoming + other.incoming,
        )

    def scaled(self, factor: float) -> KineticInterfaceTransfer:
        return KineticInterfaceTransfer(
            self.outgoing * factor,
            self.incoming * factor,
        )


@dataclass(frozen=True)
class FaceLocalRefluxReport:
    raw_kinetic_mismatch: torch.Tensor
    requested_inventory_correction: torch.Tensor
    applied_inventory_correction: torch.Tensor
    residual: torch.Tensor
    corrected_links: int
    limited_directions: int
    maximum_applied_correction_fraction: float
    accuracy: RefluxAccuracy | None = None

    @property
    def mass_residual(self) -> float:
        return float(self.residual.sum().item())


def conserved_population_moments(
    population_inventory: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mass and momentum represented by a Q-population inventory."""
    if (
        not isinstance(population_inventory, torch.Tensor)
        or population_inventory.ndim != 1
        or population_inventory.numel() not in (19, 27)
    ):
        raise ValueError("population_inventory must be a D3Q19 or D3Q27 vector")
    if not population_inventory.is_floating_point():
        raise TypeError("population_inventory must be floating point")
    c = _lattice_velocities(
        int(population_inventory.numel()),
        population_inventory.device,
    ).to(dtype=population_inventory.dtype)
    return (
        population_inventory.sum(),
        (population_inventory[:, None] * c).sum(dim=0),
    )


def build_kinetic_interface_links(
    inside: torch.Tensor,
    *,
    q: int,
) -> KineticInterfaceLinks:
    """Build non-periodic link masks for a strictly interior owned volume."""
    if inside.ndim != 3 or inside.dtype is not torch.bool:
        raise ValueError("inside must be a 3-D boolean tensor")
    if not bool(inside.any()) or bool(inside[0].any()) or bool(inside[-1].any()):
        raise ValueError("owned volume must be non-empty and strictly interior")
    if bool(inside[:, 0].any()) or bool(inside[:, -1].any()):
        raise ValueError("owned volume must be strictly interior")
    if bool(inside[:, :, 0].any()) or bool(inside[:, :, -1].any()):
        raise ValueError("owned volume must be strictly interior")
    c = _lattice_velocities(q, inside.device)
    outgoing = torch.zeros((q, *inside.shape), dtype=torch.bool, device=inside.device)
    incoming = torch.zeros_like(outgoing)
    for direction in range(1, q):
        cx, cy, cz = (int(value) for value in c[direction].tolist())
        destination_inside = torch.roll(
            inside,
            shifts=(-cz, -cy, -cx),
            dims=(0, 1, 2),
        )
        outgoing[direction] = inside & ~destination_inside
        incoming[direction] = ~inside & destination_inside
    return KineticInterfaceLinks(inside, outgoing, incoming)


def observe_kinetic_interface_transfer(
    post_collision: torch.Tensor,
    links: KineticInterfaceLinks,
    *,
    cell_volume: float = 1.0,
) -> KineticInterfaceTransfer:
    """Integrate pre-stream population transfer across the interface."""
    if post_collision.shape != links.outgoing_origins.shape:
        raise ValueError("post_collision and interface links must share shape")
    if cell_volume <= 0.0:
        raise ValueError("cell_volume must be positive")
    # Accumulate before subtracting nearly balanced transfers.  The lattice
    # state retains its dtype; only the small inventory vectors are FP64.
    outgoing = (post_collision * links.outgoing_origins).sum(
        dim=(1, 2, 3),
        dtype=torch.float64,
    )
    incoming = (post_collision * links.incoming_origins).sum(
        dim=(1, 2, 3),
        dtype=torch.float64,
    )
    return KineticInterfaceTransfer(
        outgoing * cell_volume,
        incoming * cell_volume,
    )


def _balanced_fp32_rounding(
    original: torch.Tensor,
    ideal: torch.Tensor,
    nearest: torch.Tensor,
    desired: torch.Tensor,
    maximum_correction_fraction: float,
) -> torch.Tensor:
    """Reduce directional inventory error using adjacent FP32 representables.

    Only cells rounded to the undesired side of their exact ideal are eligible.
    Prefer cells nearest their rounding midpoint, then select a deterministic
    prefix whose total ULP change best closes the inventory residual. Never
    increase the absolute directional residual or exceed the per-cell cap.
    No compensation is carried across time steps or hidden from the ledger.
    """
    actual = (nearest.double() - original).sum()
    remainder = desired - actual
    if not bool(torch.isfinite(remainder)) or float(remainder) == 0.0:
        return nearest
    sign = 1.0 if float(remainder) > 0.0 else -1.0
    toward = torch.full_like(nearest, float("inf") if sign > 0 else -float("inf"))
    adjacent = torch.nextafter(nearest, toward)
    adjacent64 = adjacent.double()
    nearest64 = nearest.double()
    ulp = (adjacent64 - nearest64).abs()
    cap = original.abs() * maximum_correction_fraction
    eligible = (
        ((ideal - nearest64) * sign > 0)
        & ((adjacent64 - ideal) * sign >= 0)
        & (adjacent64 >= 0)
        & torch.isfinite(adjacent64)
        & ((adjacent64 - original).abs() <= cap)
        & (ulp > 0)
    )
    indices = eligible.nonzero(as_tuple=False).flatten()
    if indices.numel() == 0:
        return nearest
    # Relative rounding cost prioritizes near-ties rather than arbitrarily
    # concentrating all compensation in one spatial corner.
    cost = (adjacent64[indices] - ideal[indices]).abs() / ulp[indices]
    order = indices[torch.argsort(cost, stable=True)]
    prefix = ulp[order].cumsum(0)
    error = (prefix - remainder.abs()).abs()
    k = int(error.argmin().item())
    if not bool(error[k] < remainder.abs()):
        return nearest
    candidate = nearest.clone()
    candidate[order[: k + 1]] = adjacent[order[: k + 1]]
    # Check the actually stored result, including FP64 summation roundoff.
    if bool((desired - (candidate.double() - original).sum()).abs() < remainder.abs()):
        return candidate
    return nearest


def _joint_fp32_moment_rounding(
    states: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    applied: torch.Tensor,
    raw_mismatch: torch.Tensor,
    maximum_correction_fraction: float,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Bounded pair search on adjacent representables after balanced rounding.

    Optimize the actual mass and three momentum residuals, not the independent
    populations. Each accepted move must improve at least one moment without
    increasing any other. The original balanced result is a fallback. At most
    four pairs are applied; no hidden debt or cross-step state is introduced.
    """
    c = _lattice_velocities(applied.numel(), applied.device).double()
    basis = torch.cat((torch.ones_like(c[:, :1]), c), dim=1)
    baseline = (raw_mismatch - applied) @ basis
    candidates = []
    for d, (before, ideal, updated) in states.items():
        for sign in (-1.0, 1.0):
            adjacent = torch.nextafter(
                updated, torch.full_like(updated, float("inf") if sign > 0 else -float("inf"))
            )
            a64 = adjacent.double()
            u64 = updated.double()
            delta = a64 - u64
            eligible = (
                ((ideal - u64) * sign > 0)
                & ((a64 - ideal) * sign >= 0)
                & torch.isfinite(a64)
                & (a64 >= 0)
                & ((a64 - before).abs() <= before.abs() * maximum_correction_fraction)
                & (delta.abs() > 0)
            )
            if bool(eligible.any()):
                # Smallest accessible quantum; stable first index on ties.
                idx = int(torch.where(eligible, delta.abs(), float("inf")).argmin().item())
                candidates.append((d, idx, adjacent[idx], delta[idx] * basis[d]))
    if not candidates:
        return applied, {}
    # Index zero denotes a no-op, enabling single as well as paired moves.
    changes = torch.stack([torch.zeros_like(baseline), *(a[3] for a in candidates)])
    n = len(candidates) + 1
    pair = changes[:, None, :] + changes[None, :, :]
    available = torch.ones(n, dtype=torch.bool, device=applied.device)
    updated_states = {}
    residual = baseline
    for _ in range(4):
        trial = residual - pair
        feasible = (trial.abs() <= residual.abs()).all(dim=-1)
        score = trial.abs().sum(dim=-1)
        feasible &= score < residual.abs().sum()
        feasible &= available[:, None] & available[None, :]
        # Do not use one proposal twice.
        feasible &= ~torch.eye(n, dtype=torch.bool, device=applied.device)
        if not bool(feasible.any()):
            break
        flat = int(torch.where(feasible, score, float("inf")).argmin().item())
        a, b = divmod(flat, n)
        residual = trial[a, b]
        for k in (a, b):
            if k == 0:
                continue
            available[k] = False
            d, idx, value, _ = candidates[k - 1]
            if d not in updated_states:
                updated_states[d] = states[d][2].clone()
            updated_states[d][idx] = value
    if not updated_states:
        return applied, {}
    measured = applied.clone()
    for d, values in updated_states.items():
        measured[d] = (values.double() - states[d][0]).sum()
    # Independently recompute the actual stored inventory before committing.
    final = (raw_mismatch - measured) @ basis
    if bool((final.abs() <= baseline.abs()).all() and final.abs().sum() < baseline.abs().sum()):
        return measured, updated_states
    return applied, {}


def _apply_population_total(
    populations: torch.Tensor,
    mask: torch.Tensor,
    requested: torch.Tensor,
    *,
    maximum_correction_fraction: float,
    rounding: str = "nearest",
    raw_mismatch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, float, torch.Tensor]:
    """Apply a bounded requested total per direction on interface links."""
    q = populations.shape[0]
    applied = torch.zeros_like(requested)
    correction_inventory = torch.zeros_like(requested)
    limited = 0
    corrected_links = 0
    maximum_applied_fraction = 0.0
    joint_states = {}
    for direction in range(q):
        selected = mask[direction]
        count = int(selected.sum().item())
        if count == 0:
            continue
        corrected_links += count
        values = populations[direction, selected]
        values64 = values.to(torch.float64)
        inventory = values64.sum()
        correction_inventory[direction] = values64.abs().sum()
        desired = requested[direction]
        factor = desired / inventory.clamp_min(1e-30)
        limited_factor = factor.clamp(
            -maximum_correction_fraction,
            maximum_correction_fraction,
        )
        if bool(limited_factor != factor):
            limited += 1
        maximum_applied_fraction = max(
            maximum_applied_fraction,
            abs(float(limited_factor.item())),
        )
        ideal = values64 + values64 * limited_factor
        updated = ideal.to(values.dtype)
        if (
            rounding in ("balanced", "joint")
            and values.dtype == torch.float32
            and bool(limited_factor == factor)
        ):
            updated = _balanced_fp32_rounding(
                values64,
                ideal,
                updated,
                desired,
                maximum_correction_fraction,
            )
        if rounding == "joint" and values.dtype == torch.float32 and bool(limited_factor == factor):
            joint_states[direction] = (values64, ideal, updated)
        populations[direction, selected] = updated
        # Measure the actual representable change, not the ideal delta.
        # Rounding in a lower-precision state must remain in the residual.
        applied[direction] = (updated.to(torch.float64) - values64).sum()
    if rounding == "joint" and limited == 0 and raw_mismatch is not None and joint_states:
        applied, updates = _joint_fp32_moment_rounding(
            joint_states,
            applied,
            raw_mismatch,
            maximum_correction_fraction,
        )
        for direction, values in updates.items():
            populations[direction, mask[direction]] = values
    return (
        populations,
        applied,
        corrected_links,
        limited,
        maximum_applied_fraction,
        correction_inventory,
    )


def project_onto_conserved_moments(
    kinetic_mismatch: torch.Tensor,
) -> torch.Tensor:
    """Discard non-conserved kinetic modes while preserving mass/momentum.

    Isothermal LBM collision conserves only density and the three momentum
    components, not each directional population.  Coarse/fine reflux must
    therefore match those four moments and must not inject the remaining
    kinetic-mode mismatch into the exterior flow.
    """
    if kinetic_mismatch.ndim != 1 or kinetic_mismatch.numel() not in (19, 27):
        raise ValueError("kinetic_mismatch must be a D3Q19 or D3Q27 vector")
    c = _lattice_velocities(
        int(kinetic_mismatch.numel()),
        kinetic_mismatch.device,
    ).to(dtype=kinetic_mismatch.dtype)
    w = _lattice_weights(
        int(kinetic_mismatch.numel()),
        kinetic_mismatch.device,
    ).to(dtype=kinetic_mismatch.dtype)
    mass, momentum = conserved_population_moments(kinetic_mismatch)
    projected = w * (mass + 3.0 * (c * momentum).sum(dim=1))
    # Lattice constants are commonly stored in FP32 even for an FP64 state.
    # Close the four conserved moments algebraically so their reflux accuracy
    # is set by the state dtype, not by rounded tabulated weights.
    projected[0] += mass - projected.sum()
    momentum_residual = momentum - (projected[:, None] * c).sum(dim=0)
    for axis, (positive_index, negative_index) in enumerate(
        ((1, 2), (3, 4), (5, 6)),
    ):
        half = 0.5 * momentum_residual[axis]
        projected[positive_index] += half
        projected[negative_index] -= half
    return projected


def project_onto_active_conserved_moments(
    kinetic_mismatch: torch.Tensor,
    active_directions: torch.Tensor,
) -> torch.Tensor:
    """Represent mass/momentum using only directions with crossing links.

    A stream-register correction must not modify the rest population or a
    direction that did not cross the coarse/fine boundary.  The weighted
    minimum-norm projection below solves the four conserved constraints on
    the active velocity subset.  It is the active-link analogue of
    :func:`project_onto_conserved_moments`.
    """
    if kinetic_mismatch.ndim != 1 or kinetic_mismatch.numel() not in (19, 27):
        raise ValueError("kinetic_mismatch must be a D3Q19 or D3Q27 vector")
    if (
        not isinstance(active_directions, torch.Tensor)
        or active_directions.shape != kinetic_mismatch.shape
        or active_directions.dtype is not torch.bool
    ):
        raise ValueError("active_directions must be a boolean Q-vector")
    if active_directions.device != kinetic_mismatch.device:
        raise ValueError("active_directions and kinetic_mismatch must share device")
    c = _lattice_velocities(
        int(kinetic_mismatch.numel()),
        kinetic_mismatch.device,
    ).to(dtype=kinetic_mismatch.dtype)
    w = _lattice_weights(
        int(kinetic_mismatch.numel()),
        kinetic_mismatch.device,
    ).to(dtype=kinetic_mismatch.dtype)
    active_weights = torch.where(active_directions, w, torch.zeros_like(w))
    if not bool(active_directions[1:7].all()):
        raise ValueError("active crossing directions omit an axial pair")
    basis = torch.cat(
        (
            torch.ones((1, c.shape[0]), device=c.device, dtype=c.dtype),
            c.T,
        ),
        dim=0,
    )
    gram = (basis * active_weights.unsqueeze(0)) @ basis.T
    mass, momentum = conserved_population_moments(kinetic_mismatch)
    target = torch.cat((mass.reshape(1), momentum))
    coefficients = torch.linalg.solve(gram, target)
    projected = active_weights * (basis.T @ coefficients)
    # Close residual roundoff on active opposite-axis pairs.  A valid closed
    # 3-D interface necessarily has all six axial directions available.
    projected[1] += target[0] - projected.sum()
    momentum_residual = target[1:] - (projected[:, None] * c).sum(dim=0)
    for axis, (positive_index, negative_index) in enumerate(
        ((1, 2), (3, 4), (5, 6)),
    ):
        half = 0.5 * momentum_residual[axis]
        projected[positive_index] += half
        projected[negative_index] -= half
    return projected


def apply_face_local_reflux(
    coarse_populations: torch.Tensor,
    coarse_links: KineticInterfaceLinks,
    coarse_transfer: KineticInterfaceTransfer,
    fine_transfer: KineticInterfaceTransfer,
    *,
    maximum_correction_fraction: float = 0.2,
    correction_stencil: str = "exterior_cells",
    rounding: str = "nearest",
) -> tuple[torch.Tensor, FaceLocalRefluxReport]:
    """Correct exterior links without unbounded removal or injection.

    A large positive fine/coarse mismatch is as destabilising as excessive
    removal: it can multiply one directional population in a single step.
    Both signs are therefore capped relative to the selected link inventory;
    any unapplied amount remains explicit in ``report.residual`` and fails the
    production conservation gate.
    """
    if rounding not in ("nearest", "balanced", "joint"):
        raise ValueError("rounding must be nearest, balanced or joint")
    if not 0.0 < maximum_correction_fraction <= 1.0:
        raise ValueError("maximum_correction_fraction must lie in (0,1]")
    if correction_stencil not in ("exterior_cells", "crossing_links"):
        raise ValueError(
            "correction_stencil must be exterior_cells or crossing_links",
        )
    if coarse_populations.shape != coarse_links.outgoing_origins.shape:
        raise ValueError("coarse populations and links must share shape")
    # Fine-minus-coarse net transport is first reduced to the four moments
    # conserved by isothermal collision.  Matching all Q populations would
    # incorrectly reflux non-conserved stress/higher-order kinetic modes and
    # can generate O(1) corrections in strong-gradient flows.
    raw_mismatch = (fine_transfer.outgoing.double() - fine_transfer.incoming.double()) - (
        coarse_transfer.outgoing.double() - coarse_transfer.incoming.double()
    )
    c = _lattice_velocities(coarse_links.q, coarse_populations.device)
    receiving = torch.zeros_like(coarse_links.outgoing_origins)
    for direction in range(1, coarse_links.q):
        cx, cy, cz = (int(value) for value in c[direction].tolist())
        receiving[direction] = torch.roll(
            coarse_links.outgoing_origins[direction],
            shifts=(cz, cy, cx),
            dims=(0, 1, 2),
        )
    exterior_links = receiving | coarse_links.incoming_origins
    if correction_stencil == "crossing_links":
        active_directions = exterior_links.reshape(
            coarse_links.q,
            -1,
        ).any(dim=1)
        requested = project_onto_active_conserved_moments(
            raw_mismatch,
            active_directions,
        )
        correction_mask = exterior_links
    else:
        requested = project_onto_conserved_moments(raw_mismatch)
        exterior_cells = exterior_links.any(dim=0)
        correction_mask = exterior_cells.unsqueeze(0).expand_as(exterior_links)
    storage_quantum = fp32_storage_quantum(
        coarse_populations, correction_mask, c, maximum_correction_fraction
    )
    (
        corrected,
        applied,
        corrected_links,
        limited,
        maximum_applied_fraction,
        correction_inventory,
    ) = _apply_population_total(
        coarse_populations,
        correction_mask,
        requested,
        maximum_correction_fraction=maximum_correction_fraction,
        rounding=rounding,
        raw_mismatch=raw_mismatch,
    )
    residual = requested - applied
    accuracy = assess_reflux_accuracy(
        (
            coarse_transfer.outgoing,
            coarse_transfer.incoming,
            fine_transfer.outgoing,
            fine_transfer.incoming,
        ),
        raw_mismatch,
        applied,
        correction_inventory,
        c,
        limited,
        storage_quantum,
    )
    return corrected, FaceLocalRefluxReport(
        raw_mismatch,
        requested,
        applied,
        residual,
        corrected_links,
        limited,
        maximum_applied_fraction,
        accuracy,
    )


__all__ = [
    "FaceLocalRefluxReport",
    "KineticInterfaceLinks",
    "KineticInterfaceTransfer",
    "apply_face_local_reflux",
    "build_kinetic_interface_links",
    "conserved_population_moments",
    "observe_kinetic_interface_transfer",
    "project_onto_active_conserved_moments",
    "project_onto_conserved_moments",
]
