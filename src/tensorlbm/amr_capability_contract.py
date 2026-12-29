"""Fail-closed public capability contract for local refinement / AMR.

This module is an audit boundary, not an AMR dispatcher.  It reports the
mechanics actually present in the repository and refuses to certify a frontend
physics combination until it supplies the required coupling evidence.  In
particular, successful shape/identity tests do not establish conservation,
interface accuracy, or coupled-physics correctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

LatticeName = Literal["D2Q9", "D3Q19", "D3Q27"]
PhysicsName = Literal["single_phase", "turbulence", "multiphase", "ibm", "curved_wall"]
RefinementPath = Literal[
    "adaptive_dynamic",
    "multigrid_static",
    "surface_shell",
    "multipatch_static",
    "common_module",
    "nested_shell",
]

REQUIRED_FRONTEND_METADATA = (
    "subcycling",
    "ratio",
    "exchange_scheme",
    "geometry_remesh_provenance",
    "flux_inventory_ledger",
    "refinement_decision_evidence",
)

WITHHELD_REQUIRED_METADATA_NOT_EMITTED = "WITHHELD_REQUIRED_METADATA_NOT_EMITTED"
WITHHELD_NO_COUPLED_AMR_PHYSICS_CONTRACT = "WITHHELD_NO_COUPLED_AMR_PHYSICS_CONTRACT"
WITHHELD_NO_D3Q27_LOCAL_REFINEMENT = "WITHHELD_NO_D3Q27_LOCAL_REFINEMENT"
WITHHELD_NO_IMPLEMENTATION_FOR_LATTICE = "WITHHELD_NO_IMPLEMENTATION_FOR_LATTICE"
WITHHELD_UNKNOWN_PATH = "WITHHELD_UNKNOWN_PATH"
WITHHELD_UNKNOWN_LATTICE = "WITHHELD_UNKNOWN_LATTICE"
WITHHELD_UNKNOWN_PHYSICS = "WITHHELD_UNKNOWN_PHYSICS"

_AUDITED_PATHS: tuple[RefinementPath, ...] = (
    "adaptive_dynamic",
    "multigrid_static",
    "surface_shell",
    "multipatch_static",
    "common_module",
    "nested_shell",
)
_AUDITED_LATTICES: tuple[LatticeName, ...] = ("D2Q9", "D3Q19", "D3Q27")
_AUDITED_PHYSICS: tuple[PhysicsName, ...] = (
    "single_phase",
    "turbulence",
    "multiphase",
    "ibm",
    "curved_wall",
)


class LocalRefinementWithheldError(NotImplementedError):
    """Raised when a local-refinement request lacks an audited executable contract."""


@dataclass(frozen=True)
class LocalRefinementCapability:
    """Audited state of one refinement-path/lattice/physics combination.

    ``mechanics_status`` only describes source-level patch mechanics.  ``status``
    is the frontend claim and remains withheld for every current path because
    none emit the complete metadata/evidence contract.
    """

    mechanics_status: str
    status: str
    entrypoint: str | None
    exchange_scheme: str | None
    note: str

    @property
    def available(self) -> bool:
        """Whether a frontend may claim this combination is contract-ready."""
        return self.status == "AVAILABLE"


def _capability_for(
    path: RefinementPath, lattice: LatticeName, physics: PhysicsName
) -> LocalRefinementCapability:
    # The common_module path provides solver-agnostic refine/coarsen/halo
    # exchange for D3Q19 and D3Q27 via tensorlbm.amr_common.
    if path == "common_module":
        return _common_module_capability(lattice, physics)

    # The nested_shell path is the 3-level nested body-fitted shell AMR
    # (static_block_amr + sphere_amr_common); runtime certification lives in
    # tensorlbm.amr_shell_contract and is fail-closed.
    if path == "nested_shell":
        return _nested_shell_capability(lattice, physics)

    # Paths other than common_module do not have D3Q27 mechanics.
    if lattice == "D3Q27":
        return LocalRefinementCapability(
            "NO_IMPLEMENTATION",
            WITHHELD_NO_D3Q27_LOCAL_REFINEMENT,
            None,
            None,
            "No D3Q27 local-refinement/AMR solver or exchange implementation was found "
            "for this path.  Use the common_module path for D3Q27 AMR mechanics.",
        )

    mechanics: dict[tuple[RefinementPath, LatticeName], tuple[str, str, str]] = {
        ("adaptive_dynamic", "D2Q9"): (
            "AVAILABLE_MECHANICS_ONLY",
            "tensorlbm.adaptive_refinement.AdaptiveSolver2D",
            "FH helper (specific adaptive path; otherwise bilinear/block-average)",
        ),
        ("adaptive_dynamic", "D3Q19"): (
            "AVAILABLE_MECHANICS_ONLY",
            "tensorlbm.adaptive_refinement.AdaptiveSolver3D",
            "FH helper (specific adaptive path; otherwise trilinear/block-average)",
        ),
        ("multigrid_static", "D3Q19"): (
            "AVAILABLE_MECHANICS_ONLY",
            "tensorlbm.refinement.MultiGridSolver",
            "plain trilinear interpolation/block-average restriction",
        ),
        ("surface_shell", "D3Q19"): (
            "AVAILABLE_MECHANICS_ONLY",
            "tensorlbm.surface_refinement.SurfaceRefinementSolver",
            "plain interpolation/block-average via refinement/multipatch helpers",
        ),
        ("multipatch_static", "D3Q19"): (
            "AVAILABLE_MECHANICS_ONLY",
            "tensorlbm.multipatch.MultiPatchSolver",
            "plain trilinear interpolation/block-average restriction",
        ),
    }
    detail = mechanics.get((path, lattice))
    if detail is None:
        return LocalRefinementCapability(
            "NO_IMPLEMENTATION",
            WITHHELD_NO_IMPLEMENTATION_FOR_LATTICE,
            None,
            None,
            f"{path} has no audited {lattice} implementation.",
        )
    mechanics_status, entrypoint, exchange_scheme = detail
    if physics != "single_phase":
        return LocalRefinementCapability(
            mechanics_status,
            WITHHELD_NO_COUPLED_AMR_PHYSICS_CONTRACT,
            entrypoint,
            exchange_scheme,
            "The named physics exists elsewhere in the package, but this refinement path has no audited "
            "coupling, geometry-update, exchange, or conservation/evidence contract for it.",
        )
    return LocalRefinementCapability(
        mechanics_status,
        WITHHELD_REQUIRED_METADATA_NOT_EMITTED,
        entrypoint,
        exchange_scheme,
        "Patch mechanics exist, but current paths do not emit all required frontend metadata or a "
        "flux/inventory ledger; they are not precision/physics validation claims.",
    )


def _common_module_capability(
    lattice: LatticeName, physics: PhysicsName
) -> LocalRefinementCapability:
    """Capability for the solver-agnostic common AMR module.

    ``tensorlbm.amr_common`` provides ``refine``, ``coarsen``,
    ``halo_exchange``, and ``AMRPatch3D`` as a public interface that can be
    combined with any collision operator or turbulence model.  It supports
    D3Q19 and D3Q27 with Filippova–Hänel second-order interface exchange.
    """
    if lattice not in ("D3Q19", "D3Q27"):
        return LocalRefinementCapability(
            "NO_IMPLEMENTATION",
            WITHHELD_NO_IMPLEMENTATION_FOR_LATTICE,
            None,
            None,
            f"common_module has no audited {lattice} implementation. "
            "Supported lattices: D3Q19, D3Q27.",
        )
    mechanics_status = "AVAILABLE_MECHANICS_ONLY"
    entrypoint = "tensorlbm.amr_common"
    exchange_scheme = (
        "FH second-order exchange (refine/coarsen/halo_exchange); "
        "solver-agnostic, combinable with any collision/turbulence"
    )
    if physics != "single_phase":
        return LocalRefinementCapability(
            mechanics_status,
            WITHHELD_NO_COUPLED_AMR_PHYSICS_CONTRACT,
            entrypoint,
            exchange_scheme,
            "The common AMR module provides solver-agnostic mechanics, but no audited "
            "coupling, geometry-update, exchange, or conservation/evidence contract exists "
            "for this physics combination.",
        )
    return LocalRefinementCapability(
        mechanics_status,
        WITHHELD_REQUIRED_METADATA_NOT_EMITTED,
        entrypoint,
        exchange_scheme,
        "Common AMR module mechanics exist for "
        f"{lattice} (refine/coarsen/halo_exchange/AMRPatch3D), but current paths do not emit "
        "all required frontend metadata or a flux/inventory ledger; they are not "
        "precision/physics validation claims.",
    )


def _nested_shell_capability(
    lattice: LatticeName, physics: PhysicsName
) -> LocalRefinementCapability:
    """Capability for the 3-level nested body-fitted shell AMR path.

    Mechanics exist for D3Q19/D3Q27 (``tensorlbm.static_block_amr``
    ``NestedStaticBlockAMR3D`` with reflux-corrected 2:1 block exchange,
    assembled by ``tensorlbm.sphere_amr_common``).  Like every other path the
    static matrix stays withheld: certification requires the runtime to emit
    the complete coupling metadata, one conservation check per refinement
    interface, and checkpoint/resume bit-identity evidence
    (``tensorlbm.amr_shell_contract.certify_shell_amr``).
    """
    if lattice not in ("D3Q19", "D3Q27"):
        return LocalRefinementCapability(
            "NO_IMPLEMENTATION",
            WITHHELD_NO_IMPLEMENTATION_FOR_LATTICE,
            None,
            None,
            f"nested_shell has no audited {lattice} implementation. "
            "Supported lattices: D3Q19, D3Q27.",
        )
    mechanics_status = "AVAILABLE_MECHANICS_ONLY"
    entrypoint = "tensorlbm.amr_shell_contract"
    exchange_scheme = (
        "reflux-corrected 2:1 nested block exchange (static_block_amr) with "
        "runtime per-interface conservation ledger"
    )
    if physics != "single_phase":
        return LocalRefinementCapability(
            mechanics_status,
            WITHHELD_NO_COUPLED_AMR_PHYSICS_CONTRACT,
            entrypoint,
            exchange_scheme,
            "Nested shell mechanics exist, but no audited coupling, "
            "geometry-update, exchange, or conservation/evidence contract "
            "exists for this physics combination.",
        )
    return LocalRefinementCapability(
        mechanics_status,
        WITHHELD_REQUIRED_METADATA_NOT_EMITTED,
        entrypoint,
        exchange_scheme,
        "Nested shell mechanics exist for "
        f"{lattice}, but certification is fail-closed: the run must emit all "
        "required frontend metadata, one conservation check per refinement "
        "interface, and checkpoint/resume bit-identity evidence "
        "(tensorlbm.amr_shell_contract.certify_shell_amr).",
    )


def local_refinement_capability_matrix() -> dict[
    RefinementPath, dict[LatticeName, dict[PhysicsName, LocalRefinementCapability]]
]:
    """Return the complete audited local-refinement lattice/physics matrix."""
    return {
        path: {
            lattice: {
                physics: _capability_for(path, lattice, physics) for physics in _AUDITED_PHYSICS
            }
            for lattice in _AUDITED_LATTICES
        }
        for path in _AUDITED_PATHS
    }


def require_local_refinement_capability(
    path: RefinementPath,
    lattice: LatticeName,
    physics: PhysicsName,
    *,
    metadata: Mapping[str, object] | None = None,
) -> LocalRefinementCapability:
    """Return only an executable capability; otherwise fail closed.

    Request identities are validated before metadata or matrix lookup, so an
    unsupported public input is always rejected with a stable, machine-readable
    withholding code rather than leaking a ``KeyError``. Even complete
    caller-supplied metadata cannot upgrade a current implementation: it must
    be emitted/proven by the selected runtime.
    """
    if path not in _AUDITED_PATHS:
        raise LocalRefinementWithheldError(
            f"{WITHHELD_UNKNOWN_PATH}: {path!r} is not an audited refinement path."
        )
    if lattice not in _AUDITED_LATTICES:
        raise LocalRefinementWithheldError(
            f"{WITHHELD_UNKNOWN_LATTICE}: {lattice!r} is not an audited lattice."
        )
    if physics not in _AUDITED_PHYSICS:
        raise LocalRefinementWithheldError(
            f"{WITHHELD_UNKNOWN_PHYSICS}: {physics!r} is not an audited physics selection."
        )
    if metadata is not None:
        missing = [key for key in REQUIRED_FRONTEND_METADATA if key not in metadata]
        if missing:
            raise ValueError(f"metadata missing required keys: {', '.join(missing)}")
    capability = local_refinement_capability_matrix()[path][lattice][physics]
    if not capability.available:
        raise LocalRefinementWithheldError(f"{capability.status}: {capability.note}")
    return capability


def require_nested_shell_capability(
    evidence: object,
) -> object:
    """Fail-closed runtime certification for the nested shell path.

    Unlike the static matrix (withheld for every path), the nested shell
    frontend can be certified when the run itself emits the complete
    metadata, per-interface conservation evidence and checkpoint
    bit-identity.  Delegates to
    ``tensorlbm.amr_shell_contract.certify_shell_amr``; any withheld gate
    raises ``ShellAMRWithheldError``.
    """
    from .amr_shell_contract import certify_shell_amr

    return certify_shell_amr(evidence)


__all__ = [
    "LocalRefinementCapability",
    "require_nested_shell_capability",
    "LocalRefinementWithheldError",
    "REQUIRED_FRONTEND_METADATA",
    "WITHHELD_REQUIRED_METADATA_NOT_EMITTED",
    "WITHHELD_NO_COUPLED_AMR_PHYSICS_CONTRACT",
    "WITHHELD_NO_D3Q27_LOCAL_REFINEMENT",
    "WITHHELD_NO_IMPLEMENTATION_FOR_LATTICE",
    "WITHHELD_UNKNOWN_PATH",
    "WITHHELD_UNKNOWN_LATTICE",
    "WITHHELD_UNKNOWN_PHYSICS",
    "local_refinement_capability_matrix",
    "require_local_refinement_capability",
]
