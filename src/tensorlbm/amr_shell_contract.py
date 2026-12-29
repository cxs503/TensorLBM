"""Fail-closed capability contract for nested body-fitted shell AMR.

Runtime-evidence extension of the ``tensorlbm.amr_capability_contract`` audit
boundary for the ``nested_shell`` refinement path (HPC agenda AG-04, spec
``TP-AMR-SPHERE-RE100-CD``).  The static capability matrix stays withheld for
every path; this module adds the only route by which a nested-shell frontend
can be certified, and it is fail-closed:

* the run itself must emit the complete coupling metadata
  (``subcycling``, ``ratio``, ``exchange_scheme``,
  ``geometry_remesh_provenance``, ``flux_inventory_ledger``,
  ``refinement_decision_evidence``) — caller-supplied metadata is never
  trusted, certification consumes a ``ShellAMRRunEvidence`` bundle;
* at least one conservation check (mass/momentum exchange balance across the
  coarse/fine boundary) must be recorded per refinement interface, taken from
  the runtime reflux ledgers of ``tensorlbm.static_block_amr``;
* every recorded conservation check must pass the fixed certification tolerance;
* checkpoint/resume bit-identity evidence must be present and true.

Any gap raises :class:`ShellAMRWithheldError` with a stable, machine-readable
withholding code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch

from .amr_capability_contract import REQUIRED_FRONTEND_METADATA
from .d3q19 import C as _D3Q19_C
from .reflux_accuracy import RefluxAccuracy, summarize_reflux_accuracy

WITHHELD_SHELL_METADATA_NOT_EMITTED = "WITHHELD_SHELL_METADATA_NOT_EMITTED"
WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE = (
    "WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE"
)
WITHHELD_SHELL_CONSERVATION_FAILED = "WITHHELD_SHELL_CONSERVATION_FAILED"
WITHHELD_SHELL_CHECKPOINT_EVIDENCE_MISSING = "WITHHELD_SHELL_CHECKPOINT_EVIDENCE_MISSING"
WITHHELD_SHELL_CHECKPOINT_NOT_BIT_IDENTICAL = "WITHHELD_SHELL_CHECKPOINT_NOT_BIT_IDENTICAL"
WITHHELD_SHELL_EVIDENCE_MALFORMED = "WITHHELD_SHELL_EVIDENCE_MALFORMED"

#: Relative mass/momentum exchange-balance tolerance for one check to pass.
DEFAULT_RELATIVE_TOLERANCE = 1.0e-6

_EXCHANGE_FLOOR = 1.0e-30


class ShellAMRWithheldError(NotImplementedError):
    """Raised when a nested-shell certification request lacks evidence."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class InterfaceConservationCheck:
    """One mass/momentum exchange-balance check at one refinement interface.

    ``mass_exchange``/``momentum_exchange`` are the absolute totals moved
    across the coarse/fine boundary before reflux correction; the residuals
    are the post-correction imbalances.  ``relative_*_error`` normalise the
    residuals by the exchanged amount (floored at ``_EXCHANGE_FLOOR``).
    """

    interface: int
    step: int
    mass_exchange: float
    mass_residual: float
    momentum_exchange: tuple[float, float, float]
    momentum_residual: tuple[float, float, float]
    relative_mass_error: float
    relative_momentum_error: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "interface": self.interface,
            "step": self.step,
            "mass_exchange": self.mass_exchange,
            "mass_residual": self.mass_residual,
            "momentum_exchange": list(self.momentum_exchange),
            "momentum_residual": list(self.momentum_residual),
            "relative_mass_error": self.relative_mass_error,
            "relative_momentum_error": self.relative_momentum_error,
            "passed": self.passed,
        }


class ShellAMRConservationLedger:
    """Per-interface conservation-check ledger for one nested-shell run.

    ``record_from_reflux_ledger`` converts a runtime
    ``PopulationRefluxLedger`` (population-wise replacement mismatch and
    post-correction residual) into an :class:`InterfaceConservationCheck`.
    """

    def __init__(
        self,
        n_interfaces: int,
        *,
        relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
        velocities: torch.Tensor | None = None,
    ) -> None:
        if n_interfaces < 1:
            raise ValueError("n_interfaces must be >= 1")
        self.n_interfaces = int(n_interfaces)
        self.relative_tolerance = float(relative_tolerance)
        if not math.isfinite(self.relative_tolerance) or self.relative_tolerance <= 0:
            raise ValueError("relative_tolerance must be finite and positive")
        self._velocities = velocities if velocities is not None else _D3Q19_C.to(torch.float64)
        self._accuracy: list[list[RefluxAccuracy]] = [[] for _ in range(self.n_interfaces)]
        self._accuracy_missing: list[int] = [0] * self.n_interfaces
        self._checks: list[list[InterfaceConservationCheck]] = [
            [] for _ in range(self.n_interfaces)
        ]

    def record_from_reflux_ledger(
        self,
        interface: int,
        step: int,
        ledger: Any,
    ) -> InterfaceConservationCheck:
        """Record one check from a runtime reflux ledger.

        ``ledger`` must expose ``replacement_mismatch`` and ``residual``
        (population-wise tensors, as in
        ``tensorlbm.static_block_amr.PopulationRefluxLedger``).
        """
        if not 0 <= interface < self.n_interfaces:
            raise ValueError(
                f"interface {interface} out of range [0, {self.n_interfaces})",
            )
        mismatch = torch.as_tensor(ledger.replacement_mismatch, dtype=torch.float64)
        residual = torch.as_tensor(ledger.residual, dtype=torch.float64)
        if mismatch.shape != residual.shape:
            raise ValueError(
                "replacement_mismatch and residual must share the population shape",
            )
        c = self._velocities
        if c.shape[0] != mismatch.numel():
            raise ValueError(
                f"velocity table has {c.shape[0]} populations, ledger has {mismatch.numel()}",
            )
        mass_exchange = float(mismatch.sum().abs())
        mass_residual = float(residual.sum().abs())
        momentum_exchange = tuple(float((c[:, j] * mismatch).sum().abs()) for j in range(3))
        momentum_residual = tuple(float((c[:, j] * residual).sum().abs()) for j in range(3))
        rel_mass = mass_residual / max(mass_exchange, _EXCHANGE_FLOOR)
        rel_mom = max(momentum_residual) / max(max(momentum_exchange), _EXCHANGE_FLOOR)
        check = InterfaceConservationCheck(
            interface=interface,
            step=int(step),
            mass_exchange=mass_exchange,
            mass_residual=mass_residual,
            momentum_exchange=momentum_exchange,
            momentum_residual=momentum_residual,
            relative_mass_error=rel_mass,
            relative_momentum_error=rel_mom,
            passed=(rel_mass <= self.relative_tolerance) and (rel_mom <= self.relative_tolerance),
        )
        self._checks[interface].append(check)
        samples = getattr(ledger, "accuracy_samples", ())
        # Shell runtime uses ratio 2; nested child advances execute 1, 2, 4...
        if (len(samples) != 2**interface
                or not all(isinstance(sample, RefluxAccuracy) for sample in samples)):
            self._accuracy_missing[interface] += 1
        else:
            self._accuracy[interface].extend(samples)
        return check

    def checks_for(self, interface: int) -> list[InterfaceConservationCheck]:
        if not 0 <= interface < self.n_interfaces:
            raise ValueError(f"interface {interface} out of range")
        return list(self._checks[interface])

    def counts(self) -> list[int]:
        return [len(checks) for checks in self._checks]

    def min_checks_per_interface(self) -> int:
        return min(len(checks) for checks in self._checks)

    def all_passed(self) -> bool:
        return self.min_checks_per_interface() > 0 and all(
            check.passed
            and math.isfinite(check.relative_mass_error)
            and math.isfinite(check.relative_momentum_error)
            for checks in self._checks for check in checks
        )

    def max_relative_error(self) -> dict[str, float]:
        worst_mass = 0.0
        worst_mom = 0.0
        for checks in self._checks:
            for check in checks:
                worst_mass = max(worst_mass, check.relative_mass_error)
                worst_mom = max(worst_mom, check.relative_momentum_error)
        return {
            "relative_mass_error": worst_mass,
            "relative_momentum_error": worst_mom,
        }

    def accuracy_diagnostic(self) -> dict[str, Any]:
        """Candidate roundoff envelope only; the production gate is unchanged."""
        interfaces = []
        for i, samples in enumerate(self._accuracy):
            summary = summarize_reflux_accuracy(samples)
            summary["interface"] = i
            summary["missing_root_steps"] = self._accuracy_missing[i]
            summary["candidate_all_passed"] = (
                summary["candidate_all_passed"] and self._accuracy_missing[i] == 0
            )
            interfaces.append(summary)
        return {
            "schema": "tensorlbm-reflux-accuracy-candidate-v1",
            "candidate_all_passed": all(s["candidate_all_passed"] for s in interfaces),
            "interfaces": interfaces,
        }

    def to_dict(self) -> dict[str, Any]:
        """Compact audit form: per-interface aggregates plus per-step residuals."""
        interfaces = []
        for interface, checks in enumerate(self._checks):
            interfaces.append(
                {
                    "interface": interface,
                    "count": len(checks),
                    "passed": sum(1 for check in checks if check.passed),
                    "first_step": checks[0].step if checks else None,
                    "last_step": checks[-1].step if checks else None,
                    "max_relative_mass_error": max(
                        (check.relative_mass_error for check in checks), default=0.0
                    ),
                    "max_relative_momentum_error": max(
                        (check.relative_momentum_error for check in checks),
                        default=0.0,
                    ),
                    "mass_residual_by_step": [check.mass_residual for check in checks],
                    "momentum_residual_norm_by_step": [
                        math.sqrt(sum(v * v for v in check.momentum_residual)) for check in checks
                    ],
                }
            )
        return {
            "n_interfaces": self.n_interfaces,
            "relative_tolerance": self.relative_tolerance,
            "min_checks_per_interface": self.min_checks_per_interface(),
            "all_passed": self.all_passed(),
            "accuracy_diagnostic": self.accuracy_diagnostic(),
            "interfaces": interfaces,
        }


@dataclass(frozen=True)
class ShellAMRRunEvidence:
    """Runtime-emitted evidence bundle for one nested-shell run.

    ``metadata`` must carry every key of ``REQUIRED_FRONTEND_METADATA`` with
    a non-null value; ``conservation`` must hold at least one check per
    interface; ``checkpoint_bit_identical`` must be ``True`` (a segmented
    twin verified bit-identical to the uninterrupted run).
    """

    metadata: Mapping[str, Any]
    conservation: ShellAMRConservationLedger
    checkpoint_bit_identical: bool | None
    cd: float | None = None
    state_hash: str | None = None
    run_identity: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShellAMRCertification:
    """Successful fail-closed certification of a nested-shell frontend."""

    status: str
    checks_per_interface: tuple[int, ...]
    min_checks_per_interface: int
    max_relative_error: dict[str, float]
    cd: float | None
    state_hash: str | None
    withheld_codes: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return self.status == "CERTIFIED"


def emit_shell_amr_metadata(
    *,
    subcycling: Any,
    ratio: Any,
    exchange_scheme: Any,
    geometry_remesh_provenance: Any,
    flux_inventory_ledger: Any,
    refinement_decision_evidence: Any,
) -> dict[str, Any]:
    """Runtime-side emission of the six required coupling-metadata fields.

    Every value must be non-null; this is the only sanctioned way to build
    the metadata half of a :class:`ShellAMRRunEvidence` bundle.
    """
    values = {
        "subcycling": subcycling,
        "ratio": ratio,
        "exchange_scheme": exchange_scheme,
        "geometry_remesh_provenance": geometry_remesh_provenance,
        "flux_inventory_ledger": flux_inventory_ledger,
        "refinement_decision_evidence": refinement_decision_evidence,
    }
    missing = [key for key, value in values.items() if value is None]
    if missing:
        raise ValueError(f"metadata missing required keys: {', '.join(missing)}")
    return values


def passing_conservation_check_count(
    counts: Any, all_passed: Any, max_relative_error: Any,
) -> int:
    """Return the valid per-interface count, or zero for failed/incomplete evidence.

    The certification tolerance cannot be relaxed by a caller or benchmark.
    Raw counts remain available for diagnosis, never as passing evidence.
    """
    if (
        all_passed is not True
        or not isinstance(counts, (tuple, list))
        or not counts
        or any(type(count) is not int or count < 1 for count in counts)
        or not isinstance(max_relative_error, Mapping)
    ):
        return 0
    for key in ("relative_mass_error", "relative_momentum_error"):
        value = max_relative_error.get(key)
        if (
            type(value) not in (int, float)
            or not 0 <= value <= DEFAULT_RELATIVE_TOLERANCE
        ):
            return 0
    return min(counts)


def certify_shell_amr(evidence: ShellAMRRunEvidence) -> ShellAMRCertification:
    """Certify a nested-shell frontend or fail closed.

    Order of gates (each failure raises :class:`ShellAMRWithheldError`):

    1. evidence bundle is well formed;
    2. all six required coupling-metadata fields are present and non-null;
    3. at least one conservation check per refinement interface;
    4. every conservation check passes the fixed certification tolerance;
    5. checkpoint/resume bit-identity evidence present and true.
    """
    if not isinstance(evidence, ShellAMRRunEvidence):
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_EVIDENCE_MALFORMED,
            "evidence must be a ShellAMRRunEvidence bundle emitted by the run",
        )
    metadata = evidence.metadata
    if not isinstance(metadata, Mapping):
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_EVIDENCE_MALFORMED,
            "metadata must be a mapping",
        )
    missing = [
        key for key in REQUIRED_FRONTEND_METADATA if key not in metadata or metadata[key] is None
    ]
    if missing:
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_METADATA_NOT_EMITTED,
            "withheld or null coupling metadata: " + ", ".join(missing),
        )
    conservation = evidence.conservation
    if not isinstance(conservation, ShellAMRConservationLedger):
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_EVIDENCE_MALFORMED,
            "conservation must be a ShellAMRConservationLedger",
        )
    counts = conservation.counts()
    if min(counts) < 1:
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE,
            f"interfaces without any conservation check: "
            f"{[i for i, count in enumerate(counts) if count < 1]}",
        )
    errors = conservation.max_relative_error()
    if not passing_conservation_check_count(counts, conservation.all_passed(), errors):
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_CONSERVATION_FAILED,
            f"conservation checks failed at tolerance {DEFAULT_RELATIVE_TOLERANCE}: {errors}",
        )
    if evidence.checkpoint_bit_identical is None:
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_CHECKPOINT_EVIDENCE_MISSING,
            "no checkpoint/resume bit-identity evidence was emitted",
        )
    if evidence.checkpoint_bit_identical is not True:
        raise ShellAMRWithheldError(
            WITHHELD_SHELL_CHECKPOINT_NOT_BIT_IDENTICAL,
            "the segmented checkpoint/resume twin diverged from the uninterrupted run",
        )
    return ShellAMRCertification(
        status="CERTIFIED",
        checks_per_interface=tuple(counts),
        min_checks_per_interface=min(counts),
        max_relative_error=errors,
        cd=evidence.cd,
        state_hash=evidence.state_hash,
    )


__all__ = [
    "DEFAULT_RELATIVE_TOLERANCE",
    "InterfaceConservationCheck",
    "ShellAMRConservationLedger",
    "ShellAMRCertification",
    "ShellAMRRunEvidence",
    "ShellAMRWithheldError",
    "WITHHELD_SHELL_CONSERVATION_FAILED",
    "WITHHELD_SHELL_CHECKPOINT_EVIDENCE_MISSING",
    "WITHHELD_SHELL_CHECKPOINT_NOT_BIT_IDENTICAL",
    "WITHHELD_SHELL_EVIDENCE_MALFORMED",
    "WITHHELD_SHELL_METADATA_NOT_EMITTED",
    "WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE",
    "certify_shell_amr",
    "emit_shell_amr_metadata",
    "passing_conservation_check_count",
]
