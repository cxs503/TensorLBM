#!/usr/bin/env python3
"""Multi-level contract checks for fixed 2:1 D3Q27 nested interfaces.

The tool composes the existing single-interface exchange and temporal-reflux
primitives over a chain of one to four refinement levels.  It checks geometry
ownership, coarse/fine exchange round trips, conservative reflux bookkeeping,
and positivity/nonexpansiveness of repeated transfer cycles.  It does not run a
flow solver and therefore does not claim CFD stability or SUBOFF accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q27 import C, equilibrium27
from tensorlbm.d3q27_temporal_reflux import (
    D3Q27InterfaceFluxPacket,
    reflux_d3q27_2to1,
)
from tensorlbm.fixed_nested_interface import (
    reconstruct_coarse_incoming_from_fine_d3q27,
    reconstruct_fine_incoming_from_coarse_d3q27,
)
from tensorlbm.fixed_nested_patch_schedule import (
    CellExtent3D,
    FixedNestedPatchScheduleD3Q27,
)

SCHEMA = "suboff-multilevel-amr-contract/v1"
DEFAULT_LEVELS = 4
DEFAULT_CYCLES = 64
DEFAULT_ROOT_SIZE = 16
DEFAULT_TOLERANCE = 1.0e-12


@dataclass(frozen=True)
class ScheduleLevel:
    """One validated 2:1 schedule in a nested chain."""

    index: int
    schedule: FixedNestedPatchScheduleD3Q27


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def build_schedule_chain(
    levels: int = DEFAULT_LEVELS,
    root_size: int = DEFAULT_ROOT_SIZE,
) -> tuple[ScheduleLevel, ...]:
    """Build ``levels`` strictly interior, centrally placed 2:1 patches.

    Each local coarse extent is cubic.  A quarter-cell margin on every side
    keeps the fine-owned coverage strictly interior while preserving the local
    lattice size from one level to the next.
    """

    levels = _positive_int("levels", levels)
    if levels > 4:
        raise ValueError("levels must lie in 1..4")
    root_size = _positive_int("root_size", root_size)
    if root_size < 8 or root_size % 4:
        raise ValueError("root_size must be a multiple of 4 and at least 8")

    coarse = CellExtent3D((0, 0, 0), (root_size, root_size, root_size))
    margin = root_size // 4
    chain: list[ScheduleLevel] = []
    for index in range(1, levels + 1):
        fine = CellExtent3D(
            tuple(2 * lower + 2 * margin for lower in coarse.lower),
            tuple(2 * upper - 2 * margin for upper in coarse.upper),
        )
        schedule = FixedNestedPatchScheduleD3Q27(coarse, fine)
        chain.append(ScheduleLevel(index=index, schedule=schedule))
        coarse = fine
    return tuple(chain)


def _face_shape(
    schedule: FixedNestedPatchScheduleD3Q27,
    face_index: int,
    *,
    fine: bool,
) -> tuple[int, int]:
    face = schedule.interface_faces[face_index]
    extent = face.fine_face_extent if fine else face.coarse_face_extent
    return tuple(size for axis, size in enumerate(extent.shape) if axis != face.axis)


def _max_abs(value: torch.Tensor) -> float:
    return float(value.abs().max().item())


def _moments(
    face: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if mask is not None:
        face = face * mask[:, None, None].to(device=face.device, dtype=face.dtype)
    flat = face.reshape(face.shape[0], -1)
    directions = C.to(device=face.device, dtype=face.dtype)
    return flat.sum(), flat.transpose(0, 1).matmul(directions).sum(dim=0)


def _make_face(shape: tuple[int, int], phase: float) -> torch.Tensor:
    """Return a positive, nonuniform equilibrium plus a zero-moment mode."""

    n0, n1 = shape
    z = torch.arange(n0, dtype=torch.float64).view(n0, 1)
    y = torch.arange(n1, dtype=torch.float64).view(1, n1)
    rho = 1.0 + 0.011 * torch.sin(0.31 * z + 0.23 * y + phase)
    rho = rho + 0.004 * torch.cos(0.17 * z - 0.29 * y + 0.5 * phase)
    ux = 0.021 + 0.0017 * torch.sin(0.19 * z + 0.13 * y + phase)
    uy = -0.013 + 0.0011 * torch.cos(0.11 * z - 0.21 * y + phase)
    uz = 0.007 + 0.0009 * torch.sin(0.07 * z + 0.31 * y + 0.5 * phase)
    face = equilibrium27(
        rho.unsqueeze(0), ux.unsqueeze(0), uy.unsqueeze(0), uz.unsqueeze(0)
    ).squeeze(1)

    q = torch.arange(27, dtype=torch.float64).view(27, 1, 1)
    perturbation = 2.0e-5 * torch.sin(0.37 * q + 0.29 * z + 0.17 * y + phase)
    perturbation = perturbation - perturbation.mean(dim=0, keepdim=True)
    directions = C.to(dtype=torch.float64)
    for axis in range(3):
        momentum = (perturbation * directions[:, axis, None, None]).sum(dim=0)
        perturbation = perturbation - (
            momentum / directions[:, axis].square().sum()
        ) * directions[:, axis, None, None]
    face = face + perturbation
    if not bool(torch.isfinite(face).all()) or float(face.min()) <= 0.0:
        raise RuntimeError("failed to construct a positive finite face state")
    return face


def _crossing_mask(normal: tuple[int, int, int]) -> torch.Tensor:
    normal_tensor = torch.tensor(normal, dtype=torch.float64)
    return (C.to(dtype=torch.float64) @ normal_tensor) > 0.0


def _evaluate_exchange(
    schedule: FixedNestedPatchScheduleD3Q27,
    face_index: int,
) -> dict[str, float | bool]:
    face_spec = schedule.interface_faces[face_index]
    coarse_shape = _face_shape(schedule, face_index, fine=False)
    fine_shape = _face_shape(schedule, face_index, fine=True)
    phase = 0.41 * face_index + 0.13
    coarse = _make_face(coarse_shape, phase)
    coarse_receiver = _make_face(coarse_shape, phase + 0.77)
    fine_receiver_0 = _make_face(fine_shape, phase + 0.31)
    fine_receiver_1 = _make_face(fine_shape, phase + 0.53)

    # Coarse -> fine: directions with c.n > 0 are injected; all other
    # directions must remain byte-for-byte equal to the fine receiver.
    fine_0 = reconstruct_fine_incoming_from_coarse_d3q27(
        coarse, fine_receiver_0, face_spec.normal
    )
    fine_1 = reconstruct_fine_incoming_from_coarse_d3q27(
        coarse, fine_receiver_1, face_spec.normal
    )
    crossing = _crossing_mask(face_spec.normal)
    normal_tensor = torch.tensor(face_spec.normal, dtype=torch.float64)
    crossing_to_coarse = (C.to(dtype=torch.float64) @ normal_tensor) < 0.0
    coarse_packet = coarse.reshape(27, -1).sum(dim=1)
    fine_packet = (fine_0 + fine_1).reshape(27, -1).sum(dim=1) / 8.0
    coarse_mass, coarse_momentum = _moments(
        coarse_packet.reshape(27, 1, 1), crossing
    )
    fine_mass, fine_momentum = _moments(fine_packet.reshape(27, 1, 1), crossing)

    # Fine -> coarse is the opposite directional packet: c.n < 0 leaves the
    # fine patch and is averaged over two substeps and each 2x2 footprint.
    fine_out_0 = _make_face(fine_shape, phase + 0.67)
    fine_out_1 = _make_face(fine_shape, phase + 0.89)
    coarse_incoming = reconstruct_coarse_incoming_from_fine_d3q27(
        torch.stack((fine_out_0, fine_out_1)), coarse_receiver, face_spec.normal
    )
    fine_out_packet = (fine_out_0 + fine_out_1).reshape(27, -1).sum(dim=1) / 8.0
    coarse_in_packet = coarse_incoming.reshape(27, -1).sum(dim=1)
    fine_out_mass, fine_out_momentum = _moments(
        fine_out_packet.reshape(27, 1, 1), crossing_to_coarse
    )
    coarse_in_mass, coarse_in_momentum = _moments(
        coarse_in_packet.reshape(27, 1, 1), crossing_to_coarse
    )

    fine_retention_0 = _max_abs(fine_0[~crossing] - fine_receiver_0[~crossing])
    fine_retention_1 = _max_abs(fine_1[~crossing] - fine_receiver_1[~crossing])
    coarse_retention = _max_abs(
        coarse_incoming[~crossing_to_coarse] - coarse_receiver[~crossing_to_coarse]
    )
    injection_mass_error = abs(float(coarse_mass - fine_mass))
    injection_momentum_error = _max_abs(coarse_momentum - fine_momentum)
    restriction_mass_error = abs(float(fine_out_mass - coarse_in_mass))
    restriction_momentum_error = _max_abs(fine_out_momentum - coarse_in_momentum)
    exchange_contract_max_abs = max(
        injection_mass_error,
        injection_momentum_error,
        restriction_mass_error,
        restriction_momentum_error,
        fine_retention_0,
        fine_retention_1,
        coarse_retention,
    )

    return {
        "exchange_contract_max_abs": exchange_contract_max_abs,
        "injection_mass_error": injection_mass_error,
        "injection_momentum_max_abs": injection_momentum_error,
        "restriction_mass_error": restriction_mass_error,
        "restriction_momentum_max_abs": restriction_momentum_error,
        "fine_retention_max_abs": max(fine_retention_0, fine_retention_1),
        "coarse_retention_max_abs": coarse_retention,
        "minimum_population": float(
            torch.minimum(
                torch.minimum(coarse.min(), fine_0.min()),
                torch.minimum(fine_1.min(), coarse_incoming.min()),
            )
        ),
        "finite": bool(
            torch.isfinite(coarse).all()
            and torch.isfinite(fine_0).all()
            and torch.isfinite(fine_1).all()
            and torch.isfinite(coarse_incoming).all()
        ),
    }

def _evaluate_reflux(
    schedule: FixedNestedPatchScheduleD3Q27,
    face_index: int,
) -> dict[str, float | bool]:
    face_spec = schedule.interface_faces[face_index]
    coarse_shape = _face_shape(schedule, face_index, fine=False)
    fine_shape = _face_shape(schedule, face_index, fine=True)
    phase = 0.29 * face_index + 0.19
    coarse_face = _make_face(coarse_shape, phase)
    fine_face_0 = _make_face(fine_shape, phase + 0.37)
    fine_face_1 = _make_face(fine_shape, phase + 0.61)

    coarse_packet = coarse_face.reshape(27, -1).sum(dim=1)
    # A fine face has one quarter of the coarse face area and a fine substep
    # has one half of the coarse time step.  Relative to the coarse packet,
    # each fine substep therefore carries a factor 1/8 of its face sum.
    fine_packet_0 = fine_face_0.reshape(27, -1).sum(dim=1) / 8.0
    fine_packet_1 = fine_face_1.reshape(27, -1).sum(dim=1) / 8.0
    mismatch_offset = 1.0e-3 * (
        1.0 + 0.1 * torch.sin(0.43 * torch.arange(27, dtype=torch.float64) + phase)
    )
    fine_packet_1 = fine_packet_1 + mismatch_offset

    reflux = reflux_d3q27_2to1(
        D3Q27InterfaceFluxPacket(coarse_packet, substep=None),
        (
            D3Q27InterfaceFluxPacket(fine_packet_0, substep=0),
            D3Q27InterfaceFluxPacket(fine_packet_1, substep=1),
        ),
    )
    corrected_fine = reflux.corrected_fine_fluxes[0] + reflux.corrected_fine_fluxes[1]
    owner_correction = (
        reflux.coarse_correction
        + reflux.fine_corrections[0]
        + reflux.fine_corrections[1]
    )
    directions = C.to(dtype=torch.float64)
    return {
        "raw_mismatch_mass_abs": abs(float(reflux.mismatch_mass)),
        "raw_mismatch_momentum_max_abs": _max_abs(reflux.mismatch_momentum),
        "corrected_flux_max_abs": _max_abs(reflux.corrected_coarse_flux - corrected_fine),
        "owner_correction_mass_abs": abs(float(owner_correction.sum())),
        "owner_correction_momentum_max_abs": _max_abs(
            owner_correction.matmul(directions)
        ),
        "finite": bool(
            torch.isfinite(reflux.corrected_coarse_flux).all()
            and torch.isfinite(corrected_fine).all()
            and torch.isfinite(owner_correction).all()
        ),
    }


def _evaluate_transfer_stability(
    schedule: FixedNestedPatchScheduleD3Q27,
    face_index: int,
    cycles: int,
) -> dict[str, float | bool]:
    face_spec = schedule.interface_faces[face_index]
    coarse_shape = _face_shape(schedule, face_index, fine=False)
    fine_shape = _face_shape(schedule, face_index, fine=True)
    phase = 0.53 * face_index + 0.11
    state = _make_face(coarse_shape, phase)
    initial_l1 = float(state.abs().sum())
    minimum_population = float(state.min())
    finite = bool(torch.isfinite(state).all())

    for cycle in range(cycles):
        # The second state is positive and has a smaller L1 norm.  Restricting
        # the two prolonged states is a convex averaging operation on crossing
        # directions, so the coarse L1 norm must not grow.
        factor = 0.97 + 0.01 * torch.sin(
            0.23 * torch.arange(coarse_shape[0], dtype=torch.float64).view(-1, 1)
            + 0.19 * torch.arange(coarse_shape[1], dtype=torch.float64).view(1, -1)
            + 0.17 * cycle
        )
        other = state * factor
        prolonged_state = state.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        prolonged_other = other.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        fine_0 = reconstruct_fine_incoming_from_coarse_d3q27(
            state, prolonged_state, face_spec.normal
        )
        fine_1 = reconstruct_fine_incoming_from_coarse_d3q27(
            other, prolonged_other, face_spec.normal
        )
        state = reconstruct_coarse_incoming_from_fine_d3q27(
            torch.stack((fine_0, fine_1)), state.clone(), face_spec.normal
        )
        minimum_population = min(minimum_population, float(state.min()))
        finite = finite and bool(torch.isfinite(state).all())

    return {
        "cycles": cycles,
        "initial_l1": initial_l1,
        "final_l1": float(state.abs().sum()),
        "l1_growth": float(state.abs().sum()) / initial_l1,
        "minimum_population": minimum_population,
        "finite": finite,
    }


def evaluate_level(
    level: ScheduleLevel,
    *,
    cycles: int = DEFAULT_CYCLES,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Evaluate all six faces of one schedule and aggregate worst cases."""

    cycles = _positive_int("cycles", cycles)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite")
    schedule = level.schedule
    exchange = [
        _evaluate_exchange(schedule, face_index)
        for face_index in range(len(schedule.interface_faces))
    ]
    reflux = [
        _evaluate_reflux(schedule, face_index)
        for face_index in range(len(schedule.interface_faces))
    ]
    stability = [
        _evaluate_transfer_stability(schedule, face_index, cycles)
        for face_index in range(len(schedule.interface_faces))
    ]

    owned_volume = sum(extent.volume for extent in schedule.coarse_owned_extents)
    partition_exact = owned_volume + schedule.coarse_coverage.volume == schedule.coarse_extent.volume
    aggregate: dict[str, float | bool | int] = {
        "partition_exact": partition_exact,
        "n_interfaces": len(schedule.interface_faces),
        "n_fine_substeps": len(schedule.fine_substeps),
        "exchange_contract_max_abs": max(float(row["exchange_contract_max_abs"]) for row in exchange),
        "restriction_mass_error": max(float(row["restriction_mass_error"]) for row in exchange),
        "restriction_momentum_max_abs": max(
            float(row["restriction_momentum_max_abs"]) for row in exchange
        ),
        "injection_mass_error": max(float(row["injection_mass_error"]) for row in exchange),
        "injection_momentum_max_abs": max(
            float(row["injection_momentum_max_abs"]) for row in exchange
        ),
        "fine_retention_max_abs": max(float(row["fine_retention_max_abs"]) for row in exchange),
        "coarse_retention_max_abs": max(
            float(row["coarse_retention_max_abs"]) for row in exchange
        ),
        "raw_mismatch_mass_abs": max(float(row["raw_mismatch_mass_abs"]) for row in reflux),
        "raw_mismatch_momentum_max_abs": max(
            float(row["raw_mismatch_momentum_max_abs"]) for row in reflux
        ),
        "corrected_flux_max_abs": max(float(row["corrected_flux_max_abs"]) for row in reflux),
        "owner_correction_mass_abs": max(
            float(row["owner_correction_mass_abs"]) for row in reflux
        ),
        "owner_correction_momentum_max_abs": max(
            float(row["owner_correction_momentum_max_abs"]) for row in reflux
        ),
        "minimum_population": min(
            min(float(row["minimum_population"]) for row in exchange),
            min(float(row["minimum_population"]) for row in stability),
        ),
        "l1_growth": max(float(row["l1_growth"]) for row in stability),
        "finite": all(bool(row["finite"]) for row in (*exchange, *reflux, *stability)),
    }
    error_keys = (
        "exchange_contract_max_abs",
        "restriction_mass_error",
        "restriction_momentum_max_abs",
        "injection_mass_error",
        "injection_momentum_max_abs",
        "fine_retention_max_abs",
        "coarse_retention_max_abs",
        "corrected_flux_max_abs",
        "owner_correction_mass_abs",
        "owner_correction_momentum_max_abs",
    )
    passed = (
        partition_exact
        and aggregate["n_interfaces"] == 6
        and aggregate["n_fine_substeps"] == 2
        and all(float(aggregate[key]) <= tolerance for key in error_keys)
        and float(aggregate["minimum_population"]) >= 0.0
        and float(aggregate["l1_growth"]) <= 1.0 + tolerance
        and bool(aggregate["finite"])
        and float(aggregate["raw_mismatch_mass_abs"]) > 0.0
    )
    aggregate["pass"] = bool(passed)

    return {
        "level": level.index,
        "refinement_ratio": schedule.refinement_ratio,
        "coarse_extent": [list(schedule.coarse_extent.lower), list(schedule.coarse_extent.upper)],
        "fine_extent": [list(schedule.fine_extent.lower), list(schedule.fine_extent.upper)],
        "coarse_coverage": [
            list(schedule.coarse_coverage.lower),
            list(schedule.coarse_coverage.upper),
        ],
        "coarse_volume": schedule.coarse_extent.volume,
        "coverage_volume": schedule.coarse_coverage.volume,
        "coarse_owned_volume": owned_volume,
        "metrics": aggregate,
        "faces": {
            "exchange": exchange,
            "reflux": reflux,
            "transfer_stability": stability,
        },
    }


def build_report(
    levels: int = DEFAULT_LEVELS,
    cycles: int = DEFAULT_CYCLES,
    root_size: int = DEFAULT_ROOT_SIZE,
    tolerance: float = DEFAULT_TOLERANCE,
    *,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Build the deterministic machine-readable contract report."""

    chain = build_schedule_chain(levels=levels, root_size=root_size)
    rows = [evaluate_level(level, cycles=cycles, tolerance=tolerance) for level in chain]
    return {
        "schema": SCHEMA,
        "source_commit": source_commit,
        "parameters": {
            "levels": levels,
            "cycles": cycles,
            "root_size": root_size,
            "refinement_ratio": 2,
            "dtype": "float64",
            "tolerance": tolerance,
        },
        "scope": {
            "solver_run": False,
            "remote_run": False,
            "cfd_stability_claim": False,
            "suboff_ct_claim": False,
            "description": "Pure composed interface contract; no field solution or C_T is produced.",
        },
        "levels": rows,
        "summary": {
            "n_levels": len(rows),
            "n_pass": sum(bool(row["metrics"]["pass"]) for row in rows),
            "overall_pass": all(bool(row["metrics"]["pass"]) for row in rows),
            "worst_exchange_contract_max_abs": max(
                float(row["metrics"]["exchange_contract_max_abs"]) for row in rows
            ),
            "worst_corrected_flux_max_abs": max(
                float(row["metrics"]["corrected_flux_max_abs"]) for row in rows
            ),
            "worst_owner_correction_mass_abs": max(
                float(row["metrics"]["owner_correction_mass_abs"]) for row in rows
            ),
            "minimum_population": min(
                float(row["metrics"]["minimum_population"]) for row in rows
            ),
            "worst_l1_growth": max(float(row["metrics"]["l1_growth"]) for row in rows),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable report from machine data."""

    summary = report["summary"]
    params = report["parameters"]
    lines = [
        "# X03 multi-level 2:1 D3Q27 nested-interface contract",
        "",
        "## Scope and method",
        "",
        "This report composes the existing fixed 2:1 D3Q27 face-exchange and temporal-reflux",
        "primitives over a chain of nested patches.  Each level has six planar interfaces and",
        "two fine substeps per coarse step.  Deterministic nonuniform positive face states are",
        "used; uniform equilibrium alone is not accepted as evidence.  No flow solver is run.",
        "",
        f"- Levels: {params['levels']}",
        f"- Transfer cycles per face: {params['cycles']}",
        f"- Root extent: {params['root_size']} x {params['root_size']} x {params['root_size']}",
        f"- Refinement ratio: {params['refinement_ratio']}:1",
        f"- Arithmetic: {params['dtype']}",
        f"- Tolerance: {params['tolerance']:.1e}",
        "",
        "## Results",
        "",
        "| level | partition | roundtrip max | corrected flux max | owner mass corr | min population | L1 growth | pass |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["levels"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['level']} | {metrics['partition_exact']} | "
            f"{metrics['exchange_contract_max_abs']:.3e} | {metrics['corrected_flux_max_abs']:.3e} | "
            f"{metrics['owner_correction_mass_abs']:.3e} | {metrics['minimum_population']:.6e} | "
            f"{metrics['l1_growth']:.12f} | {metrics['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Error decision",
            "",
            f"- Overall contract pass: **{summary['overall_pass']}**",
            f"- Levels passed: **{summary['n_pass']}/{summary['n_levels']}**",
            f"- Worst directional exchange contract error: **{summary['worst_exchange_contract_max_abs']:.3e}**",
            f"- Worst corrected coarse/fine flux difference: **{summary['worst_corrected_flux_max_abs']:.3e}**",
            f"- Worst owner-correction mass residual: **{summary['worst_owner_correction_mass_abs']:.3e}**",
            f"- Minimum population: **{summary['minimum_population']:.6e}**",
            f"- Worst 64-cycle L1 growth: **{summary['worst_l1_growth']:.12f}**",
            "",
            "The declared 1e-12 conservation tolerance is met for every level."
            if summary["overall_pass"]
            else "The declared contract is not met; see the failing level metrics.",
            "",
            "## Limitations",
            "",
            "- This is a transfer-level stability check, not a CFD stability or grid-convergence result.",
            "- No SUBOFF C_T, stationarity metric, or experimental-reference comparison is produced.",
            "- The check covers fixed 2:1 D3Q27 interfaces; it does not exercise dynamic patch changes,",
            "  wall models, collision kernels, or multi-node execution.",
            "- Independent review remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, default=DEFAULT_LEVELS)
    parser.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    parser.add_argument("--root-size", type=int, default=DEFAULT_ROOT_SIZE)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true", help="check defaults without writing files")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    report = build_report(
        levels=args.levels,
        cycles=args.cycles,
        root_size=args.root_size,
        tolerance=args.tolerance,
        source_commit=_git_commit(),
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    if args.check:
        print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
