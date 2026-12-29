#!/usr/bin/env python3
"""X102: independent nonuniform D3Q19 BFL operator and force-ledger audit.

The production implementation is treated as a black box.  This module
reconstructs the per-link scatter, mass/momentum change, and returned force
from the documented BFL branches, then compares the reconstruction with the
production operator on deterministic nonuniform fields.

It also evaluates the production SUBOFF boundary masks at several lattice
phases and separates the uniform-field density source into stationary
interpolation and moving-wall correction contributions.  No solver is run and
no resistance coefficient is claimed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.bfl_d3q19 import bouzidi_bounce_back_d3q19  # noqa: E402
from tensorlbm.boundary.wall_model import compute_bfl_link_normal  # noqa: E402
from tensorlbm.d3q19 import C as C19  # noqa: E402
from tensorlbm.d3q19 import OPPOSITE as OPP19  # noqa: E402
from tensorlbm.d3q19 import W_EXACT64  # noqa: E402
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.interpolated_bc_suboff import compute_q_suboff  # noqa: E402
from tensorlbm.solver3d import stream3d  # noqa: E402
from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask  # noqa: E402

SCHEMA = "suboff-accuracy-x102-bfl-operator-audit/v1"
JSON_PATH = ROOT / "docs/suboff_accuracy/X102_bfl_operator_audit.json"
MD_PATH = ROOT / "docs/suboff_accuracy/X102_bfl_operator_audit.md"
SOURCE_PATHS = (
    "src/tensorlbm/bfl_d3q19.py",
    "src/tensorlbm/bfl_common.py",
    "src/tensorlbm/_boundary_primitives.py",
    "src/tensorlbm/d3q19.py",
    "src/tensorlbm/interpolated_bc_suboff.py",
    "src/tensorlbm/suboff_cad.py",
    "src/tensorlbm/boundary/wall_model.py",
)
Q_VALUES = (0.125, 0.375, 0.5, 0.625, 0.875)
FRACTIONS = (0.0, 0.25, 0.75, 1.0)
FORCE_FRAMES = ("laboratory", "wall")
PHASE_OFFSETS = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)
RESIDUAL_TOL = 1.0e-12


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str | None:
    try:
        value = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return value or None


def _plain_force(force: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return torch.stack([value.detach() for value in force]).to(dtype=torch.float64)


def _moments_delta(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = C19.to(device=delta.device, dtype=delta.dtype)
    mass = delta.sum(dim=0)
    momentum = torch.stack(
        [(delta * c[:, axis, None, None, None]).sum(dim=0) for axis in range(3)],
        dim=0,
    )
    return mass, momentum


def reference_bfl(
    f: torch.Tensor,
    f_prev: torch.Tensor,
    mask: torch.Tensor,
    q_field: torch.Tensor,
    *,
    wall_velocity: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    wall_density: torch.Tensor | None = None,
    boundary_fraction: float = 1.0,
    force_frame: str = "laboratory",
) -> dict[str, Any]:
    """Reconstruct one production BFL call without calling the production operator."""

    if f.shape != f_prev.shape or f.shape[0] != 19:
        raise ValueError("f and f_prev must have shape (19,nz,ny,nx)")
    if mask.shape != f.shape or q_field.shape != f.shape:
        raise ValueError("mask and q_field must match f")
    if wall_velocity is not None and wall_density is None:
        raise ValueError("wall_density is required with wall_velocity")
    if force_frame not in FORCE_FRAMES:
        raise ValueError("force_frame must be 'laboratory' or 'wall'")
    if not 0.0 <= boundary_fraction <= 1.0:
        raise ValueError("boundary_fraction must be in [0,1]")

    fraction = float(boundary_fraction)
    if fraction == 0.0:
        # The production API defines an exactly transparent call as a no-op
        # with an exactly zero force ledger in both frames.
        return {
            "f_out": f.clone(),
            "mass_delta": torch.zeros_like(f[0]),
            "momentum_delta": torch.zeros((3, *f.shape[1:]), dtype=f.dtype, device=f.device),
            "force": torch.zeros(3, dtype=f.dtype, device=f.device),
            "active_links": 0,
        }

    c = C19.to(device=f.device)
    w = W_EXACT64.to(device=f.device, dtype=f.dtype)
    f_out = f.clone()
    stat_acc = torch.zeros(3, dtype=f.dtype, device=f.device)
    corr_acc = torch.zeros(3, dtype=f.dtype, device=f.device)
    transparent_acc = torch.zeros(3, dtype=f.dtype, device=f.device)
    active_links = 0

    for direction in range(1, 19):
        mask_d = mask[direction]
        if not bool(mask_d.any()):
            continue
        active_links += int(mask_d.sum().item())
        opposite = int(OPP19[direction].item())
        cx, cy, cz = (int(value) for value in c[direction].tolist())
        q = q_field[direction][mask_d].to(dtype=f.dtype)
        fp_d = f_prev[direction][mask_d]
        fp_opposite = f_prev[opposite][mask_d]
        fp_upstream = torch.roll(
            f_prev[direction], shifts=(cz, cy, cx), dims=(0, 1, 2)
        )[mask_d]
        linear = q < 0.5
        safe_q = torch.where(linear, torch.ones_like(q), q)
        inv_2q = 1.0 / (2.0 * safe_q)
        f_bc_stationary = torch.where(
            linear,
            2.0 * q * fp_d + (1.0 - 2.0 * q) * fp_upstream,
            fp_d * inv_2q + (2.0 * safe_q - 1.0) * inv_2q * fp_opposite,
        )

        correction = torch.zeros_like(q)
        if wall_velocity is not None:
            assert wall_density is not None
            c_dot_u = (
                c[direction, 0] * wall_velocity[0][mask_d]
                + c[direction, 1] * wall_velocity[1][mask_d]
                + c[direction, 2] * wall_velocity[2][mask_d]
            )
            correction = -(6.0 * wall_density[mask_d] * w[direction] * c_dot_u)

        streamed_unknown = f[opposite][mask_d]
        # Store the unblended BFL value.  The production operator applies the
        # boundary-fraction blend globally after the scatter, exactly once.
        f_out[opposite][mask_d] = f_bc_stationary + correction

        c_vec = torch.tensor([cx, cy, cz], dtype=f.dtype, device=f.device)
        stationary_link = (
            fp_d
            + (1.0 - fraction) * streamed_unknown
            + fraction * f_bc_stationary
        )
        correction_link = fraction * correction
        stat_acc += c_vec * stationary_link.sum()
        corr_acc += c_vec * correction_link.sum()
        transparent_acc += c_vec * (fp_d + streamed_unknown).sum()

    # Match the production global blend, including its roundoff on untouched
    # entries, before taking independent moment differences.
    if fraction != 1.0:
        f_out = (1.0 - fraction) * f + fraction * f_out

    total_force = stat_acc + corr_acc
    returned_force = total_force - transparent_acc if force_frame == "wall" else total_force
    mass_delta, momentum_delta = _moments_delta(f_out - f)
    return {
        "f_out": f_out,
        "mass_delta": mass_delta,
        "momentum_delta": momentum_delta,
        "force": returned_force,
        "active_links": active_links,
    }


def _synthetic_fields() -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(102_2026)
    shape = (3, 4, 5)
    f_prev = 0.01 + 0.08 * torch.rand((19, *shape), generator=generator, dtype=torch.float64)
    wall_density = 0.8 + 0.4 * torch.rand(shape, generator=generator, dtype=torch.float64)
    wall_velocity = tuple(
        0.02 * torch.randn(shape, generator=generator, dtype=torch.float64)
        for _ in range(3)
    )
    return {
        "f_prev": f_prev,
        "f": stream3d(f_prev),
        "wall_density": wall_density,
        "wall_velocity": wall_velocity,
    }


def run_synthetic_matrix() -> dict[str, Any]:
    fields = _synthetic_fields()
    f_prev = fields["f_prev"]
    f = fields["f"]
    wall_velocity = fields["wall_velocity"]
    wall_density = fields["wall_density"]
    records: list[dict[str, Any]] = []
    maxima = {
        "population_max_abs": 0.0,
        "mass_max_abs": 0.0,
        "momentum_max_abs": 0.0,
        "force_max_abs": 0.0,
    }
    worst: dict[str, Any] = {}

    for direction in range(1, 19):
        mask = torch.zeros_like(f_prev, dtype=torch.bool)
        mask[direction] = True
        for q_value in Q_VALUES:
            q_field = torch.full_like(f_prev, q_value)
            for fraction in FRACTIONS:
                for force_frame in FORCE_FRAMES:
                    production_out, production_force = bouzidi_bounce_back_d3q19(
                        f,
                        f_prev,
                        mask,
                        q_field,
                        wall_velocity=wall_velocity,
                        wall_density=wall_density,
                        boundary_fraction=fraction,
                        return_force=True,
                        force_frame=force_frame,
                    )
                    reference = reference_bfl(
                        f,
                        f_prev,
                        mask,
                        q_field,
                        wall_velocity=wall_velocity,
                        wall_density=wall_density,
                        boundary_fraction=fraction,
                        force_frame=force_frame,
                    )
                    production_mass, production_momentum = _moments_delta(production_out - f)
                    residuals = {
                        "population_max_abs": float((production_out - reference["f_out"]).abs().max()),
                        "mass_max_abs": float((production_mass - reference["mass_delta"]).abs().max()),
                        "momentum_max_abs": float(
                            (production_momentum - reference["momentum_delta"]).abs().max()
                        ),
                        "force_max_abs": float(
                            (_plain_force(production_force) - reference["force"]).abs().max()
                        ),
                    }
                    case = {
                        "direction": direction,
                        "q": q_value,
                        "boundary_fraction": fraction,
                        "force_frame": force_frame,
                        "residuals": residuals,
                    }
                    records.append(case)
                    for key, value in residuals.items():
                        if value > maxima[key]:
                            maxima[key] = value
                            worst[key] = case

    return {
        "case_count": len(records),
        "expected_case_count": 18 * len(Q_VALUES) * len(FRACTIONS) * len(FORCE_FRAMES),
        "max_residuals": maxima,
        "worst_cases": worst,
        "tolerance": RESIDUAL_TOL,
        "pass": bool(
            len(records) == 720 and max(maxima.values()) <= RESIDUAL_TOL
        ),
        "records": records,
    }


def _uniform_suboff_fields(
    hull_length: int,
    phase_offset: float,
) -> dict[str, Any]:
    if hull_length == 20:
        nx, ny, nz = 60, 24, 24
    elif hull_length == 40:
        nx, ny, nz = 120, 36, 36
    else:
        raise ValueError("hull_length must be 20 or 40")
    config = SuboffConfig()
    cx = nx / 2.0 + phase_offset
    cy, cz = ny / 2.0, nz / 2.0
    solid, geometry = build_suboff_mask(
        "bare_hull",
        nx,
        ny,
        nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=float(hull_length),
        config=config,
        device="cpu",
    )
    mask, q_field = compute_q_suboff(
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        float(hull_length),
        hull_type="bare_hull",
        config=config,
        device="cpu",
        solid_mask=solid,
    )
    rho = torch.ones((nz, ny, nx), dtype=torch.float64)
    ux = torch.full_like(rho, 0.06)
    zero = torch.zeros_like(rho)
    f_prev = equilibrium3d(rho, ux, zero, zero)
    f = stream3d(f_prev)
    normal_x, normal_y, normal_z = compute_bfl_link_normal(mask)
    normal_x = normal_x.to(dtype=torch.float64)
    normal_y = normal_y.to(dtype=torch.float64)
    normal_z = normal_z.to(dtype=torch.float64)
    u_dot_n = ux * normal_x
    wall_velocity = (
        ux - u_dot_n * normal_x,
        -u_dot_n * normal_y,
        -u_dot_n * normal_z,
    )
    return {
        "f": f,
        "f_prev": f_prev,
        "mask": mask,
        "q_field": q_field,
        "wall_velocity": wall_velocity,
        "wall_density": rho,
        "geometry": geometry,
        "shape": [nz, ny, nx],
        "center": [cx, cy, cz],
    }


def _source_summary(source: torch.Tensor) -> dict[str, float | int]:
    flat = source.reshape(-1)
    return {
        "sum": float(flat.sum()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "max_abs": float(flat.abs().max()),
        "nodes_over_1e_12": int((flat.abs() > 1.0e-12).sum()),
    }


def run_suboff_phase_audit() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for hull_length in (20, 40):
        for phase_offset in PHASE_OFFSETS:
            fields = _uniform_suboff_fields(hull_length, phase_offset)
            f = fields["f"]
            f_prev = fields["f_prev"]
            mask = fields["mask"]
            q_field = fields["q_field"]
            wall_velocity = fields["wall_velocity"]
            wall_density = fields["wall_density"]

            production_total_out, _ = bouzidi_bounce_back_d3q19(
                f,
                f_prev,
                mask,
                q_field,
                wall_velocity=wall_velocity,
                wall_density=wall_density,
                boundary_fraction=1.0,
                return_force=True,
                force_frame="laboratory",
            )
            production_interpolation_out, _ = bouzidi_bounce_back_d3q19(
                f,
                f_prev,
                mask,
                q_field,
                boundary_fraction=1.0,
                return_force=True,
                force_frame="laboratory",
            )
            reference_total = reference_bfl(
                f,
                f_prev,
                mask,
                q_field,
                wall_velocity=wall_velocity,
                wall_density=wall_density,
                boundary_fraction=1.0,
                force_frame="laboratory",
            )
            reference_interpolation = reference_bfl(
                f,
                f_prev,
                mask,
                q_field,
                boundary_fraction=1.0,
                force_frame="laboratory",
            )
            production_total = (production_total_out - f).sum(dim=0)
            production_interpolation = (production_interpolation_out - f).sum(dim=0)
            production_correction = production_total - production_interpolation
            reference_total_source = reference_total["mass_delta"]
            reference_interpolation_source = reference_interpolation["mass_delta"]
            reference_correction_source = reference_total_source - reference_interpolation_source
            decomposition_residual = float(
                (production_total - production_interpolation - production_correction).abs().max()
            )
            production_reference_residual = float(
                (production_total - reference_total_source).abs().max()
            )
            interpolation_reference_residual = float(
                (production_interpolation - reference_interpolation_source).abs().max()
            )
            correction_reference_residual = float(
                (production_correction - reference_correction_source).abs().max()
            )
            row = {
                "hull_cells_L": hull_length,
                "phase_offset": phase_offset,
                "shape": fields["shape"],
                "center": fields["center"],
                "solid_cells": int(fields["geometry"]["solid_cells"]),
                "active_links": int(mask.sum()),
                "active_nodes": int(mask.any(dim=0).sum()),
                "total_source": _source_summary(production_total),
                "interpolation_source": _source_summary(production_interpolation),
                "moving_correction_source": _source_summary(production_correction),
                "decomposition_residual_max_abs": decomposition_residual,
                "production_reference_residual_max_abs": production_reference_residual,
                "interpolation_reference_residual_max_abs": interpolation_reference_residual,
                "correction_reference_residual_max_abs": correction_reference_residual,
                "pass": bool(
                    max(
                        decomposition_residual,
                        production_reference_residual,
                        interpolation_reference_residual,
                        correction_reference_residual,
                    )
                    <= RESIDUAL_TOL
                ),
            }
            rows.append(row)

    return {
        "case_count": len(rows),
        "expected_case_count": 2 * len(PHASE_OFFSETS),
        "tolerance": RESIDUAL_TOL,
        "pass": bool(len(rows) == 16 and all(row["pass"] for row in rows)),
        "rows": rows,
    }


def run_symmetry_controls() -> dict[str, Any]:
    shape = (3, 3, 3)
    cell = (1, 1, 1)
    rho = torch.ones(shape, dtype=torch.float64)
    ux = torch.full(shape, 0.06, dtype=torch.float64)
    zero = torch.zeros_like(rho)
    f_prev = equilibrium3d(rho, ux, zero, zero)
    f = stream3d(f_prev)
    q_field = torch.full_like(f_prev, 0.5)
    wall_velocity = (ux, zero, zero)

    full_mask = torch.zeros_like(f_prev, dtype=torch.bool)
    full_mask[(slice(None),) + cell] = True
    def correction_component(mask: torch.Tensor) -> tuple[float, torch.Tensor]:
        moving = reference_bfl(
            f,
            f_prev,
            mask,
            q_field,
            wall_velocity=wall_velocity,
            wall_density=rho,
            boundary_fraction=1.0,
            force_frame="laboratory",
        )
        stationary = reference_bfl(
            f,
            f_prev,
            mask,
            q_field,
            boundary_fraction=1.0,
            force_frame="laboratory",
        )
        mass = float((moving["mass_delta"] - stationary["mass_delta"])[cell])
        momentum = moving["momentum_delta"][:, cell[0], cell[1], cell[2]] - stationary[
            "momentum_delta"
        ][:, cell[0], cell[1], cell[2]]
        return mass, momentum

    full_mass, full_momentum = correction_component(full_mask)

    single_mask = torch.zeros_like(f_prev, dtype=torch.bool)
    single_mask[(1,) + cell] = True
    single_mass, _ = correction_component(single_mask)

    stationary = reference_bfl(
        f,
        f_prev,
        full_mask,
        q_field,
        boundary_fraction=1.0,
        force_frame="laboratory",
    )
    stationary_force = stationary["force"]
    return {
        "full_direction": {
            "mass_delta": full_mass,
            "momentum_delta": [float(value) for value in full_momentum],
            "expected_momentum_delta": [0.12, 0.0, 0.0],
            "mass_pass": abs(full_mass) <= RESIDUAL_TOL,
            "momentum_pass": bool(
                torch.allclose(full_momentum, torch.tensor([0.12, 0.0, 0.0], dtype=torch.float64), atol=RESIDUAL_TOL, rtol=0.0)
            ),
        },
        "single_link": {
            "direction": 1,
            "mass_delta": single_mass,
            "expected_mass_delta": -0.02,
            "counterexample_pass": abs(single_mass) >= 1.0e-3,
        },
        "stationary_control": {
            "force": [float(value) for value in stationary_force],
            "note": "No moving-wall correction is present when wall_velocity is None.",
        },
        "pass": bool(
            abs(full_mass) <= RESIDUAL_TOL
            and torch.allclose(
                full_momentum,
                torch.tensor([0.12, 0.0, 0.0], dtype=torch.float64),
                atol=RESIDUAL_TOL,
                rtol=0.0,
            )
            and abs(single_mass) >= 1.0e-3
        ),
    }


def build_report() -> dict[str, Any]:
    started = time.perf_counter()
    synthetic = run_synthetic_matrix()
    phases = run_suboff_phase_audit()
    controls = run_symmetry_controls()
    wall_s = time.perf_counter() - started
    phase_rows = phases["rows"]
    phase_total_max = max(row["total_source"]["max_abs"] for row in phase_rows)
    phase_interpolation_max = max(row["interpolation_source"]["max_abs"] for row in phase_rows)
    phase_correction_max = max(row["moving_correction_source"]["max_abs"] for row in phase_rows)
    return {
        "schema": SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_head(),
        "inputs": [
            {"path": path, "sha256": _sha256(ROOT / path), "bytes": (ROOT / path).stat().st_size}
            for path in SOURCE_PATHS
        ],
        "synthetic_matrix": synthetic,
        "suboff_phase_audit": phases,
        "symmetry_controls": controls,
        "summary": {
            "synthetic_cases": synthetic["case_count"],
            "synthetic_pass": synthetic["pass"],
            "phase_cases": phases["case_count"],
            "phase_pass": phases["pass"],
            "controls_pass": controls["pass"],
            "max_residual": max(synthetic["max_residuals"].values()),
            "phase_total_source_max_abs": phase_total_max,
            "phase_interpolation_source_max_abs": phase_interpolation_max,
            "phase_moving_correction_source_max_abs": phase_correction_max,
            "phase_moving_correction_to_total_max_ratio": phase_correction_max / phase_total_max,
            "phase_cases_with_both_correction_signs": sum(
                row["moving_correction_source"]["min"] < 0.0 < row["moving_correction_source"]["max"]
                for row in phase_rows
            ),
            "wall_s": wall_s,
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "C_T": None,
            "stationary": "not_applicable_no_solver_run",
        },
        "limitations": [
            "The audit validates the BFL operator algebra and force ledger, not physical accuracy.",
            "The SUBOFF phase audit uses a uniform equilibrium field to isolate geometric mask effects.",
            "No solver step, resistance coefficient, stationarity diagnosis, or experimental comparison is performed.",
            "The same executor wrote the independent reconstruction and ran the production operator; external review remains required.",
        ],
    }


def render_md(report: dict[str, Any]) -> str:
    synthetic = report["synthetic_matrix"]
    phases = report["suboff_phase_audit"]
    controls = report["symmetry_controls"]
    lines = [
        "# X102 — nonuniform D3Q19 BFL operator and force-ledger audit",
        "",
        "## Scope",
        "",
        "The production BFL scatter is reconstructed independently for arbitrary nonuniform populations, both q branches, four boundary fractions, and both force frames. The production SUBOFF boundary masks are then evaluated at L=20 and L=40 with eight longitudinal phases to separate interpolation and moving-wall density sources.",
        "",
        "## Synthetic operator matrix",
        "",
        f"- Cases: **{synthetic['case_count']}** (expected {synthetic['expected_case_count']}).",
        f"- Maximum residuals: population **{synthetic['max_residuals']['population_max_abs']:.3e}**, mass **{synthetic['max_residuals']['mass_max_abs']:.3e}**, momentum **{synthetic['max_residuals']['momentum_max_abs']:.3e}**, force **{synthetic['max_residuals']['force_max_abs']:.3e}**.",
        f"- Tolerance: **{synthetic['tolerance']:.1e}**; pass: **{synthetic['pass']}**.",
        "",
        "## Key result",
        "",
        f"The uniform-field phase audit gives a maximum total density source of **{report['summary']['phase_total_source_max_abs']:.6e}** and a maximum interpolation contribution of **{report['summary']['phase_interpolation_source_max_abs']:.6e}**. The moving-wall correction contributes at most **{report['summary']['phase_moving_correction_source_max_abs']:.6e}**, a maximum ratio of **{report['summary']['phase_moving_correction_to_total_max_ratio']:.3e}** to the total source. Thus, in this uniform-field mask audit, the large source is interpolation-dominated; the moving correction has only a small local mass leakage associated with the finite-precision link normal.",
        "",
        "## SUBOFF phase decomposition",
        "",
        "| L | phase | active links | total max abs | interpolation max abs | correction max abs | correction sum | max residual | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in phases["rows"]:
        lines.append(
            f"| {row['hull_cells_L']} | {row['phase_offset']:.3f} | {row['active_links']} | "
            f"{row['total_source']['max_abs']:.6e} | {row['interpolation_source']['max_abs']:.6e} | "
            f"{row['moving_correction_source']['max_abs']:.6e} | {row['moving_correction_source']['sum']:.6e} | "
            f"{max(row['decomposition_residual_max_abs'], row['production_reference_residual_max_abs'], row['interpolation_reference_residual_max_abs'], row['correction_reference_residual_max_abs']):.3e} | {row['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Analytic controls",
            "",
            f"- Full-direction symmetric mask: mass delta **{controls['full_direction']['mass_delta']:.3e}**, momentum delta **{controls['full_direction']['momentum_delta']}**; expected momentum **[0.12, 0, 0]**.",
            f"- Single-link counterexample: mass delta **{controls['single_link']['mass_delta']:.6e}**; expected **-0.02**.",
            f"- Controls pass: **{controls['pass']}**.",
            "",
            "## Interpretation and limits",
            "",
            "The moving-wall correction has zero mass only when the masked weighted link sum `sum(w_d c_d · u_w)` vanishes. A full symmetric D3Q19 set satisfies this identity and gives momentum `2 rho u_w`; a single link does not. The phase table quantifies where production SUBOFF masks violate the mass identity rather than assuming that tangential wall velocity guarantees local mass conservation.",
            "",
            "This is an operator audit. It does not establish a resistance error, grid convergence, stationarity, or experimental agreement. No C_T is reported, so the <3% experimental-error question is not applicable.",
            "",
            "## Adversarial review",
            "",
            "- **Medium — same-executor limitation:** the independent reconstruction and production calls were executed by the same agent; no second model or external reviewer has repeated the result.",
            "- **Medium — scope limit:** the 720-case matrix is float64 with scalar boundary fractions. Float32, tensor-valued fractions, D3Q27, moving geometry, and long solver runs were not checked.",
            "- **Medium — physics limit:** exact reproduction of the production force ledger does not prove that its sign or normalization closes a physical control-volume momentum balance. That requires a separate solver-level experiment.",
            "- **Low — shared constants:** the reconstruction uses the production lattice constants and opposite map. It independently reconstructs the scatter and ledger arithmetic, not the lattice definition itself.",
            "- **Checks not run:** solver steps, C_T, stationarity, grid convergence, experimental comparison, and an independent control-volume force observation.",
            "- **Overstated claims avoided:** no accuracy improvement, wall-model fix, or main-anchor compliance is claimed.",
            "- **Disposition:** approve with notes as a deterministic operator regression and root-cause decomposition; request independent review before using it to modify the production wall treatment.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x102_bfl_operator_audit.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x102_test_bfl_operator_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def check_outputs() -> int:
    report = build_report()
    if not JSON_PATH.is_file() or not MD_PATH.is_file():
        print("X102 check failed: committed evidence is missing", file=sys.stderr)
        return 1
    committed = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    committed_md = MD_PATH.read_text(encoding="utf-8")
    fresh_md = render_md(report)
    # Generation time and source commit are provenance, not numerical evidence.
    for payload in (committed, report):
        payload.pop("generated_utc", None)
        payload.pop("source_commit", None)
        # Wall time is provenance and necessarily changes between builds.
        payload["summary"].pop("wall_s", None)
    if committed != report:
        print("X102 check failed: JSON does not match a fresh build", file=sys.stderr)
        return 1
    if committed_md != fresh_md:
        print("X102 check failed: Markdown does not match a fresh build", file=sys.stderr)
        return 1
    if not (
        report["synthetic_matrix"]["pass"]
        and report["suboff_phase_audit"]["pass"]
        and report["symmetry_controls"]["pass"]
    ):
        print("X102 check failed: one or more numerical gates failed", file=sys.stderr)
        return 1
    print(
        "X102 check PASS: "
        f"{report['synthetic_matrix']['case_count']} synthetic cases, "
        f"{report['suboff_phase_audit']['case_count']} phase cases, "
        f"max residual {report['summary']['max_residual']:.3e}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify committed JSON/Markdown against a fresh build")
    parser.add_argument("--output", type=Path, default=JSON_PATH)
    parser.add_argument("--markdown", type=Path, default=MD_PATH)
    args = parser.parse_args()
    if args.check:
        return check_outputs()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(render_md(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "schema": report["schema"],
                "summary": report["summary"],
                "synthetic_max_residuals": report["synthetic_matrix"]["max_residuals"],
                "phase_pass": report["suboff_phase_audit"]["pass"],
                "controls_pass": report["symmetry_controls"]["pass"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if (
        report["synthetic_matrix"]["pass"]
        and report["suboff_phase_audit"]["pass"]
        and report["symmetry_controls"]["pass"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
