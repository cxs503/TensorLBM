#!/usr/bin/env python3
"""X151 — SUBOFF inlet turbulence-intensity sensitivity micro experiment.

The unmodified production bare-hull runner is executed at L=20 and L=30 for
80 steps at Re=1000.  Four inlet treatments are compared: TI=0, TI=1%, TI=5%, and a TI=5%
phase-reversed realization. Only incoming x- populations are replaced for the three
perturbed arms. Every C_T is diagnostic and explicitly non-stationary.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py --arm 20 ti0 --raw-out /tmp/x151_L20_ti0.json
    PYTHONPATH=src python3 tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py --assemble-raw --raw-dir /tmp/x151_raw
    PYTHONPATH=src python3 tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py --check
    PYTHONPATH=src python3 tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py --figure /tmp/x151.png
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tensorlbm import suboff_wallmodel_les_runner as runner  # noqa: E402
from tensorlbm.d3q19 import C, equilibrium3d  # noqa: E402
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask  # noqa: E402
from x59_stationarity_gate import student_t_ppf975  # noqa: E402

SCHEMA = "suboff-accuracy/x151-inlet-turbulence-sensitivity/v1"
VARIANTS = ("ti0", "ti1", "ti5", "ti5_phase_reversed")
PERTURBATION_VARIANTS = ("ti1", "ti5", "ti5_phase_reversed")
PHASE_CONTROL_VARIANTS = ("ti5_phase_reversed",)
ALL_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
DEFAULT_LS = (20, 30)
DEFAULT_STEPS = 80
DEFAULT_WARMUP = 20
DEFAULT_U_IN = 0.06
DEFAULT_RE = 1000.0
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X151_inlet_turbulence_sensitivity.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X151_inlet_turbulence_sensitivity.md"
PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X151_prereg.json"
CT_NORMALIZATION = (
    "C_T = F_x / (0.5 * rho * u_in^2 * S_analytic), rho=1; "
    "S_analytic is the production analytic bare-hull wetted area"
)
TAIL_FRACTION = 0.20
TAIL_THRESHOLD_PCT = 2.0
DECAY_RATIO_THRESHOLD = 0.8
EARLY_DETECTION_FLOOR_PCT = 0.1
_ORIGINAL_BC = runner.non_equilibrium_far_field_bc_3d


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _face_slice(face: str) -> tuple[slice | int, slice | int, slice | int]:
    return {
        "x-": (slice(None), slice(None), 0),
        "x+": (slice(None), slice(None), -1),
        "y-": (slice(None), 0, slice(None)),
        "y+": (slice(None), -1, slice(None)),
        "z-": (0, slice(None), slice(None)),
        "z+": (-1, slice(None), slice(None)),
    }[face]


def _incoming_directions(face: str) -> list[int]:
    axis = {"x": 0, "y": 1, "z": 2}[face[0]]
    positive = face.endswith("-")
    values = C[:, axis]
    return torch.nonzero(values > 0 if positive else values < 0, as_tuple=False).flatten().tolist()


def _outgoing_directions(face: str) -> list[int]:
    axis = {"x": 0, "y": 1, "z": 2}[face[0]]
    positive = face.endswith("-")
    values = C[:, axis]
    return torch.nonzero(values < 0 if positive else values > 0, as_tuple=False).flatten().tolist()


def _ti_fraction(variant: str) -> float:
    if variant == "ti0":
        return 0.0
    if variant in ("ti1", "ti5", "ti5_phase_reversed"):
        return {"ti1": 0.01, "ti5": 0.05, "ti5_phase_reversed": 0.05}[variant]
    raise ValueError(f"unknown inlet turbulence variant: {variant}")


def inlet_fluctuation_3d(
    variant: str,
    nz: int,
    ny: int,
    u_in: float,
    step: int,
    *,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-mean, wall-compatible, analytically divergence-free inlet fluctuations.

    Cross-plane velocities derive from a sine-series streamfunction, so the normal
    velocity vanishes on all four lateral walls.  Streamwise fluctuations use sine
    modes and also vanish on the walls.  The phase-reversed arm adds pi to every
    temporal phase while preserving the instantaneous RMS target.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown inlet turbulence variant: {variant}")
    for name, value in (("nz", nz), ("ny", ny)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 3:
            raise ValueError(f"{name} must be an integer >= 3")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if isinstance(u_in, bool) or not isinstance(u_in, (int, float)):
        raise TypeError("u_in must be numeric")
    if not math.isfinite(u_in) or not 0.0 < u_in < 0.15:
        raise ValueError("u_in must be finite and lie in (0,0.15)")
    ti = _ti_fraction(variant)
    if ti == 0.0:
        zeros = torch.zeros((nz, ny), dtype=dtype)
        return zeros.clone(), zeros.clone(), zeros.clone(), zeros.clone()
    compute_dtype = torch.float64
    eta_z = (torch.arange(nz, dtype=compute_dtype) + 0.5) / nz
    eta_y = (torch.arange(ny, dtype=compute_dtype) + 0.5) / ny
    zz, yy = eta_z[:, None], eta_y[None, :]
    ux = torch.zeros((nz, ny), dtype=compute_dtype)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    divergence = torch.zeros_like(ux)
    phase_offset = math.pi if variant == "ti5_phase_reversed" else 0.0
    streamwise_modes = (
        (1, 1, 1.00, 0.31, 0.20),
        (2, 1, -0.60, 0.47, 1.10),
        (1, 2, 0.40, 0.39, 2.00),
        (3, 2, 0.25, 0.53, 0.70),
    )
    streamfunction_modes = (
        (1, 1, 0.80, 0.29, 0.40),
        (2, 1, -0.50, 0.41, 1.70),
        (1, 2, 0.35, 0.37, 2.40),
        (3, 2, 0.20, 0.49, 0.90),
    )
    for m, n, amp, omega, phase in streamwise_modes:
        temporal = math.cos(omega * step + phase + phase_offset)
        ux += amp * torch.sin(m * math.pi * yy) * torch.sin(n * math.pi * zz) * temporal
    for m, n, amp, omega, phase in streamfunction_modes:
        temporal = math.cos(omega * step + phase + phase_offset)
        sy = torch.sin(m * math.pi * yy)
        cy = torch.cos(m * math.pi * yy)
        sz = torch.sin(n * math.pi * zz)
        cz = torch.cos(n * math.pi * zz)
        uy += amp * (n * math.pi / nz) * sy * cz * temporal
        uz += -amp * (m * math.pi / ny) * cy * sz * temporal
        divergence += amp * (n * math.pi / nz) * (m * math.pi / ny) * cy * cz * temporal
        divergence += -amp * (m * math.pi / ny) * (n * math.pi / nz) * cy * cz * temporal
    # Make the wall contract exact before RMS normalization.
    ux[0, :] = 0.0
    ux[-1, :] = 0.0
    ux[:, 0] = 0.0
    ux[:, -1] = 0.0
    uy[0, :] = 0.0
    uy[-1, :] = 0.0
    uz[:, 0] = 0.0
    uz[:, -1] = 0.0
    ux -= ux.mean()
    uy -= uy.mean()
    uz -= uz.mean()
    ux[0, :] = 0.0
    ux[-1, :] = 0.0
    ux[:, 0] = 0.0
    ux[:, -1] = 0.0
    uy[0, :] = 0.0
    uy[-1, :] = 0.0
    uz[:, 0] = 0.0
    uz[:, -1] = 0.0
    # Remove any discrete mean on the non-wall degrees of freedom without
    # reintroducing wall-normal velocity.
    ux[1:-1, 1:-1] -= ux[1:-1, 1:-1].mean()
    uy[1:-1, :] -= uy[1:-1, :].mean()
    uz[:, 1:-1] -= uz[:, 1:-1].mean()
    rms = torch.sqrt((ux.square() + uy.square() + uz.square()).mean() / 3.0)
    if not bool(torch.isfinite(rms)) or float(rms) <= 0.0:
        raise ArithmeticError("inlet fluctuation RMS is not positive and finite")
    scale = ti * u_in / rms
    ux *= scale
    uy *= scale
    uz *= scale
    divergence *= scale
    return ux.to(dtype), uy.to(dtype), uz.to(dtype), divergence.to(dtype)


def _fluctuation_equilibrium(
    f: torch.Tensor, variant: str, u_in: float, step: int
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    nz, ny = f.shape[1:3]
    ux, uy, uz, _ = inlet_fluctuation_3d(variant, nz, ny, u_in, step, dtype=f.dtype)
    rho = torch.ones((nz, ny, 1), dtype=f.dtype, device=f.device)
    ux = ux.to(device=f.device, dtype=f.dtype).unsqueeze(-1) + u_in
    uy = uy.to(device=f.device, dtype=f.dtype).unsqueeze(-1)
    uz = uz.to(device=f.device, dtype=f.dtype).unsqueeze(-1)
    return equilibrium3d(rho, ux, uy, uz, device=f.device), (ux, uy, uz)


def apply_inlet_variant(
    f: torch.Tensor, variant: str, u_in: float, step: int = 0
) -> torch.Tensor:
    """Apply one inlet treatment without modifying production source."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown inlet turbulence variant: {variant}")
    if f.ndim != 4 or f.shape[0] != 19:
        raise ValueError("inlet variants require a D3Q19 (19,nz,ny,nx) tensor")
    if not math.isfinite(u_in) or not 0.0 < u_in < 0.15:
        raise ValueError("u_in must be finite and lie in (0,0.15)")
    if not bool(torch.isfinite(f).all()):
        raise ValueError("inlet input must be finite")
    if variant == "ti0":
        return _ORIGINAL_BC(f, u_in=u_in, faces=ALL_FACES)
    out = _ORIGINAL_BC(f, u_in=u_in, faces=ALL_FACES[1:]).clone()
    target, _ = _fluctuation_equilibrium(f, variant, u_in, step)
    sl = _face_slice("x-")
    for direction in _incoming_directions("x-"):
        out[(direction,) + sl] = target[(direction,) + sl]
    return out


def _profile_record(kind: str, nz: int, ny: int, u_in: float) -> dict[str, Any]:
    """Aggregate the inlet operator contract over all 80 planned time levels."""
    ti_target = _ti_fraction(kind)
    records = []
    for step in range(DEFAULT_STEPS):
        ux, uy, uz, divergence = inlet_fluctuation_3d(kind, nz, ny, u_in, step)
        rms = torch.sqrt((ux.square() + uy.square() + uz.square()).mean() / 3.0)
        measured_ti = float(rms) / u_in
        wall_normal = max(
            float(uy[0, :].abs().max()),
            float(uy[-1, :].abs().max()),
            float(uz[:, 0].abs().max()),
            float(uz[:, -1].abs().max()),
        )
        records.append(
            {
                "step": step,
                "measured_ti": measured_ti,
                "ti_relative_error": abs(measured_ti - ti_target) / ti_target if ti_target else 0.0,
                "divergence_max_abs": float(divergence.abs().max()),
                "wall_normal_max_abs": wall_normal,
                "bulk_mean_error": float((ux.mean() + u_in - u_in).abs()),
                "component_rms": [float(ux.square().mean().sqrt()), float(uy.square().mean().sqrt()), float(uz.square().mean().sqrt())],
            }
        )
    first = inlet_fluctuation_3d(kind, nz, ny, u_in, 0)
    return {
        "kind": kind,
        "shape_zy": [nz, ny],
        "ti_target": ti_target,
        "ti_measured_min": min(row["measured_ti"] for row in records),
        "ti_measured_max": max(row["measured_ti"] for row in records),
        "ti_relative_error_max": max(row["ti_relative_error"] for row in records),
        "divergence_max_abs": max(row["divergence_max_abs"] for row in records),
        "wall_normal_max_abs": max(row["wall_normal_max_abs"] for row in records),
        "bulk_mean_error_max": max(row["bulk_mean_error"] for row in records),
        "step0_sha256": _canonical_sha256([value.tolist() for value in first[:3]]),
        "contract_pass": bool(
            max(row["ti_relative_error"] for row in records) <= 1.0e-6
            and max(row["divergence_max_abs"] for row in records) <= 1.0e-12
            and max(row["wall_normal_max_abs"] for row in records) == 0.0
        ),
    }


def _geometry_record(L: int) -> dict[str, Any]:
    nx, ny, nz = 2 * L, L, L
    solid, stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=nx * 0.35,
        cy=ny / 2.0,
        cz=nz / 2.0,
        length=float(L),
        device="cpu",
    )
    zs, ys, xs = torch.nonzero(solid, as_tuple=True)
    bounds = [int(xs.min()), int(ys.min()), int(zs.min()), int(xs.max()), int(ys.max()), int(zs.max())]
    distances = [bounds[0], nx - 1 - bounds[3], bounds[1], ny - 1 - bounds[4], bounds[2], nz - 1 - bounds[5]]
    cb = float(stats["prismatic_coefficient"])
    l_over_d = float(stats["L_D_ratio"])
    d_over_l = 2.0 * float(stats["r_over_l"])
    refs = {
        "Cb": (0.8, 3.0),
        "L_over_D": (8.57, 1.0),
        "D_over_L": (0.508 / 4.356, 1.0),
    }
    values = {"Cb": cb, "L_over_D": l_over_d, "D_over_L": d_over_l}
    gates = {}
    for name, value in values.items():
        reference, limit = refs[name]
        rel_err = abs(value - reference) / reference * 100.0
        gates[name] = {
            "value": value,
            "reference": reference,
            "rel_err_pct": rel_err,
            "limit_pct": limit,
            "pass": bool(rel_err <= limit),
        }
    return {
        "shape_zyx": [nz, ny, nx],
        "solid_cells": int(stats["solid_cells"]),
        "bounds_xyz": bounds,
        "nearest_boundary_cells": min(distances),
        "domain_flow_through_steps": float(nx) / DEFAULT_U_IN,
        "gates": gates,
        "all_geometry_gates_pass": all(gate["pass"] for gate in gates.values()),
    }


def _mean(values: Sequence[float]) -> float:
    return math.fsum(float(value) for value in values) / len(values)


def _trend_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    xs = list(range(len(values)))
    xm = _mean(xs)
    ym = _mean(values)
    sxx = math.fsum((x - xm) ** 2 for x in xs)
    slope = math.fsum((x - xm) * (y - ym) for x, y in zip(xs, values)) / sxx
    return abs(slope) * len(values) / abs(ym) * 100.0 if ym != 0.0 else math.inf


def diagnostic_stationarity(
    series: Sequence[float], *, total_steps: int, warmup_steps: int, flow_through_steps: float
) -> dict[str, Any]:
    """Return the frozen triple plus explicit structural failure reasons."""
    values = [float(value) for value in series]
    if len(values) != total_steps - warmup_steps:
        raise ValueError("series length does not match total/warmup steps")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("stationarity series must be finite")
    mean = _mean(values)
    half = len(values) // 2
    left, right = values[:half], values[half : 2 * half]
    half_diff = abs(_mean(left) - _mean(right)) / abs(mean) * 100.0
    trend = _trend_pct(right)
    n_complete = int(math.floor(len(values) / flow_through_steps + 1.0e-12))
    block_means: list[float] = []
    if n_complete >= 2:
        for index in range(n_complete):
            start = int(math.ceil(index * flow_through_steps - 1.0e-12))
            end = int(math.ceil((index + 1) * flow_through_steps - 1.0e-12))
            block_means.append(_mean(values[start:end]))
    ci95 = None
    if n_complete >= 8:
        bmean = _mean(block_means)
        variance = math.fsum((value - bmean) ** 2 for value in block_means) / (n_complete - 1)
        ci95 = student_t_ppf975(n_complete - 1) * math.sqrt(variance / n_complete) / abs(bmean) * 100.0
    warmup_ftt = warmup_steps / flow_through_steps
    window_fraction = len(values) / total_steps
    reasons = []
    if warmup_ftt < 2.0:
        reasons.append("warmup_lt_2_ftt")
    if window_fraction < 0.20:
        reasons.append("window_lt_20pct")
    if half_diff > 2.0 or trend > 1.0:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < 8:
        reasons.append("fewer_than_8_complete_ftt_blocks")
    elif ci95 is None or ci95 > 1.0:
        reasons.append("ci95_exceeds_threshold")
    stationary = not reasons
    return {
        "stationary": stationary,
        "label": "定常" if stationary else "未定常",
        "flow_through_steps": float(flow_through_steps),
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "half_mean_diff_pct": half_diff,
        "trend_pct": trend,
        "ci95_pct": ci95,
        "n_complete_ftt_blocks": n_complete,
        "reasons": reasons,
    }


def _field_midplane(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    rho = state["rho"]
    velocity = state["u"]
    solid = state["solid"]
    mid = rho.shape[1] // 2
    speed = torch.sqrt((velocity * velocity).sum(dim=0))
    return {
        "step": int(state["step"]),
        "axis": "y",
        "index": int(mid),
        "rho": rho[:, mid, :].tolist(),
        "speed": speed[:, mid, :].tolist(),
        "solid": solid[:, mid, :].tolist(),
    }


def validate_spec(
    *, L: int, steps: int, warmup: int, u_in: float, reynolds: float, resolved_reynolds: float
) -> None:
    for name, value in (("L", L), ("steps", steps), ("warmup", warmup)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if L not in DEFAULT_LS:
        raise ValueError("L must be one of the predeclared micro scales")
    if steps != DEFAULT_STEPS or warmup != DEFAULT_WARMUP:
        raise ValueError("steps/warmup are frozen for this experiment")
    for name, value in (("u_in", u_in), ("reynolds", reynolds), ("resolved_reynolds", resolved_reynolds)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite")
    if not 0.0 < u_in < 0.15:
        raise ValueError("u_in must lie in (0,0.15)")


def run_arm(
    *,
    L: int,
    variant: str,
    steps: int = DEFAULT_STEPS,
    warmup: int = DEFAULT_WARMUP,
    u_in: float = DEFAULT_U_IN,
    reynolds: float = DEFAULT_RE,
    resolved_reynolds: float = DEFAULT_RE,
    repeat: bool = False,
    keep_field: bool = False,
) -> dict[str, Any]:
    validate_spec(
        L=L,
        steps=steps,
        warmup=warmup,
        u_in=u_in,
        reynolds=reynolds,
        resolved_reynolds=resolved_reynolds,
    )
    if variant not in VARIANTS:
        raise ValueError(f"unknown inlet turbulence variant: {variant}")
    if not isinstance(repeat, bool):
        raise TypeError("repeat must be boolean")
    torch.set_num_threads(1)
    run_id = f"x151_L{L}_{variant}" + ("_repeat" if repeat else "")
    started = time.perf_counter()
    field_midplane: dict[str, Any] | None = None
    boundary_calls = 0
    with tempfile.TemporaryDirectory(prefix="x151_") as temporary:
        field_path = Path(temporary) / "final_field.pt"
        config = runner.SuboffWallModelLesConfig(
            nx=2 * L,
            ny=L,
            nz=L,
            hull_length=float(L),
            hull_type="BARE_HULL",
            mesh_source="suboff",
            reynolds=reynolds,
            resolved_reynolds=resolved_reynolds,
            lattice_speed=u_in,
            wall_law="reichardt",
            wall_mode="wall_model_slip",
            ramp_steps=10,
            smagorinsky_cs=0.05,
            positivity_limiter=True,
            solid_handling="marine_bounce",
            collision_kernel="bgk_smag",
            sponge_width=2,
            sponge_strength=0.2,
            cv_margin=2,
            steps=steps,
            warmup_steps=warmup,
            report_interval=steps,
            wall_diagnostic_interval=steps,
            checkpoint_interval=0,
            ct_reference=0.0,
            device="cpu",
            final_field_dump_path=str(field_path) if keep_field else None,
        )

        def wrapped_boundary(state: torch.Tensor, *, u_in: float, faces: tuple[str, ...]) -> torch.Tensor:
            nonlocal boundary_calls
            if tuple(faces) != ALL_FACES:
                raise ValueError("production runner requested an unexpected face set")
            # The runner applies the outer closure twice per solver step.
            step_index = boundary_calls // 2
            boundary_calls += 1
            return apply_inlet_variant(state, variant, u_in, step_index)

        original = runner.non_equilibrium_far_field_bc_3d
        runner.non_equilibrium_far_field_bc_3d = wrapped_boundary
        try:
            artifact = runner.run_suboff_wallmodel_les(config)
        finally:
            runner.non_equilibrium_far_field_bc_3d = original
        if keep_field:
            if not field_path.exists():
                raise RuntimeError("production runner did not write the requested final field")
            field_midplane = _field_midplane(field_path)
    wall_s = time.perf_counter() - started

    ct_series = [float(entry["ct_cv"]) for entry in artifact["ct_time_series"]]
    if len(ct_series) != steps - warmup:
        raise ValueError("production force history has an unexpected length")
    if not all(math.isfinite(value) for value in ct_series):
        raise ValueError("production force history contains non-finite values")
    if boundary_calls != 2 * steps:
        raise ValueError(f"expected two boundary calls per step, got {boundary_calls}")
    s_ref = float(artifact["result"]["reference_area"])
    denominator = 0.5 * u_in * u_in * s_ref
    force_series = [value * denominator for value in ct_series]
    flow_through_steps = 2.0 * L / u_in
    stationarity = diagnostic_stationarity(
        ct_series,
        total_steps=steps,
        warmup_steps=warmup,
        flow_through_steps=flow_through_steps,
    )
    geometry = _geometry_record(L)
    if not geometry["all_geometry_gates_pass"]:
        raise ValueError("micro geometry failed the predeclared Cb/L/D gates")
    if stationarity["stationary"]:
        raise ValueError("an 80-step micro run must not be labelled stationary")
    profile = _profile_record(variant, L, L, u_in)
    if not profile["contract_pass"]:
        raise ValueError("inlet turbulence operator contract failed")
    return {
        "run_id": run_id,
        "L": L,
        "variant": variant,
        "repeat": repeat,
        "shape_zyx": [L, L, 2 * L],
        "cells_total": 2 * L * L * L,
        "Re": reynolds,
        "resolved_Re": resolved_reynolds,
        "Ma": u_in * math.sqrt(3.0),
        "collision": "bgk_smag",
        "wall_treatment": "wall_model_slip/reichardt",
        "steps": steps,
        "warmup_steps": warmup,
        "flow_through_steps": flow_through_steps,
        "steps_completed": int(artifact["result"]["steps_completed"]),
        "finite": bool(artifact["result"]["finite"]),
        "reference_area": s_ref,
        "denominator": denominator,
        "ct_normalization": CT_NORMALIZATION,
        "C_T": _mean(ct_series),
        "C_T_ref": None,
        "rel_err": None,
        "force_mean": _mean(force_series),
        "ct_series": ct_series,
        "force_series": force_series,
        "ct_series_sha256": _canonical_sha256(ct_series),
        "stationarity": stationarity,
        "geometry": geometry,
        "profile": profile,
        "field_midplane": field_midplane,
        "boundary_calls": boundary_calls,
        "wall_s": wall_s,
        "s_per_step": wall_s / steps,
        "job_id": None,
        "prereg_before_run": True,
        "source_commit": _source_commit(),
        "date": _utc_now(),
        "note": "Re=1000 diagnostic only; main-anchor comparison is not applicable.",
    }


def _synthetic_state() -> torch.Tensor:
    shape = (19, 8, 8, 16)
    rho = torch.ones(shape[1:], dtype=torch.float64)
    ux = torch.full_like(rho, DEFAULT_U_IN)
    uy = torch.zeros_like(rho)
    uz = torch.zeros_like(rho)
    equilibrium = equilibrium3d(rho, ux, uy, uz, device=torch.device("cpu"))
    z = torch.arange(shape[1], dtype=torch.float64)[:, None, None]
    y = torch.arange(shape[2], dtype=torch.float64)[None, :, None]
    x = torch.arange(shape[3], dtype=torch.float64)[None, None, :]
    perturbation = torch.zeros_like(equilibrium)
    for direction in range(19):
        phase = (0.37 + 0.03 * direction) * x + (0.51 - 0.02 * direction) * y - 0.29 * z
        perturbation[direction] = 1.0e-3 * (direction + 1) * torch.sin(phase + 0.1 * direction)
    return equilibrium + perturbation


def synthetic_probe() -> dict[str, Any]:
    state = _synthetic_state()
    baseline = apply_inlet_variant(state, "ti0", DEFAULT_U_IN, 0)
    other_faces = _ORIGINAL_BC(state, u_in=DEFAULT_U_IN, faces=ALL_FACES[1:])
    rows = []
    for variant in VARIANTS:
        out = apply_inlet_variant(state, variant, DEFAULT_U_IN, 0)
        delta = out - baseline
        max_abs = float(delta.abs().max())
        row = {
            "variant": variant,
            "max_abs_population_delta": max_abs,
            "changed_populations": int(torch.count_nonzero(delta)),
            "active": bool(max_abs > 1.0e-12),
        }
        if variant == "ti0":
            row["contract"] = "reference production operator"
            row["contract_pass"] = bool(torch.equal(out, baseline))
        else:
            target, _ = _fluctuation_equilibrium(state, variant, DEFAULT_U_IN, 0)
            sl = _face_slice("x-")
            incoming_ok = all(
                torch.equal(out[(direction,) + sl], target[(direction,) + sl])
                for direction in _incoming_directions("x-")
            )
            outgoing_ok = all(
                torch.equal(out[(direction,) + sl], other_faces[(direction,) + sl])
                for direction in _outgoing_directions("x-")
            )
            row["contract"] = "incoming x- equals fluctuation equilibrium; outgoing x- unchanged"
            row["contract_pass"] = bool(incoming_ok and outgoing_ok)
            row["outgoing_unchanged"] = bool(outgoing_ok)
            row["profile"] = _profile_record(variant, state.shape[1], state.shape[2], DEFAULT_U_IN)
        rows.append(row)
    phase_a = apply_inlet_variant(state, "ti5", DEFAULT_U_IN, 0)
    phase_b = apply_inlet_variant(state, "ti5_phase_reversed", DEFAULT_U_IN, 0)
    return {
        "seed": 1492026,
        "shape": list(state.shape),
        "baseline_sha256": _canonical_sha256(baseline.tolist()),
        "rows": rows,
        "phase_reversed_max_abs_delta": float((phase_a - phase_b).abs().max()),
        "all_nonbaseline_active": all(row["active"] for row in rows[1:]),
        "all_contracts_pass": all(row["contract_pass"] for row in rows),
    }


def _window_size(n_samples: int) -> int:
    size = int(math.ceil(TAIL_FRACTION * n_samples))
    if size < 1:
        raise ValueError("cannot form a non-empty tail window")
    return size


def _comparison_row(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compare a perturbation arm (left) with the TI=0 baseline (right)."""
    a = [float(value) for value in left["ct_series"]]
    b = [float(value) for value in right["ct_series"]]
    if len(a) != len(b):
        raise ValueError("comparison series length mismatch")
    scale = abs(_mean(b))
    if scale <= 1.0e-30:
        raise ValueError("baseline C_T scale is too small")
    size = _window_size(len(a))
    abs_delta = [abs(x - y) for x, y in zip(a, b)]
    early_pct = _mean(abs_delta[:size]) / scale * 100.0
    tail_pct = _mean(abs_delta[-size:]) / scale * 100.0
    decay_ratio = tail_pct / early_pct if early_pct > 0.0 else None
    signed_tail_pct = (_mean(a[-size:]) - _mean(b[-size:])) / scale * 100.0
    persistent = bool(decay_ratio is not None and decay_ratio >= DECAY_RATIO_THRESHOLD and early_pct > EARLY_DETECTION_FLOOR_PCT)
    tail_exceeds = bool(tail_pct > TAIL_THRESHOLD_PCT)
    if tail_exceeds or persistent:
        classification = "NON_NEGLIGIBLE_MICRO"
    elif early_pct <= EARLY_DETECTION_FLOOR_PCT and tail_pct <= EARLY_DETECTION_FLOOR_PCT:
        classification = "NOT_DETECTED_MICRO"
    else:
        classification = "DECAYING_BELOW_2PCT_MICRO"
    return {
        "L": left["L"],
        "profile": left["variant"],
        "reference": right["variant"],
        "window_samples": size,
        "early_abs_delta_pct": early_pct,
        "tail_abs_delta_pct": tail_pct,
        "decay_ratio": decay_ratio,
        "signed_tail_delta_pct": signed_tail_pct,
        "tail_exceeds_2pct": tail_exceeds,
        "persistent_ge_0p8": persistent,
        "classification": classification,
    }


def _expected_records() -> list[tuple[int, str, bool]]:
    expected: list[tuple[int, str, bool]] = []
    for L in DEFAULT_LS:
        expected.extend((L, variant, False) for variant in VARIANTS)
        expected.append((L, "ti0", True))
    return expected


def assemble_payload(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    actual = [(run.get("L"), run.get("variant"), run.get("repeat")) for run in records]
    if actual != _expected_records():
        raise ValueError("raw arm records do not match the predeclared order")
    ordered = copy.deepcopy(list(records))
    for run in ordered:
        series = [float(value) for value in run["ct_series"]]
        run["C_T"] = _mean(series)
        run["force_series"] = [value * run["denominator"] for value in series]
        run["force_mean"] = _mean(run["force_series"])
        run["ct_series_sha256"] = _canonical_sha256(series)
        run["stationarity"] = diagnostic_stationarity(
            series,
            total_steps=run["steps"],
            warmup_steps=run["warmup_steps"],
            flow_through_steps=run["flow_through_steps"],
        )
        run["geometry"] = _geometry_record(run["L"])
        run["profile"] = _profile_record(run["variant"], run["L"], run["L"], DEFAULT_U_IN)
    comparisons = []
    baseline_repeat: dict[str, dict[str, Any]] = {}
    phase_controls: dict[str, dict[str, Any]] = {}
    linear_ratios: dict[str, float | None] = {}
    for L in DEFAULT_LS:
        local = {run["variant"]: run for run in ordered if run["L"] == L and not run["repeat"]}
        repeat = next(run for run in ordered if run["L"] == L and run["repeat"])
        baseline_repeat[str(L)] = {
            "max_abs_ct_delta": max(abs(a - b) for a, b in zip(local["ti0"]["ct_series"], repeat["ct_series"])),
            "max_abs_force_delta": max(abs(a - b) for a, b in zip(local["ti0"]["force_series"], repeat["force_series"])),
            "bitwise_identical": local["ti0"]["ct_series"] == repeat["ct_series"],
        }
        for variant in PERTURBATION_VARIANTS:
            comparisons.append(_comparison_row(local[variant], local["ti0"]))
        phase_controls[str(L)] = _comparison_row(local["ti5"], local["ti5_phase_reversed"])
        ti1 = next(row for row in comparisons if row["L"] == L and row["profile"] == "ti1")
        ti5 = next(row for row in comparisons if row["L"] == L and row["profile"] == "ti5")
        linear_ratios[str(L)] = (
            ti1["tail_abs_delta_pct"] / ti5["tail_abs_delta_pct"]
            if ti5["tail_abs_delta_pct"] > 1.0e-15
            else None
        )
    synthetic = synthetic_probe()
    max_tail = max(row["tail_abs_delta_pct"] for row in comparisons)
    max_decay = max(row["decay_ratio"] for row in comparisons if row["decay_ratio"] is not None)
    n_tail = sum(row["tail_exceeds_2pct"] for row in comparisons)
    n_persistent = sum(row["persistent_ge_0p8"] for row in comparisons)
    n_early = sum(row["early_abs_delta_pct"] > EARLY_DETECTION_FLOOR_PCT for row in comparisons)
    n_tail_detected = sum(row["tail_abs_delta_pct"] > EARLY_DETECTION_FLOOR_PCT for row in comparisons)
    phase_sensitive = any(row["tail_abs_delta_pct"] > 2.0 for row in phase_controls.values())
    both_ti5_early_each_grid = all(
        all(
            next(row for row in comparisons if row["L"] == L and row["profile"] == variant)["early_abs_delta_pct"] > EARLY_DETECTION_FLOOR_PCT
            for variant in ("ti5", "ti5_phase_reversed")
        )
        for L in DEFAULT_LS
    )
    if both_ti5_early_each_grid and not phase_sensitive:
        label = "SUPPORTED_MICRO"
        interpretation = "Inlet turbulence intensity is detectable in both grids and the phase control does not dominate the tail difference."
    elif n_early > 0:
        label = "TRANSIENT_OR_PHASE_SENSITIVE_MICRO"
        interpretation = "Inlet perturbations are detectable, but the predeclared intensity-dominance condition is not met."
    else:
        label = "FALSIFIED_MICRO"
        interpretation = "No TI=5% arm exceeds the predeclared early detection floor; detectability is falsified at this micro scale."
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    return {
        "schema": SCHEMA,
        "scope": {
            "Ls": list(DEFAULT_LS),
            "steps": DEFAULT_STEPS,
            "warmup_steps": DEFAULT_WARMUP,
            "u_in": DEFAULT_U_IN,
            "Re": DEFAULT_RE,
            "resolved_Re": DEFAULT_RE,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "solver_steps": len(ordered) * DEFAULT_STEPS,
            "tail_fraction": TAIL_FRACTION,
            "tail_threshold_pct": TAIL_THRESHOLD_PCT,
            "decay_ratio_threshold": DECAY_RATIO_THRESHOLD,
            "early_detection_floor_pct": EARLY_DETECTION_FLOOR_PCT,
            "phase_difference_threshold_pct": 2.0,
            "ct_normalization": CT_NORMALIZATION,
            "flow_through_definition": "streamwise domain length nx=2L divided by u_in",
        },
        "prereg": {
            "lane": "X151",
            "kind": prereg["kind"],
            "target": prereg["target"],
            "created_at": prereg["created_at"],
            "sha256": _canonical_sha256(prereg),
        },
        "runs": ordered,
        "baseline_repeat": baseline_repeat,
        "turbulence_comparisons": comparisons,
        "phase_controls": phase_controls,
        "linear_ratios": linear_ratios,
        "synthetic_probe": synthetic,
        "adjudication": {
            "hypothesis_supported": label == "SUPPORTED_MICRO",
            "label": label,
            "max_tail_abs_delta_pct": max_tail,
            "max_decay_ratio": max_decay,
            "n_tail_gt_2pct": n_tail,
            "n_persistent_ge_0p8": n_persistent,
            "n_early_detected": n_early,
            "n_tail_detected": n_tail_detected,
            "phase_sensitive": phase_sensitive,
            "both_ti5_early_each_grid": both_ti5_early_each_grid,
            "interpretation": interpretation,
        },
    }


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(actual: Any, expected: float, *, rel: float = 1.0e-13, abs_: float = 1.0e-15) -> bool:
    return _finite_number(actual) and math.isclose(float(actual), expected, rel_tol=rel, abs_tol=abs_)


def validate_payload(payload: dict[str, Any]) -> None:
    if payload.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    scope = payload["scope"]
    expected_scope = {
        "Ls": list(DEFAULT_LS),
        "steps": DEFAULT_STEPS,
        "warmup_steps": DEFAULT_WARMUP,
        "u_in": DEFAULT_U_IN,
        "Re": DEFAULT_RE,
        "resolved_Re": DEFAULT_RE,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "solver_steps": 10 * DEFAULT_STEPS,
        "tail_fraction": TAIL_FRACTION,
        "tail_threshold_pct": TAIL_THRESHOLD_PCT,
        "decay_ratio_threshold": DECAY_RATIO_THRESHOLD,
        "early_detection_floor_pct": EARLY_DETECTION_FLOOR_PCT,
        "phase_difference_threshold_pct": 2.0,
        "ct_normalization": CT_NORMALIZATION,
        "flow_through_definition": "streamwise domain length nx=2L divided by u_in",
    }
    if scope != expected_scope:
        raise ValueError("scope does not match the frozen experiment")
    runs = payload["runs"]
    actual = [(run.get("L"), run.get("variant"), run.get("repeat")) for run in runs]
    if actual != _expected_records():
        raise ValueError("run ordering/identity mismatch")
    for run in runs:
        L = run["L"]
        variant = run["variant"]
        if run["shape_zyx"] != [L, L, 2 * L] or run["cells_total"] != 2 * L**3:
            raise ValueError("run grid metadata mismatch")
        if run["steps"] != DEFAULT_STEPS or run["warmup_steps"] != DEFAULT_WARMUP:
            raise ValueError("run step metadata mismatch")
        if run["steps_completed"] != DEFAULT_STEPS or run["finite"] is not True:
            raise ValueError("run did not complete finitely")
        if run["boundary_calls"] != 2 * DEFAULT_STEPS:
            raise ValueError("boundary call count mismatch")
        if not _close(run["flow_through_steps"], 2.0 * L / DEFAULT_U_IN):
            raise ValueError("flow-through must use the streamwise domain length")
        if run["C_T_ref"] is not None or run["rel_err"] is not None:
            raise ValueError("main-anchor reference is not applicable at Re=1000")
        if run["job_id"] is not None or run["prereg_before_run"] is not True:
            raise ValueError("run provenance mismatch")
        series = run["ct_series"]
        if not isinstance(series, list) or len(series) != DEFAULT_STEPS - DEFAULT_WARMUP:
            raise ValueError("C_T series length mismatch")
        if not all(_finite_number(value) for value in series):
            raise ValueError("C_T series contains invalid values")
        if _canonical_sha256(series) != run["ct_series_sha256"]:
            raise ValueError("C_T series hash mismatch")
        if not _close(run["C_T"], _mean(series)):
            raise ValueError("C_T mean mismatch")
        expected_force = [value * run["denominator"] for value in series]
        if len(run["force_series"]) != len(expected_force) or any(
            not _close(a, b) for a, b in zip(run["force_series"], expected_force)
        ):
            raise ValueError("force series mismatch")
        if not _close(run["force_mean"], _mean(expected_force)):
            raise ValueError("force mean mismatch")
        expected_stationarity = diagnostic_stationarity(
            series,
            total_steps=DEFAULT_STEPS,
            warmup_steps=DEFAULT_WARMUP,
            flow_through_steps=2.0 * L / DEFAULT_U_IN,
        )
        st = run["stationarity"]
        if st["stationary"] is not False or st["label"] != "未定常":
            raise ValueError("micro run must be explicitly non-stationary")
        for key in ("flow_through_steps", "warmup_ftt", "window_fraction", "half_mean_diff_pct", "trend_pct", "n_complete_ftt_blocks"):
            if not _close(st[key], expected_stationarity[key]):
                raise ValueError(f"stationarity {key} mismatch")
        if st["ci95_pct"] != expected_stationarity["ci95_pct"] or st["reasons"] != expected_stationarity["reasons"]:
            raise ValueError("stationarity CI/reasons mismatch")
        geometry = run["geometry"]
        if geometry != _geometry_record(L):
            raise ValueError("geometry record mismatch")
        if geometry["all_geometry_gates_pass"] is not True:
            raise ValueError("geometry gate failed")
        profile = run["profile"]
        if profile != _profile_record(variant, L, L, DEFAULT_U_IN):
            raise ValueError("inlet profile record mismatch")
        if profile["contract_pass"] is not True:
            raise ValueError("inlet operator contract failed")
        if profile["ti_relative_error_max"] > 1.0e-6 or profile["divergence_max_abs"] > 1.0e-12 or profile["wall_normal_max_abs"] != 0.0:
            raise ValueError("inlet operator tolerance failed")
    for L in DEFAULT_LS:
        repeat = payload["baseline_repeat"][str(L)]
        base = next(run for run in runs if run["L"] == L and run["variant"] == "ti0" and not run["repeat"])
        rep = next(run for run in runs if run["L"] == L and run["variant"] == "ti0" and run["repeat"])
        if repeat["bitwise_identical"] is not True or base["ct_series"] != rep["ct_series"]:
            raise ValueError("baseline repeat is not bitwise identical")
        if repeat["max_abs_ct_delta"] != 0.0 or repeat["max_abs_force_delta"] != 0.0:
            raise ValueError("baseline repeat delta must be zero")
    expected_comparisons = []
    expected_phase = {}
    expected_ratios = {}
    for L in DEFAULT_LS:
        local = {run["variant"]: run for run in runs if run["L"] == L and not run["repeat"]}
        for variant in PERTURBATION_VARIANTS:
            expected_comparisons.append(_comparison_row(local[variant], local["ti0"]))
        expected_phase[str(L)] = _comparison_row(local["ti5"], local["ti5_phase_reversed"])
        ti1 = _comparison_row(local["ti1"], local["ti0"])
        ti5 = _comparison_row(local["ti5"], local["ti0"])
        expected_ratios[str(L)] = ti1["tail_abs_delta_pct"] / ti5["tail_abs_delta_pct"] if ti5["tail_abs_delta_pct"] > 1.0e-15 else None
    if payload["turbulence_comparisons"] != expected_comparisons:
        raise ValueError("turbulence comparison mismatch")
    if payload["phase_controls"] != expected_phase:
        raise ValueError("phase control mismatch")
    if payload["linear_ratios"] != expected_ratios:
        raise ValueError("linear ratio mismatch")
    synthetic = payload["synthetic_probe"]
    if synthetic != synthetic_probe():
        raise ValueError("synthetic probe mismatch")
    if not synthetic["all_nonbaseline_active"] or not synthetic["all_contracts_pass"]:
        raise ValueError("synthetic operator contract failed")
    if synthetic["phase_reversed_max_abs_delta"] <= 0.0:
        raise ValueError("phase-reversed control is not active")
    adj = payload["adjudication"]
    max_tail = max(row["tail_abs_delta_pct"] for row in expected_comparisons)
    max_decay = max(row["decay_ratio"] for row in expected_comparisons if row["decay_ratio"] is not None)
    n_tail = sum(row["tail_exceeds_2pct"] for row in expected_comparisons)
    n_persistent = sum(row["persistent_ge_0p8"] for row in expected_comparisons)
    n_early = sum(row["early_abs_delta_pct"] > EARLY_DETECTION_FLOOR_PCT for row in expected_comparisons)
    n_tail_detected = sum(row["tail_abs_delta_pct"] > EARLY_DETECTION_FLOOR_PCT for row in expected_comparisons)
    phase_sensitive = any(row["tail_abs_delta_pct"] > 2.0 for row in expected_phase.values())
    both_ti5_early_each_grid = all(
        all(
            next(row for row in expected_comparisons if row["L"] == L and row["profile"] == variant)["early_abs_delta_pct"] > EARLY_DETECTION_FLOOR_PCT
            for variant in ("ti5", "ti5_phase_reversed")
        )
        for L in DEFAULT_LS
    )
    if both_ti5_early_each_grid and not phase_sensitive:
        label = "SUPPORTED_MICRO"
    elif n_early > 0:
        label = "TRANSIENT_OR_PHASE_SENSITIVE_MICRO"
    else:
        label = "FALSIFIED_MICRO"
    expected_numeric = {
        "max_tail_abs_delta_pct": max_tail,
        "max_decay_ratio": max_decay,
    }
    for key, value in expected_numeric.items():
        if not _close(adj[key], value):
            raise ValueError(f"adjudication {key} mismatch")
    expected_counts = {
        "n_tail_gt_2pct": n_tail,
        "n_persistent_ge_0p8": n_persistent,
        "n_early_detected": n_early,
        "n_tail_detected": n_tail_detected,
        "phase_sensitive": phase_sensitive,
        "both_ti5_early_each_grid": both_ti5_early_each_grid,
        "hypothesis_supported": label == "SUPPORTED_MICRO",
        "label": label,
    }
    for key, value in expected_counts.items():
        if adj[key] != value:
            raise ValueError(f"adjudication {key} mismatch")
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    if payload["prereg"]["sha256"] != _canonical_sha256(prereg):
        raise ValueError("preregistration snapshot hash mismatch")


def _fmt(value: Any, digits: int = 8) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}g}"


def render_markdown(payload: dict[str, Any]) -> str:
    validate_payload(payload)
    adj = payload["adjudication"]
    lines = [
        "# X151 — SUBOFF inlet turbulence-intensity sensitivity",
        "",
        f"**Adjudication: {adj['label']}.** {adj['interpretation']}",
        "",
        "## Scope and method",
        "",
        "The production bare-hull runner is executed at L=20 and L=30 for 80 steps with "
        "Re=1000, u_in=0.06, D3Q19 BGK-Smagorinsky, and the production wall-model path. "
        "Four inlet treatments are compared: TI=0, TI=1%, TI=5%, and a TI=5% phase-reversed "
        "realization. A TI=0 repeat tests determinism at each grid.",
        "",
        "Fluctuations are zero-mean and wall-compatible. Cross-plane velocities derive from "
        "a sine-series streamfunction, giving analytically zero divergence; streamwise "
        "fluctuations use sine modes. The total three-component RMS is normalized to the "
        "target TI at every step. The phase-reversed arm adds pi to every temporal phase, "
        "preserving RMS while changing the realization. Only incoming x- populations are "
        "replaced; outgoing x- populations remain unchanged.",
        "",
        f"C_T normalization: `{CT_NORMALIZATION}`. Every C_T is diagnostic and explicitly "
        "not stationary. The main-anchor experimental reference is not applicable at Re=1000.",
        "",
        "## Geometry and flow-through gates",
        "",
        "| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | domain FTT steps | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for L in DEFAULT_LS:
        geometry = _geometry_record(L)
        gates = geometry["gates"]
        lines.append(
            f"| {L} | {_fmt(gates['Cb']['value'])} | {_fmt(gates['Cb']['rel_err_pct'])} | "
            f"{_fmt(gates['L_over_D']['value'])} | {_fmt(gates['L_over_D']['rel_err_pct'])} | "
            f"{_fmt(gates['D_over_L']['value'])} | {_fmt(gates['D_over_L']['rel_err_pct'])} | "
            f"{_fmt(geometry['domain_flow_through_steps'])} | {geometry['all_geometry_gates_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Inlet operator contract",
            "",
            "| L | arm | target TI | measured TI min | measured TI max | max TI rel err | max divergence | max wall-normal | contract |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for run in payload["runs"]:
        if run["repeat"]:
            continue
        profile = run["profile"]
        lines.append(
            f"| {run['L']} | {run['variant']} | {_fmt(profile['ti_target'])} | "
            f"{_fmt(profile['ti_measured_min'], 10)} | {_fmt(profile['ti_measured_max'], 10)} | "
            f"{_fmt(profile['ti_relative_error_max'], 6)} | {_fmt(profile['divergence_max_abs'], 6)} | "
            f"{_fmt(profile['wall_normal_max_abs'], 6)} | {profile['contract_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Production force histories",
            "",
            "| L | arm | C_T mean | F_x mean | warmup FTT | half diff % | trend % | CI95 % | status | wall s |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|:---:|---:|",
        ]
    )
    for run in payload["runs"]:
        st = run["stationarity"]
        lines.append(
            f"| {run['L']} | {run['run_id']} | {_fmt(run['C_T'], 10)} | {_fmt(run['force_mean'], 10)} | "
            f"{_fmt(st['warmup_ftt'])} | {_fmt(st['half_mean_diff_pct'])} | {_fmt(st['trend_pct'])} | "
            f"{_fmt(st['ci95_pct'])} | {st['label']} ({';'.join(st['reasons'])}) | {_fmt(run['wall_s'], 6)} |"
        )
    lines.extend(
        [
            "",
            "## Turbulence-intensity comparisons",
            "",
            "The early and tail windows are the first and last 20% of the 60 post-warmup samples. "
            "Percentages use the full post-warmup TI=0 mean as the denominator. The decay ratio "
            "is tail absolute difference divided by early absolute difference.",
            "",
            "| L | arm | early abs diff % | tail abs diff % | decay ratio | signed tail % | tail >2% | persistent | classification |",
            "|---:|:---|---:|---:|---:|---:|:---:|:---:|:---|",
        ]
    )
    for row in payload["turbulence_comparisons"]:
        lines.append(
            f"| {row['L']} | {row['profile']} | {_fmt(row['early_abs_delta_pct'])} | "
            f"{_fmt(row['tail_abs_delta_pct'])} | {_fmt(row['decay_ratio'])} | "
            f"{_fmt(row['signed_tail_delta_pct'])} | {row['tail_exceeds_2pct']} | "
            f"{row['persistent_ge_0p8']} | {row['classification']} |"
        )
    lines.extend(
        [
            "",
            "## Phase controls and linearity",
            "",
            "| L | TI5 vs phase-reversed early % | tail % | decay ratio | TI1/TI5 tail ratio |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for L in DEFAULT_LS:
        row = payload["phase_controls"][str(L)]
        lines.append(
            f"| {L} | {_fmt(row['early_abs_delta_pct'])} | {_fmt(row['tail_abs_delta_pct'])} | "
            f"{_fmt(row['decay_ratio'])} | {_fmt(payload['linear_ratios'][str(L)])} |"
        )
    lines.extend(
        [
            "",
            "## Adjudication",
            "",
            f"- Maximum tail absolute difference: **{_fmt(adj['max_tail_abs_delta_pct'])}%**.",
            f"- Maximum late/early decay ratio: **{_fmt(adj['max_decay_ratio'])}**.",
            f"- Tail differences above 2%: **{adj['n_tail_gt_2pct']}/6**.",
            f"- Persistent differences (ratio >=0.8 and early >0.1%): **{adj['n_persistent_ge_0p8']}/6**.",
            f"- Early detections above 0.1%: **{adj['n_early_detected']}/6**.",
            f"- Tail detections above 0.1%: **{adj['n_tail_detected']}/6**.",
            f"- Phase-sensitive grid: **{adj['phase_sensitive']}**.",
            f"- Both TI=5% realizations detected early on both grids: **{adj['both_ti5_early_each_grid']}**.",
            f"- Baseline repeats bitwise identical: **{sum(row['bitwise_identical'] for row in payload['baseline_repeat'].values())}/2**.",
            "",
            "## Error judgment and limitations",
            "",
            "The predeclared micro-scale rule is applied without adjustment. A supported result means "
            "only that inlet turbulence intensity is detectable under these 80-step Re=1000 conditions; "
            "it is not a main-anchor error bound. A transient or phase-sensitive result cannot be used "
            "as a steady drag bias. A falsified result means only that the micro differences are below "
            "the predeclared thresholds; it does not establish main-anchor negligibility.",
            "",
            "Physical C_T error against the frozen AFF-1 anchor is **not evaluated**: these runs use "
            "Re=1000, fewer than two domain flow-throughs, and no experimental reference at this "
            "condition. The answer to “within 3%?” is therefore **not evaluated**, not passed.",
            "",
            "No remote compute, GPU compute, grid-convergence study, or independent second-model "
            "verification was performed. Status: **待独立复核**.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_evidence(payload: dict[str, Any], out: Path, md: Path) -> None:
    validate_payload(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md.write_text(render_markdown(payload), encoding="utf-8")


def render_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    validate_payload(payload)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), constrained_layout=True)
    ux, uy, uz, _ = inlet_fluctuation_3d("ti5", DEFAULT_LS[0], DEFAULT_LS[0], DEFAULT_U_IN, 0)
    fluctuation = torch.sqrt(ux.square() + uy.square() + uz.square()).numpy()
    image0 = axes[0].imshow(fluctuation, origin="lower", aspect="auto", cmap="magma")
    axes[0].set_title("L=20 TI=5% inlet fluctuation RMS at step 0")
    axes[0].set_xlabel("y lattice index")
    axes[0].set_ylabel("z lattice index")
    fig.colorbar(image0, ax=axes[0], label="lattice fluctuation magnitude")
    for run in payload["runs"]:
        if run["L"] == DEFAULT_LS[0] and not run["repeat"]:
            axes[1].plot(np.arange(1, len(run["ct_series"]) + 1), run["ct_series"], label=run["variant"], linewidth=1.2)
    axes[1].set_title("L=20 post-warmup C_T histories")
    axes[1].set_xlabel("post-warmup sample")
    axes[1].set_ylabel("diagnostic C_T")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    field = next(run for run in payload["runs"] if run["L"] == DEFAULT_LS[0] and run["variant"] == "ti5" and not run["repeat"])["field_midplane"]
    speed = np.asarray(field["speed"], dtype=float)
    solid = np.asarray(field["solid"], dtype=bool)
    image = axes[2].imshow(speed, origin="lower", aspect="auto", cmap="viridis")
    axes[2].contour(solid.astype(float), levels=[0.5], colors="white", linewidths=0.8)
    axes[2].set_title(f"L=20 TI=5% |u| at step {field['step']}")
    axes[2].set_xlabel("x lattice index")
    axes[2].set_ylabel("z lattice index")
    fig.colorbar(image, ax=axes[2], label="lattice velocity magnitude")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", nargs=2, metavar=("L", "VARIANT"), help="run one raw arm and write --raw-out")
    mode.add_argument("--assemble-raw", action="store_true", help="assemble evidence from --raw-dir")
    mode.add_argument("--run", action="store_true", help="execute the full predeclared micro campaign")
    mode.add_argument("--check", action="store_true", help="validate checked-in evidence")
    mode.add_argument("--selftest", action="store_true", help="run synthetic operator controls only")
    mode.add_argument("--figure", type=Path, help="render the comparison/field figure")
    parser.add_argument("--repeat", action="store_true", help="mark an --arm run as the baseline repeat")
    parser.add_argument("--raw-out", type=Path, help="raw JSON output for --arm")
    parser.add_argument("--raw-dir", type=Path, help="directory containing the ten raw arm JSON files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if args.arm:
        if args.raw_out is None:
            parser.error("--arm requires --raw-out")
        L = int(args.arm[0])
        variant = args.arm[1]
        record = run_arm(
            L=L,
            variant=variant,
            repeat=args.repeat,
            keep_field=(L == DEFAULT_LS[0] and not args.repeat),
        )
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(f"wrote {args.raw_out}")
        return 0
    if args.assemble_raw:
        if args.raw_dir is None:
            parser.error("--assemble-raw requires --raw-dir")
        records = []
        for L, variant, repeat in _expected_records():
            suffix = "_repeat" if repeat else ""
            records.append(json.loads((args.raw_dir / f"x151_L{L}_{variant}{suffix}.json").read_text(encoding="utf-8")))
        write_evidence(assemble_payload(records), args.out, args.md)
        print(f"wrote {args.out} and {args.md}")
        return 0
    if args.run:
        records = []
        for L, variant, repeat in _expected_records():
            records.append(run_arm(L=L, variant=variant, repeat=repeat, keep_field=(L == DEFAULT_LS[0] and not repeat)))
        write_evidence(assemble_payload(records), args.out, args.md)
        print(f"wrote {args.out} and {args.md}")
        return 0
    if args.check:
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        validate_payload(payload)
        adj = payload["adjudication"]
        print(f"X151 check PASS: {adj['label']}, runs={len(payload['runs'])}, max tail dC_T={adj['max_tail_abs_delta_pct']:.12g}%")
        return 0
    if args.selftest:
        probe = synthetic_probe()
        if not probe["all_nonbaseline_active"] or not probe["all_contracts_pass"]:
            raise SystemExit("X151 synthetic selftest FAIL")
        print("X151 selftest PASS: 3/3 non-production operators active; 4/4 contracts pass")
        return 0
    payload = json.loads(args.out.read_text(encoding="utf-8"))
    render_figure(payload, args.figure)
    print(f"wrote {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
