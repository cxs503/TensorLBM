#!/usr/bin/env python3
"""X120 — production SUBOFF boundary-variant micro audit.

The production wall-model runner is executed under five far-field boundary
wrappers at L=20 and L=30 for 80 steps.  The wrappers are isolated here; no
production source file is modified.  Every C_T is diagnostic and carries the
frozen stationarity triple.  A seeded synthetic boundary probe distinguishes
causal non-arrival in the short production runs from an inactive wrapper.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --run
    PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --check
    PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --selftest
    PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py \
        --figure /tmp/x120_boundary_variants.png
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tensorlbm import suboff_wallmodel_les_runner as runner  # noqa: E402
from tensorlbm.boundary.boundaries3d import free_slip_cells_3d  # noqa: E402
from tensorlbm.d3q19 import C, equilibrium3d  # noqa: E402
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask  # noqa: E402

try:  # pragma: no cover - import style depends on pytest invocation
    from .x81_floor_minimal_repro import protocol_stationarity
except ImportError:  # pragma: no cover
    from x81_floor_minimal_repro import protocol_stationarity

SCHEMA = "suboff-accuracy/x120-boundary-variants/v1"
VARIANTS = (
    "baseline",
    "equilibrium_inlet",
    "full_zero_gradient_outlet",
    "dirichlet_sides",
    "free_slip_sides",
)
ALL_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
DEFAULT_LS = (20, 30)
DEFAULT_STEPS = 80
DEFAULT_WARMUP = 20
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X120_boundary_variants.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X120_boundary_variants.md"
CT_NORMALIZATION = (
    "C_T = F_x / (0.5 * rho * u_in^2 * S_analytic), rho=1; "
    "S_analytic is the production analytic bare-hull wetted area"
)
_ORIGINAL_BC = runner.non_equilibrium_far_field_bc_3d


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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


def _far_field_equilibrium(f: torch.Tensor, u_in: float) -> torch.Tensor:
    spatial = f.shape[1:]
    rho = torch.ones(spatial, dtype=f.dtype, device=f.device)
    ux = torch.full_like(rho, u_in)
    uy = torch.zeros_like(rho)
    uz = torch.zeros_like(rho)
    return equilibrium3d(rho, ux, uy, uz, device=f.device)


def _set_incoming_equilibrium(f: torch.Tensor, face: str, u_in: float) -> torch.Tensor:
    out = f.clone()
    target = _far_field_equilibrium(f, u_in)
    sl = _face_slice(face)
    for direction in _incoming_directions(face):
        out[(direction,) + sl] = target[(direction,) + sl]
    return out


def apply_boundary_variant(f: torch.Tensor, variant: str, u_in: float) -> torch.Tensor:
    """Apply one named boundary variant without modifying production code."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown boundary variant: {variant}")
    if f.ndim != 4 or f.shape[0] != 19:
        raise ValueError("boundary variants require a D3Q19 (19,nz,ny,nx) tensor")
    if not math.isfinite(u_in) or not 0.0 < u_in < 0.15:
        raise ValueError("u_in must be finite and lie in (0,0.15)")
    if not bool(torch.isfinite(f).all()):
        raise ValueError("boundary input must be finite")

    if variant == "baseline":
        return _ORIGINAL_BC(f, u_in=u_in, faces=ALL_FACES)
    if variant == "equilibrium_inlet":
        out = _ORIGINAL_BC(f, u_in=u_in, faces=ALL_FACES[1:])
        return _set_incoming_equilibrium(out, "x-", u_in)
    if variant == "full_zero_gradient_outlet":
        out = _ORIGINAL_BC(f, u_in=u_in, faces=ALL_FACES[:-1])
        out[:, :, :, -1] = out[:, :, :, -2]
        return out
    if variant == "dirichlet_sides":
        out = _ORIGINAL_BC(f, u_in=u_in, faces=("x-", "x+"))
        for face in ("y-", "y+", "z-", "z+"):
            out = _set_incoming_equilibrium(out, face, u_in)
        return out
    if variant == "free_slip_sides":
        out = _ORIGINAL_BC(f, u_in=u_in, faces=("x-", "x+"))
        masks = (
            (1, "y-"),
            (1, "y+"),
            (2, "z-"),
            (2, "z+"),
        )
        for axis, face in masks:
            mask = torch.zeros(f.shape[1:], dtype=torch.bool, device=f.device)
            sl = _face_slice(face)
            mask[sl] = True
            out = free_slip_cells_3d(out, mask, axis=axis)
        return out
    raise AssertionError("unreachable")


def validate_spec(
    *,
    L: int,
    steps: int,
    warmup: int,
    u_in: float,
    reynolds: float,
    resolved_reynolds: float,
) -> None:
    for name, value in (("L", L), ("steps", steps), ("warmup", warmup)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if L not in DEFAULT_LS:
        raise ValueError("L must be one of the predeclared micro scales")
    if steps != DEFAULT_STEPS or warmup != DEFAULT_WARMUP:
        raise ValueError("steps/warmup are frozen for this audit")
    for name, value in (("u_in", u_in), ("reynolds", reynolds), ("resolved_reynolds", resolved_reynolds)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite")
    if not 0.0 < u_in < 0.15:
        raise ValueError("u_in must lie in (0,0.15)")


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
    nearest_boundary_cells = min(distances)
    cb = float(stats["prismatic_coefficient"])
    l_over_d = float(stats["L_D_ratio"])
    d_over_l = 2.0 * float(stats["r_over_l"])
    cb_ref = 0.8
    l_over_d_ref = 8.57
    d_over_l_ref = 0.508 / 4.356
    gates = {
        "Cb": {
            "value": cb,
            "reference": cb_ref,
            "rel_err_pct": abs(cb - cb_ref) / cb_ref * 100.0,
            "limit_pct": 3.0,
        },
        "L_over_D": {
            "value": l_over_d,
            "reference": l_over_d_ref,
            "rel_err_pct": abs(l_over_d - l_over_d_ref) / l_over_d_ref * 100.0,
            "limit_pct": 1.0,
        },
        "D_over_L": {
            "value": d_over_l,
            "reference": d_over_l_ref,
            "rel_err_pct": abs(d_over_l - d_over_l_ref) / d_over_l_ref * 100.0,
            "limit_pct": 1.0,
        },
    }
    for gate in gates.values():
        gate["pass"] = gate["rel_err_pct"] <= gate["limit_pct"]
    return {
        "shape_zyx": [nz, ny, nx],
        "solid_cells": int(stats["solid_cells"]),
        "bounds_xyz": [bounds[0], bounds[1], bounds[2], bounds[3], bounds[4], bounds[5]],
        "nearest_boundary_cells": nearest_boundary_cells,
        "advective_round_trip_steps": 2.0 * nearest_boundary_cells / 0.06,
        "acoustic_round_trip_steps": 2.0 * nearest_boundary_cells / math.sqrt(1.0 / 3.0),
        "gates": gates,
        "all_geometry_gates_pass": all(g["pass"] for g in gates.values()),
    }


def _trend_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    x = list(range(len(values)))
    xm = sum(x) / len(x)
    ym = sum(values) / len(values)
    denominator = sum((v - xm) ** 2 for v in x)
    slope = sum((a - xm) * (b - ym) for a, b in zip(x, values)) / denominator
    return abs(slope * len(values)) / abs(ym) * 100.0 if ym != 0.0 else math.inf


def _stationarity_triple(ct_series: Sequence[float], L: int, steps: int, warmup: int, u_in: float) -> dict[str, Any]:
    result = protocol_stationarity(ct_series, steps, warmup, L / u_in)
    failed = result["failed"]
    if failed is None and not result["stationary"]:
        failed = "warmup_lt_2_ftt" if result["warmup_ftt"] is not None and result["warmup_ftt"] < 2.0 else "protocol_precondition"
    half = len(ct_series) // 2
    left = list(ct_series[:half])
    right = list(ct_series[half:2 * half])
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    full_mean = sum(ct_series) / len(ct_series)
    half_mean = 0.5 * (left_mean + right_mean)
    half_diff = abs(left_mean - right_mean) / abs(half_mean) * 100.0 if half_mean else math.inf
    if len(right) >= 2:
        x = list(range(len(right)))
        xm = sum(x) / len(x)
        ym = sum(right) / len(right)
        slope = sum((a - xm) * (b - ym) for a, b in zip(x, right)) / sum((a - xm) ** 2 for a in x)
        trend = abs(slope) * len(ct_series) / abs(full_mean) * 100.0 if full_mean else math.inf
        trend_half = abs(slope) * len(right) / abs(full_mean) * 100.0 if full_mean else math.inf
    else:
        trend = trend_half = math.inf
    return {
        "stationary": bool(result["stationary"]),
        "label": "定常" if result["stationary"] else "未定常",
        "warmup_ftt": result["warmup_ftt"],
        "sample_fraction": len(ct_series) / steps,
        "half_mean_diff_pct": half_diff,
        "trend_pct": trend,
        "trend_half_pct": trend_half,
        "ci95_pct": result["ci95_pct"],
        "n_blocks": result["n_blocks"],
        "failed": failed,
        "note": result["note"],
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


def run_arm(
    *,
    L: int,
    variant: str,
    steps: int = DEFAULT_STEPS,
    warmup: int = DEFAULT_WARMUP,
    u_in: float = 0.06,
    reynolds: float = 1000.0,
    resolved_reynolds: float = 1000.0,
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
        raise ValueError(f"unknown boundary variant: {variant}")
    torch.set_num_threads(1)
    run_id = f"x120_L{L}_{variant}" + ("_repeat" if repeat else "")
    started = time.perf_counter()
    field_midplane: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="x120_") as temporary:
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
            if tuple(faces) != ALL_FACES:
                raise ValueError("production runner requested an unexpected face set")
            return apply_boundary_variant(state, variant, u_in)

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
    s_ref = float(artifact["result"]["reference_area"])
    denominator = 0.5 * u_in * u_in * s_ref
    force_series = [value * denominator for value in ct_series]
    stationarity = _stationarity_triple(ct_series, L, steps, warmup, u_in)
    geometry = _geometry_record(L)
    if not geometry["all_geometry_gates_pass"]:
        raise ValueError("micro geometry failed the predeclared Cb/L/D gates")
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
        "flow_through_steps": L / u_in,
        "steps_completed": int(artifact["result"]["steps_completed"]),
        "finite": bool(artifact["result"]["finite"]),
        "reference_area": s_ref,
        "denominator": denominator,
        "ct_normalization": CT_NORMALIZATION,
        "C_T": sum(ct_series) / len(ct_series),
        "C_T_ref": None,
        "rel_err": None,
        "force_mean": sum(force_series) / len(force_series),
        "ct_series": ct_series,
        "force_series": force_series,
        "ct_series_sha256": _canonical_sha256(ct_series),
        "stationarity": stationarity,
        "geometry": geometry,
        "field_midplane": field_midplane,
        "wall_s": wall_s,
        "s_per_step": wall_s / steps,
        "job_id": None,
        "prereg_before_run": True,
        "date": _utc_now(),
        "note": "Re=1000 diagnostic only; main-anchor comparison is not applicable.",
    }


def _synthetic_state() -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(1202026)
    shape = (19, 8, 8, 16)
    rho = torch.ones(shape[1:], dtype=torch.float64)
    ux = torch.full_like(rho, 0.06)
    uy = torch.zeros_like(rho)
    uz = torch.zeros_like(rho)
    equilibrium = equilibrium3d(rho, ux, uy, uz, device=torch.device("cpu"))
    z = torch.arange(shape[1], dtype=torch.float64)[:, None, None]
    y = torch.arange(shape[2], dtype=torch.float64)[None, :, None]
    x = torch.arange(shape[3], dtype=torch.float64)[None, None, :]
    phase = 0.37 * x + 0.51 * y - 0.29 * z
    perturbation = 1.0e-3 * torch.sin(phase)
    return equilibrium + perturbation.unsqueeze(0)


def synthetic_probe() -> dict[str, Any]:
    state = _synthetic_state()
    baseline = apply_boundary_variant(state, "baseline", 0.06)
    rows = []
    for variant in VARIANTS:
        out = apply_boundary_variant(state, variant, 0.06)
        delta = out - baseline
        max_abs = float(delta.abs().max())
        changed = int(torch.count_nonzero(delta))
        row = {
            "variant": variant,
            "max_abs_population_delta": max_abs,
            "changed_populations": changed,
            "active": bool(max_abs > 1.0e-6),
        }
        if variant == "equilibrium_inlet":
            target = _far_field_equilibrium(state, 0.06)
            sl = _face_slice("x-")
            exact = all(
                torch.equal(out[(direction,) + sl], target[(direction,) + sl])
                for direction in _incoming_directions("x-")
            )
            row["contract"] = "incoming x- populations equal far-field equilibrium"
            row["contract_pass"] = bool(exact)
        elif variant == "full_zero_gradient_outlet":
            row["contract"] = "all x+ populations equal the adjacent interior plane"
            row["contract_pass"] = bool(torch.equal(out[:, :, :, -1], out[:, :, :, -2]))
        elif variant == "dirichlet_sides":
            target = _far_field_equilibrium(state, 0.06)
            checks = []
            for face in ("y-", "y+", "z-", "z+"):
                sl = _face_slice(face)
                checks.extend(
                    torch.equal(out[(direction,) + sl], target[(direction,) + sl])
                    for direction in _incoming_directions(face)
                )
            row["contract"] = "incoming lateral populations equal far-field equilibrium"
            row["contract_pass"] = bool(all(checks))
        elif variant == "free_slip_sides":
            x_only = _ORIGINAL_BC(state, u_in=0.06, faces=("x-", "x+"))
            mass_before = float(x_only.sum())
            mass_after = float(out.sum())
            row["contract"] = "lateral specular reflection conserves total mass"
            row["contract_pass"] = abs(mass_after - mass_before) <= 1.0e-12
            row["mass_delta"] = mass_after - mass_before
        else:
            row["contract"] = "reference operator"
            row["contract_pass"] = True
        rows.append(row)
    return {
        "seed": 1202026,
        "shape": list(state.shape),
        "baseline_sha256": _canonical_sha256(baseline.tolist()),
        "rows": rows,
        "all_nonbaseline_active": all(row["active"] for row in rows[1:]),
        "all_contracts_pass": all(row["contract_pass"] for row in rows),
    }


def _pairwise(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for i, left in enumerate(runs):
        for right in runs[i + 1 :]:
            deltas = [abs(a - b) for a, b in zip(left["ct_series"], right["ct_series"])]
            mean_left = float(left["C_T"])
            mean_right = float(right["C_T"])
            symmetric_mean = 0.5 * (mean_left + mean_right)
            rows.append(
                {
                    "left": left["variant"],
                    "right": right["variant"],
                    "mean_delta_pct": abs(mean_left - mean_right) / abs(symmetric_mean) * 100.0,
                    "max_abs_ct_delta": max(deltas),
                    "max_abs_force_delta": max(deltas) * float(left["denominator"]),
                }
            )
    return rows


def assemble_payload(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Assemble evidence from raw per-arm records produced by ``--arm``."""
    expected = []
    for L in DEFAULT_LS:
        expected.extend((L, variant, False) for variant in VARIANTS)
        expected.append((L, "baseline", True))
    actual = [(run.get("L"), run.get("variant"), bool(run.get("repeat"))) for run in runs]
    if actual != expected:
        raise ValueError("raw arm records do not match the predeclared order")
    ordered = copy.deepcopy(list(runs))
    for run in ordered:
        series = [float(value) for value in run["ct_series"]]
        run["C_T"] = sum(series) / len(series)
        run["force_series"] = [value * run["denominator"] for value in series]
        run["force_mean"] = sum(run["force_series"]) / len(run["force_series"])
        run["ct_series_sha256"] = _canonical_sha256(series)
        u_in = run["L"] / run["flow_through_steps"]
        run["stationarity"] = _stationarity_triple(
            series, run["L"], run["steps"], run["warmup_steps"], u_in
        )
        run["geometry"] = _geometry_record(run["L"])
    pairwise: dict[str, list[dict[str, Any]]] = {}
    baseline_repeat: dict[str, dict[str, Any]] = {}
    for L in DEFAULT_LS:
        local = [run for run in ordered if run["L"] == L and not run["repeat"]]
        repeat = next(run for run in ordered if run["L"] == L and run["repeat"])
        baseline_repeat[str(L)] = {
            "max_abs_ct_delta": max(abs(a - b) for a, b in zip(local[0]["ct_series"], repeat["ct_series"])),
            "max_abs_force_delta": max(abs(a - b) for a, b in zip(local[0]["force_series"], repeat["force_series"])),
            "bitwise_identical": local[0]["ct_series"] == repeat["ct_series"],
        }
        pairwise[str(L)] = _pairwise(local)
    synthetic = synthetic_probe()
    production_max_ct = max(row["max_abs_ct_delta"] for rows in pairwise.values() for row in rows)
    production_max_force = max(row["max_abs_force_delta"] for rows in pairwise.values() for row in rows)
    repeat_max_ct = max(row["max_abs_ct_delta"] for row in baseline_repeat.values())
    supported = bool(
        production_max_ct == 0.0
        and production_max_force == 0.0
        and repeat_max_ct == 0.0
        and synthetic["all_nonbaseline_active"]
        and synthetic["all_contracts_pass"]
    )
    return {
        "schema": SCHEMA,
        "prereg": "prereg/X120.json",
        "prereg_before_run": True,
        "created_at": _utc_now(),
        "scope": {
            "Ls": list(DEFAULT_LS),
            "steps": DEFAULT_STEPS,
            "warmup_steps": DEFAULT_WARMUP,
            "u_in": 0.06,
            "Re": 1000.0,
            "resolved_Re": 1000.0,
            "variants": list(VARIANTS),
            "remote_jobs": 0,
            "gpu_jobs": 0,
        },
        "runs": ordered,
        "pairwise": pairwise,
        "baseline_repeat": baseline_repeat,
        "synthetic_probe": synthetic,
        "adjudication": {
            "hypothesis_supported": supported,
            "production_max_abs_ct_delta": production_max_ct,
            "production_max_abs_force_delta": production_max_force,
            "baseline_repeat_max_abs_ct_delta": repeat_max_ct,
            "label": "SUPPORTED" if supported else "FALSIFIED",
            "interpretation": (
                "The 80-step production micro is causally non-discriminating; synthetic probes "
                "confirm that all four variant operators are active."
                if supported
                else "Production variants are active within 80 steps; the predeclared causal-inactivity prediction is falsified. Differences remain transient and cannot establish a physical sensitivity bound."
            ),
        },
    }


def build_payload(*, Ls: Sequence[int] = DEFAULT_LS) -> dict[str, Any]:
    if tuple(Ls) != DEFAULT_LS:
        raise ValueError("the predeclared campaign requires L=20 and L=30 in that order")
    runs: list[dict[str, Any]] = []
    for L in Ls:
        for variant in VARIANTS:
            runs.append(run_arm(L=L, variant=variant, keep_field=(L == 20 and variant == "baseline")))
        runs.append(run_arm(L=L, variant="baseline", repeat=True, keep_field=False))
    return assemble_payload(runs)

def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def validate_payload(payload: dict[str, Any]) -> None:
    """Fail closed on structural, numerical, or provenance corruption."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be an object")
    required = {
        "schema", "prereg", "prereg_before_run", "created_at", "scope", "runs",
        "pairwise", "baseline_repeat", "synthetic_probe", "adjudication",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing payload keys: {sorted(missing)}")
    if payload["schema"] != SCHEMA:
        raise ValueError("schema mismatch")
    if payload["prereg"] != "prereg/X120.json" or payload["prereg_before_run"] is not True:
        raise ValueError("preregistration provenance is invalid")
    scope = payload["scope"]
    if scope.get("Ls") != list(DEFAULT_LS) or scope.get("variants") != list(VARIANTS):
        raise ValueError("scope does not match the predeclared campaign")
    if scope.get("steps") != DEFAULT_STEPS or scope.get("warmup_steps") != DEFAULT_WARMUP:
        raise ValueError("step scope mismatch")
    if scope.get("remote_jobs") != 0 or scope.get("gpu_jobs") != 0:
        raise ValueError("this audit must not claim remote or GPU work")
    runs = payload["runs"]
    if not isinstance(runs, list) or len(runs) != 12:
        raise ValueError("exactly 12 run records are required")
    ids = [run.get("run_id") for run in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run_id")
    by_L_variant: dict[tuple[int, str, bool], dict[str, Any]] = {}
    for run in runs:
        for key in ("L", "variant", "ct_series", "force_series", "stationarity", "geometry"):
            if key not in run:
                raise ValueError(f"run missing key: {key}")
        if run["variant"] not in VARIANTS or run["L"] not in DEFAULT_LS:
            raise ValueError("unexpected run arm")
        if run.get("steps") != DEFAULT_STEPS or run.get("warmup_steps") != DEFAULT_WARMUP:
            raise ValueError("run step contract mismatch")
        if run.get("steps_completed") != DEFAULT_STEPS or run.get("finite") is not True:
            raise ValueError("run did not complete finitely")
        if run.get("ct_normalization") != CT_NORMALIZATION:
            raise ValueError("C_T normalization mismatch")
        if run.get("C_T_ref") is not None or run.get("rel_err") is not None:
            raise ValueError("main-anchor comparison must remain not applicable")
        for key in ("C_T", "force_mean", "reference_area", "denominator", "wall_s", "s_per_step"):
            if not _finite_number(run.get(key)):
                raise ValueError(f"non-finite or missing run field: {key}")
        series = run["ct_series"]
        forces = run["force_series"]
        if not isinstance(series, list) or len(series) != DEFAULT_STEPS - DEFAULT_WARMUP:
            raise ValueError("C_T series length mismatch")
        if not isinstance(forces, list) or len(forces) != len(series):
            raise ValueError("force series length mismatch")
        if not all(_finite_number(value) for value in series + forces):
            raise ValueError("non-finite force history")
        if run.get("ct_series_sha256") != _canonical_sha256(series):
            raise ValueError("C_T series hash mismatch")
        mean_ct = sum(series) / len(series)
        if not math.isclose(mean_ct, run["C_T"], rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError("C_T mean does not reproduce from the raw series")
        if not all(math.isclose(f, c * run["denominator"], rel_tol=1.0e-14, abs_tol=1.0e-15) for c, f in zip(series, forces)):
            raise ValueError("force series does not reproduce from C_T")
        stationarity = run["stationarity"]
        if stationarity.get("stationary") is not False or stationarity.get("label") != "未定常":
            raise ValueError("an 80-step diagnostic was mislabeled stationary")
        if stationarity.get("failed") is None:
            raise ValueError("stationarity failure reason is missing")
        if not run["geometry"].get("all_geometry_gates_pass"):
            raise ValueError("geometry gate failed")
        by_L_variant[(run["L"], run["variant"], bool(run.get("repeat")))] = run
    for L in DEFAULT_LS:
        for variant in VARIANTS:
            if (L, variant, False) not in by_L_variant:
                raise ValueError("missing predeclared arm")
        if (L, "baseline", True) not in by_L_variant:
            raise ValueError("missing baseline repeat")
        baseline = by_L_variant[(L, "baseline", False)]
        repeat = by_L_variant[(L, "baseline", True)]
        repeat_record = payload["baseline_repeat"].get(str(L))
        if not isinstance(repeat_record, dict):
            raise ValueError("missing baseline repeat summary")
        actual_repeat_delta = max(abs(a - b) for a, b in zip(baseline["ct_series"], repeat["ct_series"]))
        if not math.isclose(actual_repeat_delta, repeat_record["max_abs_ct_delta"], rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError("baseline repeat summary mismatch")
        if repeat_record.get("bitwise_identical") is not (baseline["ct_series"] == repeat["ct_series"]):
            raise ValueError("baseline repeat bitwise flag mismatch")
        rows = payload["pairwise"].get(str(L))
        if not isinstance(rows, list) or len(rows) != 10:
            raise ValueError("each L requires ten pairwise rows")
        local = [by_L_variant[(L, variant, False)] for variant in VARIANTS]
        expected = _pairwise(local)
        for got, want in zip(rows, expected):
            if got.get("left") != want["left"] or got.get("right") != want["right"]:
                raise ValueError("pairwise ordering mismatch")
            for key in ("mean_delta_pct", "max_abs_ct_delta", "max_abs_force_delta"):
                if not _finite_number(got.get(key)) or not math.isclose(got[key], want[key], rel_tol=1.0e-13, abs_tol=1.0e-15):
                    raise ValueError("pairwise numeric summary mismatch")
    synthetic = payload["synthetic_probe"]
    rows = synthetic.get("rows")
    if not isinstance(rows, list) or len(rows) != len(VARIANTS):
        raise ValueError("synthetic probe row count mismatch")
    if [row.get("variant") for row in rows] != list(VARIANTS):
        raise ValueError("synthetic probe variant ordering mismatch")
    for row in rows:
        delta = row.get("max_abs_population_delta")
        if not _finite_number(delta) or delta < 0.0:
            raise ValueError("invalid synthetic delta")
        if row.get("active") is not (delta > 1.0e-6):
            raise ValueError("synthetic active flag mismatch")
        if row.get("contract_pass") is not True:
            raise ValueError("synthetic boundary contract failed")
    if rows[0]["max_abs_population_delta"] != 0.0:
        raise ValueError("synthetic baseline must be the reference")
    if synthetic.get("all_nonbaseline_active") is not all(row["active"] for row in rows[1:]):
        raise ValueError("synthetic activity summary mismatch")
    if synthetic.get("all_contracts_pass") is not all(row["contract_pass"] for row in rows):
        raise ValueError("synthetic contract summary mismatch")
    adjudication = payload["adjudication"]
    production_max_ct = max(row["max_abs_ct_delta"] for group in payload["pairwise"].values() for row in group)
    production_max_force = max(row["max_abs_force_delta"] for group in payload["pairwise"].values() for row in group)
    repeat_max = max(row["max_abs_ct_delta"] for row in payload["baseline_repeat"].values())
    for key, actual in (
        ("production_max_abs_ct_delta", production_max_ct),
        ("production_max_abs_force_delta", production_max_force),
        ("baseline_repeat_max_abs_ct_delta", repeat_max),
    ):
        if not _finite_number(adjudication.get(key)) or not math.isclose(adjudication[key], actual, rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError("adjudication numeric summary mismatch")
    expected_support = bool(
        production_max_ct == 0.0
        and production_max_force == 0.0
        and repeat_max == 0.0
        and synthetic["all_nonbaseline_active"]
        and synthetic["all_contracts_pass"]
    )
    if adjudication.get("hypothesis_supported") is not expected_support:
        raise ValueError("hypothesis flag mismatch")
    if adjudication.get("label") != ("SUPPORTED" if expected_support else "FALSIFIED"):
        raise ValueError("adjudication label mismatch")


def _fmt(value: Any, digits: int = 6) -> str:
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
        "# X120 — production boundary-variant micro audit",
        "",
        f"**Adjudication: {adj['label']}.** {adj['interpretation']}",
        "",
        "## Scope and method",
        "",
        "The unmodified production bare-hull runner is executed at L=20 and L=30 for 80 steps "
        "with Re=1000, u_in=0.06, D3Q19 BGK-Smagorinsky, and the production wall-model path. "
        "Five boundary wrappers are compared: production non-equilibrium far field, equilibrium "
        "inlet, full-distribution zero-gradient outlet, lateral Dirichlet, and lateral free slip. "
        "A baseline repeat tests determinism. A seeded synthetic non-equilibrium boundary state "
        "tests operator activity independently of causal arrival time.",
        "",
        f"C_T normalization: `{CT_NORMALIZATION}`. Every C_T below is diagnostic and explicitly "
        "not stationary; the main-anchor reference is not applicable at Re=1000.",
        "",
        "## Geometry gates",
        "",
        "| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for L in DEFAULT_LS:
        geometry = _geometry_record(L)
        gates = geometry["gates"]
        lines.append(
            f"| {L} | {_fmt(gates['Cb']['value'])} | {_fmt(gates['Cb']['rel_err_pct'])} | "
            f"{_fmt(gates['L_over_D']['value'])} | {_fmt(gates['L_over_D']['rel_err_pct'])} | "
            f"{_fmt(gates['D_over_L']['value'])} | {_fmt(gates['D_over_L']['rel_err_pct'])} | "
            f"{geometry['all_geometry_gates_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Production force histories",
            "",
            "| L | arm | C_T mean | F_x mean | half diff % | trend % | CI95 % | status | wall s |",
            "|---:|:---|---:|---:|---:|---:|---:|:---:|---:|",
        ]
    )
    for run in payload["runs"]:
        st = run["stationarity"]
        lines.append(
            f"| {run['L']} | {run['run_id']} | {_fmt(run['C_T'], 10)} | {_fmt(run['force_mean'], 10)} | "
            f"{_fmt(st['half_mean_diff_pct'])} | {_fmt(st['trend_pct'])} | {_fmt(st['ci95_pct'])} | "
            f"{st['label']} ({st['failed']}) | {_fmt(run['wall_s'], 6)} |"
        )
    lines.extend(
        [
            "",
            "## Pairwise production deltas",
            "",
            "| L | max |C_T difference| | max force difference | baseline repeat max |C_T difference| |",
            "|---:|---:|---:|---:|",
        ]
    )
    for L in DEFAULT_LS:
        rows = payload["pairwise"][str(L)]
        lines.append(
            f"| {L} | {_fmt(max(r['max_abs_ct_delta'] for r in rows), 10)} | "
            f"{_fmt(max(r['max_abs_force_delta'] for r in rows), 10)} | "
            f"{_fmt(payload['baseline_repeat'][str(L)]['max_abs_ct_delta'], 10)} |"
        )
    lines.extend(
        [
            "",
            "### Baseline-relative mean differences",
            "",
            "| L | variant | mean C_T difference % | max |C_T difference| |",
            "|---:|:---|---:|---:|",
        ]
    )
    for L in DEFAULT_LS:
        baseline = next(run for run in payload["runs"] if run["L"] == L and run["variant"] == "baseline" and not run["repeat"])
        for run in payload["runs"]:
            if run["L"] == L and run["variant"] != "baseline" and not run["repeat"]:
                mean_pct = abs(run["C_T"] - baseline["C_T"]) / abs(0.5 * (run["C_T"] + baseline["C_T"])) * 100.0
                max_delta = max(abs(a - b) for a, b in zip(run["ct_series"], baseline["ct_series"]))
                lines.append(f"| {L} | {run['variant']} | {_fmt(mean_pct, 8)} | {_fmt(max_delta, 10)} |")
    lines.extend(
        [
            "",
            "## Synthetic operator-activity probe",
            "",
            "| variant | max population delta | changed populations | active | contract | pass |",
            "|:---|---:|:---:|:---:|:---|:---:|",
        ]
    )
    for row in payload["synthetic_probe"]["rows"]:
        lines.append(
            f"| {row['variant']} | {_fmt(row['max_abs_population_delta'], 10)} | "
            f"{row['changed_populations']} | {row['active']} | {row['contract']} | {row['contract_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            f"- Production maximum absolute C_T difference: `{_fmt(adj['production_max_abs_ct_delta'], 10)}`.",
            f"- Production maximum absolute force difference: `{_fmt(adj['production_max_abs_force_delta'], 10)}` lattice force units.",
            f"- Baseline-repeat maximum absolute C_T difference: `{_fmt(adj['baseline_repeat_max_abs_ct_delta'], 10)}`.",
            "- The 80-step window is shorter than one hull flow-through at both scales. It cannot "
            "establish a physical boundary-sensitivity bound, grid convergence, or main-anchor accuracy.",
            ("- Zero production differences are evidence of causal non-arrival only because the "
             "synthetic probe activates every non-baseline wrapper and the baseline repeats exactly."
             if adj["hypothesis_supported"] else
             "- Production variants are active within 80 steps, so the predeclared zero-difference "
             "prediction is falsified. The nearest-boundary acoustic round trip is shorter than "
             "80 steps at both scales; advective travel time alone was not a valid causal bound."),
            "- No remote or GPU job was used. No experimental C_T error is claimed; the <3% "
            "main-anchor question is not applicable to this Re=1000 diagnostic.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --run",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --check",
            "PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x120_test_boundary_variants.py -q",
            "```",
            "",
            "Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md: Path = DEFAULT_MD) -> None:
    validate_payload(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md.write_text(render_markdown(payload), encoding="utf-8")


def render_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    validate_payload(payload)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for ax, L in zip(axes[:2], DEFAULT_LS):
        for run in payload["runs"]:
            if run["L"] == L and not run["repeat"]:
                ax.plot(range(DEFAULT_WARMUP + 1, DEFAULT_STEPS + 1), run["ct_series"], label=run["variant"], linewidth=2.0 if run["variant"] == "baseline" else 1.0, linestyle="-" if run["variant"] == "baseline" else "--")
        ax.set_title(f"L={L}: production C_T histories")
        ax.set_xlabel("step")
        ax.set_ylabel("diagnostic C_T")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    rows = payload["synthetic_probe"]["rows"][1:]
    axes[2].bar([row["variant"] for row in rows], [row["max_abs_population_delta"] for row in rows])
    axes[2].set_title("synthetic boundary activity")
    axes[2].set_ylabel("max |population delta|")
    axes[2].tick_params(axis="x", labelrotation=25)
    axes[2].grid(axis="y", alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_field_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    validate_payload(payload)
    run = next(run for run in payload["runs"] if run["L"] == 20 and run["variant"] == "baseline" and not run["repeat"])
    field = run["field_midplane"]
    speed = np.asarray(field["speed"], dtype=float)
    solid = np.asarray(field["solid"], dtype=bool)
    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    image = ax.imshow(speed, origin="lower", aspect="auto", cmap="viridis")
    ax.contour(solid.astype(float), levels=[0.5], colors="white", linewidths=0.8)
    ax.set_title(f"L=20 baseline midplane |u| at step {field['step']} (transient)")
    ax.set_xlabel("x lattice index")
    ax.set_ylabel("z lattice index")
    fig.colorbar(image, ax=ax, label="lattice velocity magnitude")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="execute the predeclared micro campaign")
    mode.add_argument("--check", action="store_true", help="validate checked-in evidence")
    mode.add_argument("--selftest", action="store_true", help="run synthetic operator controls only")
    mode.add_argument("--figure", type=Path, help="render the production/synthetic comparison figure")
    mode.add_argument("--field-figure", type=Path, help="render the baseline midplane field figure")
    mode.add_argument("--arm", nargs=2, metavar=("L", "VARIANT"), help="run one raw arm and write --raw-out")
    mode.add_argument("--assemble-raw", action="store_true", help="assemble evidence from --raw-dir")
    parser.add_argument("--repeat", action="store_true", help="mark an --arm run as the baseline repeat")
    parser.add_argument("--raw-out", type=Path, help="raw JSON output for --arm")
    parser.add_argument("--raw-dir", type=Path, help="directory containing the 12 raw arm JSON files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if args.arm:
        if args.raw_out is None:
            parser.error("--arm requires --raw-out")
        L = int(args.arm[0])
        record = run_arm(
            L=L,
            variant=args.arm[1],
            repeat=args.repeat,
            keep_field=(L == 20 and args.arm[1] == "baseline" and not args.repeat),
        )
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(f"wrote {args.raw_out}")
        return 0
    if args.assemble_raw:
        if args.raw_dir is None:
            parser.error("--assemble-raw requires --raw-dir")
        records = []
        for L in DEFAULT_LS:
            for variant in VARIANTS:
                records.append(json.loads((args.raw_dir / f"x120_L{L}_{variant}.json").read_text(encoding="utf-8")))
            records.append(json.loads((args.raw_dir / f"x120_L{L}_baseline_repeat.json").read_text(encoding="utf-8")))
        write_evidence(assemble_payload(records), args.out, args.md)
        print(f"wrote {args.out} and {args.md}")
        return 0
    if args.run:
        payload = build_payload()
        write_evidence(payload, args.out, args.md)
        adj = payload["adjudication"]
        print(f"X120 {adj['label']}: max production dC_T={adj['production_max_abs_ct_delta']:.12g}, repeat={adj['baseline_repeat_max_abs_ct_delta']:.12g}")
        print(f"wrote {args.out} and {args.md}")
        return 0
    if args.check:
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        validate_payload(payload)
        adj = payload["adjudication"]
        print(f"X120 check PASS: {adj['label']}, runs={len(payload['runs'])}, max dC_T={adj['production_max_abs_ct_delta']:.12g}")
        return 0
    if args.selftest:
        probe = synthetic_probe()
        if not probe["all_nonbaseline_active"] or not probe["all_contracts_pass"]:
            raise SystemExit("X120 synthetic selftest FAIL")
        print("X120 selftest PASS: 4/4 non-baseline operators active; 5/5 contracts pass")
        return 0
    payload = json.loads(args.out.read_text(encoding="utf-8"))
    if args.figure:
        render_figure(payload, args.figure)
        print(f"wrote {args.figure}")
        return 0
    if args.field_figure:
        render_field_figure(payload, args.field_figure)
        print(f"wrote {args.field_figure}")
        return 0
    parser.error("no mode selected")


if __name__ == "__main__":
    raise SystemExit(main())
