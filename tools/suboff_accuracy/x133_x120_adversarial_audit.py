#!/usr/bin/env python3
"""X133 independent adversarial audit of the X120 boundary-variant evidence gate."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy"), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tensorlbm import suboff_wallmodel_les_runner as runner
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tools.suboff_accuracy import x120_boundary_variants as x120

SCHEMA = "suboff-accuracy/x133-x120-adversarial-audit/v1"
REVIEWED_COMMIT = "50192d539fecfb1d746cd9ea0b5c93076cf7ed10"
TARGET_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X120_boundary_variants.json"
TARGET_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X120_boundary_variants.md"
TARGET_SCRIPT = REPO_ROOT / "tools" / "suboff_accuracy" / "x120_boundary_variants.py"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X133_x120_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X133_x120_adversarial_audit.md"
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
U_IN = 0.06
EXPECTED_FIELD_SHA256 = "2dba2ca422f08b97bbc50930577caf9cdda682bce553d54b79fe9a7a1c79aba9"
EXPECTED_TARGET_HASHES = {
    "docs/suboff_accuracy/X120_boundary_variants.json": "cfb1392d029b10b1780a0d10cdf016c78a21ae44c5d24d0d194a6694d5cffc5d",
    "docs/suboff_accuracy/X120_boundary_variants.md": "b9407f1b90e460f18946b1d59d3df281070b5b9ae82eb9d59d11e04fd6ce0dc9",
    "tools/suboff_accuracy/x120_boundary_variants.py": "5b41ab1a828d7116a7b99095b2be3a54632f5596ff75dee47fd1873abdd8b175",
    "tools/suboff_accuracy/x120_test_boundary_variants.py": "90845a7cc6c568296e745456859e529e4c7fe6705351198d8b4ad93ea0ef5c17",
}


class StrictValidationError(ValueError):
    """Raised when an evidence artifact violates the X133 reference contract."""


def _fail(message: str) -> None:
    raise StrictValidationError(message)


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _require_number(value: Any, name: str) -> float:
    if not _is_number(value):
        _fail(f"{name} must be a finite number, not {type(value).__name__}")
    return float(value)


def _require_int(value: Any, name: str) -> int:
    if type(value) is not int:
        _fail(f"{name} must be an integer, not {type(value).__name__}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        _fail(f"{name} must be a boolean, not {type(value).__name__}")
    return value


def _close(actual: Any, expected: Any, name: str, rel: float = 1.0e-12, abs_: float = 1.0e-15) -> float:
    a = _require_number(actual, name)
    e = _require_number(expected, name)
    if not math.isclose(a, e, rel_tol=rel, abs_tol=abs_):
        _fail(f"{name} mismatch: got {a!r}, expected {e!r}")
    return abs(a - e)


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _no_duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    _fail(f"non-standard JSON numeric constant: {value}")


def strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_no_duplicate_object, parse_constant=_reject_constant)


def strict_json_load(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _compare_tree(actual: Any, expected: Any, name: str) -> float:
    maximum = 0.0
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            _fail(f"{name} keys mismatch")
        for key in expected:
            maximum = max(maximum, _compare_tree(actual[key], expected[key], f"{name}.{key}"))
        return maximum
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            _fail(f"{name} length mismatch")
        for index, (got, want) in enumerate(zip(actual, expected)):
            maximum = max(maximum, _compare_tree(got, want, f"{name}[{index}]"))
        return maximum
    if type(expected) is bool:
        if type(actual) is not bool or actual is not expected:
            _fail(f"{name} boolean mismatch")
        return 0.0
    if type(expected) is int:
        if type(actual) is not int or actual != expected:
            _fail(f"{name} integer mismatch")
        return 0.0
    if type(expected) is float:
        return _close(actual, expected, name)
    if actual != expected or type(actual) is not type(expected):
        _fail(f"{name} value/type mismatch")
    return 0.0


def verify_target_identity() -> dict[str, Any]:
    rows = []
    for relative, expected in EXPECTED_TARGET_HASHES.items():
        actual = _sha256_file(REPO_ROOT / relative)
        if actual != expected:
            _fail(f"reviewed target changed: {relative}")
        rows.append({"path": relative, "sha256": actual, "match": True})
    return {"commit": REVIEWED_COMMIT, "files": rows}


@lru_cache(maxsize=None)
def independent_geometry(L: int) -> dict[str, Any]:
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
    nearest = min(distances)
    cb = float(stats["prismatic_coefficient"])
    l_over_d = float(stats["L_D_ratio"])
    d_over_l = 2.0 * float(stats["r_over_l"])
    references = {"Cb": 0.8, "L_over_D": 8.57, "D_over_L": 0.508 / 4.356}
    values = {"Cb": cb, "L_over_D": l_over_d, "D_over_L": d_over_l}
    limits = {"Cb": 3.0, "L_over_D": 1.0, "D_over_L": 1.0}
    gates = {}
    for key, value in values.items():
        error = abs(value - references[key]) / references[key] * 100.0
        gates[key] = {
            "value": value,
            "reference": references[key],
            "rel_err_pct": error,
            "limit_pct": limits[key],
            "pass": error <= limits[key],
        }
    return {
        "shape_zyx": [nz, ny, nx],
        "solid_cells": int(stats["solid_cells"]),
        "bounds_xyz": bounds,
        "nearest_boundary_cells": nearest,
        "advective_round_trip_steps": 2.0 * nearest / U_IN,
        "acoustic_round_trip_steps": 2.0 * nearest / math.sqrt(1.0 / 3.0),
        "gates": gates,
        "all_geometry_gates_pass": all(gate["pass"] for gate in gates.values()),
    }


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


@lru_cache(maxsize=None)
def _mirror_indices(axis: int) -> torch.Tensor:
    velocities = C.tolist()
    mirrored = []
    for velocity in velocities:
        target = list(velocity)
        target[axis] *= -1
        mirrored.append(velocities.index(target))
    return torch.tensor(mirrored, dtype=torch.int64)


def _exact_free_slip(f: torch.Tensor, mask: torch.Tensor, axis: int) -> torch.Tensor:
    mirror = _mirror_indices(axis).to(f.device)
    return torch.where(mask.unsqueeze(0), f[mirror], f)


def _apply_variant(f: torch.Tensor, variant: str, u_in: float = U_IN) -> torch.Tensor:
    original = runner.non_equilibrium_far_field_bc_3d
    if variant == "baseline":
        return original(f, u_in=u_in, faces=ALL_FACES)
    if variant == "equilibrium_inlet":
        out = original(f, u_in=u_in, faces=ALL_FACES[1:])
        return _set_incoming_equilibrium(out, "x-", u_in)
    if variant == "full_zero_gradient_outlet":
        out = original(f, u_in=u_in, faces=ALL_FACES[:-1])
        out[:, :, :, -1] = out[:, :, :, -2]
        return out
    if variant == "dirichlet_sides":
        out = original(f, u_in=u_in, faces=("x-", "x+"))
        for face in ("y-", "y+", "z-", "z+"):
            out = _set_incoming_equilibrium(out, face, u_in)
        return out
    if variant == "free_slip_sides":
        out = original(f, u_in=u_in, faces=("x-", "x+"))
        for axis, face in ((1, "y-"), (1, "y+"), (2, "z-"), (2, "z+")):
            mask = torch.zeros(f.shape[1:], dtype=torch.bool, device=f.device)
            mask[_face_slice(face)] = True
            out = _exact_free_slip(out, mask, axis)
        return out
    raise ValueError(variant)


def _synthetic_state() -> torch.Tensor:
    shape = (19, 8, 8, 16)
    rho = torch.ones(shape[1:], dtype=torch.float64)
    ux = torch.full_like(rho, U_IN)
    uy = torch.zeros_like(rho)
    uz = torch.zeros_like(rho)
    equilibrium = equilibrium3d(rho, ux, uy, uz, device=torch.device("cpu"))
    z = torch.arange(shape[1], dtype=torch.float64)[:, None, None]
    y = torch.arange(shape[2], dtype=torch.float64)[None, :, None]
    x = torch.arange(shape[3], dtype=torch.float64)[None, None, :]
    phase = 0.37 * x + 0.51 * y - 0.29 * z
    perturbation = 1.0e-3 * torch.sin(phase)
    return equilibrium + perturbation.unsqueeze(0)


@lru_cache(maxsize=1)
def independent_synthetic_probe() -> dict[str, Any]:
    state = _synthetic_state()
    baseline = _apply_variant(state, "baseline")
    rows = []
    for variant in VARIANTS:
        out = _apply_variant(state, variant)
        delta = out - baseline
        max_abs = float(delta.abs().max())
        changed = int(torch.count_nonzero(delta))
        row: dict[str, Any] = {
            "variant": variant,
            "max_abs_population_delta": max_abs,
            "changed_populations": changed,
            "active": bool(max_abs > 1.0e-6),
        }
        if variant == "equilibrium_inlet":
            target = _far_field_equilibrium(state, U_IN)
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
            target = _far_field_equilibrium(state, U_IN)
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
            x_only = runner.non_equilibrium_far_field_bc_3d(state, u_in=U_IN, faces=("x-", "x+"))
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


def _series_metrics(run: dict[str, Any], *, domain_ftt: bool) -> dict[str, Any]:
    series = run["ct_series"]
    forces = run["force_series"]
    denominator = float(run["denominator"])
    mean_ct = sum(series) / len(series)
    mean_force = sum(forces) / len(forces)
    half = len(series) // 2
    left = series[:half]
    right = series[half:2 * half]
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    full_mean = sum(series) / len(series)
    half_mean = 0.5 * (left_mean + right_mean)
    half_diff = abs(left_mean - right_mean) / abs(half_mean) * 100.0 if half_mean else math.inf
    xs = list(range(len(right)))
    xm = sum(xs) / len(xs)
    ym = sum(right) / len(right)
    sxx = sum((x - xm) ** 2 for x in xs)
    sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, right))
    slope = sxy / sxx
    trend = abs(slope) * len(series) / abs(full_mean) * 100.0 if full_mean else math.inf
    trend_half = abs(slope) * len(right) / abs(full_mean) * 100.0 if full_mean else math.inf
    L = int(run["L"])
    ftt = (2 * L if domain_ftt else L) / U_IN
    warmup_ftt = DEFAULT_WARMUP / ftt
    return {
        "C_T": mean_ct,
        "force_mean": mean_force,
        "force_series": [value * denominator for value in series],
        "ct_series_sha256": _canonical_sha256(series),
        "flow_through_steps": ftt,
        "warmup_ftt": warmup_ftt,
        "sample_fraction": len(series) / DEFAULT_STEPS,
        "half_mean_diff_pct": half_diff,
        "trend_pct": trend,
        "trend_half_pct": trend_half,
        "n_blocks": int(math.floor(len(series) / ftt)),
        "stationary": False,
        "failed": "warmup_lt_2_ftt",
        "ci95_pct": None,
    }


def _independent_pairwise(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for i, left in enumerate(runs):
        for right in runs[i + 1:]:
            deltas = [abs(a - b) for a, b in zip(left["ct_series"], right["ct_series"])]
            mean_left = sum(left["ct_series"]) / len(left["ct_series"])
            mean_right = sum(right["ct_series"]) / len(right["ct_series"])
            symmetric = 0.5 * (mean_left + mean_right)
            rows.append({
                "left": left["variant"],
                "right": right["variant"],
                "mean_delta_pct": abs(mean_left - mean_right) / abs(symmetric) * 100.0,
                "max_abs_ct_delta": max(deltas),
                "max_abs_force_delta": max(deltas) * float(left["denominator"]),
            })
    return rows


def _independent_baseline_repeat(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {}
    for L in DEFAULT_LS:
        baseline = next(r for r in payload["runs"] if r["L"] == L and r["variant"] == "baseline" and not r["repeat"])
        repeat = next(r for r in payload["runs"] if r["L"] == L and r["variant"] == "baseline" and r["repeat"])
        result[str(L)] = {
            "max_abs_ct_delta": max(abs(a - b) for a, b in zip(baseline["ct_series"], repeat["ct_series"])),
            "max_abs_force_delta": max(abs(a - b) for a, b in zip(baseline["force_series"], repeat["force_series"])),
            "bitwise_identical": baseline["ct_series"] == repeat["ct_series"],
        }
    return result


def _independent_adjudication(payload: dict[str, Any]) -> dict[str, Any]:
    production_max_ct = max(row["max_abs_ct_delta"] for rows in payload["pairwise"].values() for row in rows)
    production_max_force = max(row["max_abs_force_delta"] for rows in payload["pairwise"].values() for row in rows)
    repeat_max = max(row["max_abs_ct_delta"] for row in payload["baseline_repeat"].values())
    supported = bool(
        production_max_ct == 0.0
        and production_max_force == 0.0
        and repeat_max == 0.0
        and payload["synthetic_probe"]["all_nonbaseline_active"]
        and payload["synthetic_probe"]["all_contracts_pass"]
    )
    return {
        "production_max_abs_ct_delta": production_max_ct,
        "production_max_abs_force_delta": production_max_force,
        "baseline_repeat_max_abs_ct_delta": repeat_max,
        "hypothesis_supported": supported,
        "label": "SUPPORTED" if supported else "FALSIFIED",
    }


def reproduce_target(payload: dict[str, Any]) -> dict[str, Any]:
    maximum = 0.0
    comparisons = 0
    run_rows = []
    for run in payload["runs"]:
        metrics = _series_metrics(run, domain_ftt=False)
        local = 0.0
        for key in ("C_T", "force_mean", "flow_through_steps"):
            local = max(local, _close(run[key], metrics[key], f"run.{run['run_id']}.{key}"))
        local = max(local, _compare_tree(run["force_series"], metrics["force_series"], f"run.{run['run_id']}.force_series"))
        if run["ct_series_sha256"] != metrics["ct_series_sha256"]:
            _fail(f"run hash mismatch: {run['run_id']}")
        for key in ("warmup_ftt", "sample_fraction", "half_mean_diff_pct", "trend_pct", "trend_half_pct", "n_blocks"):
            local = max(local, _close(run["stationarity"][key], metrics[key], f"run.{run['run_id']}.stationarity.{key}"))
        if run["stationarity"]["stationary"] is not False or run["stationarity"]["ci95_pct"] is not None:
            _fail(f"stationarity classification mismatch: {run['run_id']}")
        local = max(local, _compare_tree(run["geometry"], independent_geometry(run["L"]), f"run.{run['run_id']}.geometry"))
        comparisons += 1 + len(run["force_series"]) + 6 + 1
        maximum = max(maximum, local)
        run_rows.append({"run_id": run["run_id"], "max_abs_difference": local, "reproduced": True})
    pairwise_count = 0
    for L in DEFAULT_LS:
        local_runs = [r for r in payload["runs"] if r["L"] == L and not r["repeat"]]
        expected = _independent_pairwise(local_runs)
        local = _compare_tree(payload["pairwise"][str(L)], expected, f"pairwise.{L}")
        maximum = max(maximum, local)
        pairwise_count += len(expected)
    repeats = _independent_baseline_repeat(payload)
    maximum = max(maximum, _compare_tree(payload["baseline_repeat"], repeats, "baseline_repeat"))
    synthetic = independent_synthetic_probe()
    maximum = max(maximum, _compare_tree(payload["synthetic_probe"], synthetic, "synthetic_probe"))
    adjudication = _independent_adjudication(payload)
    for key in ("production_max_abs_ct_delta", "production_max_abs_force_delta", "baseline_repeat_max_abs_ct_delta", "hypothesis_supported", "label"):
        if key in ("hypothesis_supported", "label"):
            if payload["adjudication"][key] != adjudication[key]:
                _fail(f"adjudication mismatch: {key}")
        else:
            maximum = max(maximum, _close(payload["adjudication"][key], adjudication[key], f"adjudication.{key}"))
    if TARGET_MD.read_text(encoding="utf-8") != x120.render_markdown(payload):
        _fail("checked-in X120 Markdown does not match its renderer")
    return {
        "runs_reproduced": len(run_rows),
        "ct_samples_reproduced": sum(len(r["ct_series"]) for r in payload["runs"]),
        "force_samples_reproduced": sum(len(r["force_series"]) for r in payload["runs"]),
        "pairwise_rows_reproduced": pairwise_count,
        "baseline_repeats_reproduced": len(repeats),
        "synthetic_rows_reproduced": len(synthetic["rows"]),
        "scalar_and_tree_comparisons": comparisons + pairwise_count + len(repeats) + len(synthetic["rows"]) + 5,
        "max_relative_or_absolute_difference": maximum,
        "tolerance": {"relative": 1.0e-12, "absolute": 1.0e-15},
        "run_rows": run_rows,
    }


def corrected_payload(payload: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    for run in result["runs"]:
        run["flow_through_steps"] = 2.0 * run["L"] / U_IN
        run["stationarity"]["warmup_ftt"] = run["warmup_steps"] / run["flow_through_steps"]
    return result


def _validate_field(run: dict[str, Any]) -> None:
    field = run.get("field_midplane")
    expected_present = run["L"] == 20 and run["variant"] == "baseline" and not run["repeat"]
    if not expected_present:
        if field is not None:
            _fail(f"unexpected field payload: {run['run_id']}")
        return
    if not isinstance(field, dict):
        _fail("baseline field payload is missing")
    if field.get("step") != 80 or field.get("axis") != "y" or field.get("index") != 10:
        _fail("baseline field metadata mismatch")
    if _canonical_sha256(field) != EXPECTED_FIELD_SHA256:
        _fail("baseline field hash mismatch")
    for key in ("rho", "speed"):
        matrix = field.get(key)
        if not isinstance(matrix, list) or len(matrix) != 20 or any(not isinstance(row, list) or len(row) != 40 for row in matrix):
            _fail(f"baseline field {key} shape mismatch")
        if any(not _is_number(value) for row in matrix for value in row):
            _fail(f"baseline field {key} contains invalid values")
    solid = field.get("solid")
    if not isinstance(solid, list) or len(solid) != 20 or any(not isinstance(row, list) or len(row) != 40 for row in solid):
        _fail("baseline field solid shape mismatch")
    if any(type(value) is not bool for row in solid for value in row):
        _fail("baseline field solid mask must be boolean")


def strict_validate_payload(payload: dict[str, Any], expected_markdown: str | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        _fail("payload must be an object")
    required = {"schema", "prereg", "prereg_before_run", "created_at", "scope", "runs", "pairwise", "baseline_repeat", "synthetic_probe", "adjudication"}
    if set(payload) != required:
        _fail(f"top-level keys mismatch: {sorted(set(payload) ^ required)}")
    if payload["schema"] != x120.SCHEMA or payload["prereg"] != "prereg/X120.json" or payload["prereg_before_run"] is not True:
        _fail("schema/preregistration mismatch")
    if not isinstance(payload["created_at"], str) or not payload["created_at"]:
        _fail("created_at must be a non-empty string")
    expected_scope = {
        "Ls": [20, 30],
        "steps": 80,
        "warmup_steps": 20,
        "u_in": U_IN,
        "Re": 1000.0,
        "resolved_Re": 1000.0,
        "variants": list(VARIANTS),
        "remote_jobs": 0,
        "gpu_jobs": 0,
    }
    scope_diff = _compare_tree(payload["scope"], expected_scope, "scope")
    runs = payload["runs"]
    if not isinstance(runs, list) or len(runs) != 12:
        _fail("exactly 12 runs are required")
    expected_order = [(L, variant, False) for L in DEFAULT_LS for variant in VARIANTS]
    expected_order = expected_order[:5] + [(20, "baseline", True)] + expected_order[5:] + [(30, "baseline", True)]
    actual_order = [(r.get("L"), r.get("variant"), r.get("repeat")) for r in runs]
    if actual_order != expected_order:
        _fail("run order/identity mismatch")
    maximum = scope_diff
    for run in runs:
        run_id = run.get("run_id")
        expected_id = f"x120_L{run['L']}_{run['variant']}" + ("_repeat" if run["repeat"] else "")
        if run_id != expected_id:
            _fail(f"run_id mismatch: {run_id}")
        _require_bool(run["repeat"], f"{run_id}.repeat")
        _require_int(run["L"], f"{run_id}.L")
        _require_int(run["cells_total"], f"{run_id}.cells_total")
        _require_int(run["steps"], f"{run_id}.steps")
        _require_int(run["warmup_steps"], f"{run_id}.warmup_steps")
        _require_int(run["steps_completed"], f"{run_id}.steps_completed")
        _require_bool(run["finite"], f"{run_id}.finite")
        _require_bool(run["prereg_before_run"], f"{run_id}.prereg_before_run")
        if run["shape_zyx"] != [run["L"], run["L"], 2 * run["L"]] or run["cells_total"] != 2 * run["L"] ** 3:
            _fail(f"shape/cell metadata mismatch: {run_id}")
        if run["Re"] != 1000.0 or run["resolved_Re"] != 1000.0:
            _fail(f"Reynolds metadata mismatch: {run_id}")
        maximum = max(maximum, _close(run["Ma"], U_IN * math.sqrt(3.0), f"{run_id}.Ma"))
        if run["collision"] != "bgk_smag" or run["wall_treatment"] != "wall_model_slip/reichardt":
            _fail(f"collision/wall metadata mismatch: {run_id}")
        if run["steps"] != 80 or run["warmup_steps"] != 20 or run["steps_completed"] != 80 or run["finite"] is not True:
            _fail(f"step/finite metadata mismatch: {run_id}")
        if run["C_T_ref"] is not None or run["rel_err"] is not None or run["job_id"] is not None or run["prereg_before_run"] is not True:
            _fail(f"reference/job/prereg metadata mismatch: {run_id}")
        if run["ct_normalization"] != x120.CT_NORMALIZATION:
            _fail(f"C_T normalization mismatch: {run_id}")
        series = run["ct_series"]
        forces = run["force_series"]
        if not isinstance(series, list) or len(series) != 60 or any(not _is_number(v) for v in series):
            _fail(f"C_T series contract mismatch: {run_id}")
        if not isinstance(forces, list) or len(forces) != 60 or any(not _is_number(v) for v in forces):
            _fail(f"force series contract mismatch: {run_id}")
        metrics = _series_metrics(run, domain_ftt=True)
        for key in ("C_T", "force_mean", "flow_through_steps"):
            maximum = max(maximum, _close(run[key], metrics[key], f"{run_id}.{key}"))
        maximum = max(maximum, _compare_tree(forces, metrics["force_series"], f"{run_id}.force_series"))
        if run["ct_series_sha256"] != metrics["ct_series_sha256"]:
            _fail(f"C_T hash mismatch: {run_id}")
        maximum = max(maximum, _close(run["denominator"], 0.5 * U_IN * U_IN * run["reference_area"], f"{run_id}.denominator"))
        maximum = max(maximum, _close(run["s_per_step"], run["wall_s"] / 80.0, f"{run_id}.s_per_step"))
        stationarity = run["stationarity"]
        expected_stationarity = {
            "stationary": False,
            "label": "未定常",
            "warmup_ftt": metrics["warmup_ftt"],
            "sample_fraction": metrics["sample_fraction"],
            "half_mean_diff_pct": metrics["half_mean_diff_pct"],
            "trend_pct": metrics["trend_pct"],
            "trend_half_pct": metrics["trend_half_pct"],
            "ci95_pct": None,
            "n_blocks": metrics["n_blocks"],
            "failed": "warmup_lt_2_ftt",
            "note": "warmup below two flow-through times",
        }
        maximum = max(maximum, _compare_tree(stationarity, expected_stationarity, f"{run_id}.stationarity"))
        maximum = max(maximum, _compare_tree(run["geometry"], independent_geometry(run["L"]), f"{run_id}.geometry"))
        _validate_field(run)
    for L in DEFAULT_LS:
        local_runs = [r for r in runs if r["L"] == L and not r["repeat"]]
        maximum = max(maximum, _compare_tree(payload["pairwise"][str(L)], _independent_pairwise(local_runs), f"pairwise.{L}"))
    maximum = max(maximum, _compare_tree(payload["baseline_repeat"], _independent_baseline_repeat(payload), "baseline_repeat"))
    maximum = max(maximum, _compare_tree(payload["synthetic_probe"], independent_synthetic_probe(), "synthetic_probe"))
    adjudication = _independent_adjudication(payload)
    for key in ("production_max_abs_ct_delta", "production_max_abs_force_delta", "baseline_repeat_max_abs_ct_delta"):
        maximum = max(maximum, _close(payload["adjudication"][key], adjudication[key], f"adjudication.{key}"))
    if payload["adjudication"]["hypothesis_supported"] is not adjudication["hypothesis_supported"] or payload["adjudication"]["label"] != adjudication["label"]:
        _fail("adjudication classification mismatch")
    if expected_markdown is not None and expected_markdown != x120.render_markdown(payload):
        _fail("Markdown does not match the validated payload")
    return {"accepted": True, "max_difference": maximum}


def strict_validate_files(json_path: Path, markdown_path: Path) -> dict[str, Any]:
    payload = strict_json_load(json_path)
    return strict_validate_payload(payload, markdown_path.read_text(encoding="utf-8"))


def _set_path(payload: dict[str, Any], path: str, value: Any) -> None:
    target: Any = payload
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    last = parts[-1]
    if isinstance(target, list):
        target[int(last)] = value
    else:
        target[last] = value


def payload_mutations() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "class": "unbound_force_mean", "path": "runs.0.force_mean", "value": 123.0},
        {"id": "M02", "class": "unbound_reference_area", "path": "runs.0.reference_area", "value": 1.0},
        {"id": "M03", "class": "unbound_flow_through", "path": "runs.0.flow_through_steps", "value": 1.0},
        {"id": "M04", "class": "unbound_stationarity_warmup", "path": "runs.0.stationarity.warmup_ftt", "value": 123.0},
        {"id": "M05", "class": "unbound_stationarity_half_diff", "path": "runs.0.stationarity.half_mean_diff_pct", "value": 123.0},
        {"id": "M06", "class": "unbound_stationarity_trend", "path": "runs.0.stationarity.trend_pct", "value": 123.0},
        {"id": "M07", "class": "unbound_field_value", "path": "runs.0.field_midplane.speed.0.0", "value": 123.0},
        {"id": "M08", "class": "unbound_geometry_value", "path": "runs.0.geometry.gates.Cb.value", "value": 123.0},
        {"id": "M09", "class": "unbound_repeat_force_delta", "path": "baseline_repeat.20.max_abs_force_delta", "value": 123.0},
        {"id": "M10", "class": "unbound_synthetic_hash", "path": "synthetic_probe.baseline_sha256", "value": "0" * 64},
        {"id": "M11", "class": "unbound_synthetic_count", "path": "synthetic_probe.rows.1.changed_populations", "value": 0},
        {"id": "M12", "class": "unbound_synthetic_mass", "path": "synthetic_probe.rows.4.mass_delta", "value": 123.0},
        {"id": "M13", "class": "unbound_job_provenance", "path": "runs.0.job_id", "value": "fabricated"},
        {"id": "M14", "class": "unbound_run_prereg", "path": "runs.0.prereg_before_run", "value": False},
        {"id": "M15", "class": "unbound_scope_speed", "path": "scope.u_in", "value": 0.12},
        {"id": "M16", "class": "bool_int_type_confusion", "path": "runs.5.repeat", "value": 1},
    ]


def _target_accepts_payload(payload: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        x120.validate_payload(payload)
        return True, None
    except Exception as exc:  # target contract is intentionally probed, not trusted
        return False, f"{type(exc).__name__}: {exc}"


def _strict_accepts_payload(payload: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        strict_validate_payload(payload)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _run_target_check(json_path: Path) -> tuple[bool, int, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + str(REPO_ROOT)
    completed = subprocess.run(
        [sys.executable, str(TARGET_SCRIPT), "--check", "--out", str(json_path)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    output = (completed.stdout + completed.stderr).strip().splitlines()
    return completed.returncode == 0, completed.returncode, output[-1] if output else ""


def duplicate_key_probe() -> dict[str, Any]:
    text = TARGET_JSON.read_text(encoding="utf-8")
    needle = '"schema": "suboff-accuracy/x120-boundary-variants/v1"'
    replacement = '"schema": "wrong",\n  "schema": "suboff-accuracy/x120-boundary-variants/v1"'
    if text.count(needle) != 1:
        _fail("duplicate-key probe anchor not found exactly once")
    with tempfile.TemporaryDirectory(prefix="x133_duplicate_") as temporary:
        path = Path(temporary) / "duplicate.json"
        path.write_text(text.replace(needle, replacement), encoding="utf-8")
        target_accepted, rc, output = _run_target_check(path)
        try:
            strict_json_load(path)
            strict_accepted, strict_error = True, None
        except Exception as exc:
            strict_accepted, strict_error = False, f"{type(exc).__name__}: {exc}"
    return {
        "id": "M17",
        "class": "duplicate_json_key",
        "target_route": "--check",
        "target_accepted": target_accepted,
        "target_rc": rc,
        "target_output": output,
        "strict_accepted": strict_accepted,
        "strict_error": strict_error,
    }


def markdown_drift_probe() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x133_markdown_") as temporary:
        json_path = Path(temporary) / "X120_boundary_variants.json"
        md_path = Path(temporary) / "X120_boundary_variants.md"
        json_path.write_bytes(TARGET_JSON.read_bytes())
        md_path.write_text(TARGET_MD.read_text(encoding="utf-8") + "\nTampered Markdown.\n", encoding="utf-8")
        target_accepted, rc, output = _run_target_check(json_path)
        try:
            strict_validate_files(json_path, md_path)
            strict_accepted, strict_error = True, None
        except Exception as exc:
            strict_accepted, strict_error = False, f"{type(exc).__name__}: {exc}"
    return {
        "id": "M18",
        "class": "markdown_drift",
        "target_route": "--check",
        "target_accepted": target_accepted,
        "target_rc": rc,
        "target_output": output,
        "strict_accepted": strict_accepted,
        "strict_error": strict_error,
    }


def free_slip_counterexample() -> dict[str, Any]:
    state = _synthetic_state()
    exact = _apply_variant(state, "free_slip_sides")
    original = x120.free_slip_cells_3d

    def wrong_permutation(f: torch.Tensor, mask: torch.Tensor, axis: int = 0) -> torch.Tensor:
        del axis
        reverse = torch.arange(f.shape[0] - 1, -1, -1, device=f.device)
        return torch.where(mask.unsqueeze(0), f[reverse], f)

    x120.free_slip_cells_3d = wrong_permutation
    try:
        target_probe = x120.synthetic_probe()
    finally:
        x120.free_slip_cells_3d = original
    target_row = next(row for row in target_probe["rows"] if row["variant"] == "free_slip_sides")
    # Recompute the wrong arm explicitly so the strict comparison does not depend on target helpers.
    out = runner.non_equilibrium_far_field_bc_3d(state, u_in=U_IN, faces=("x-", "x+"))
    for axis, face in ((1, "y-"), (1, "y+"), (2, "z-"), (2, "z+")):
        mask = torch.zeros(state.shape[1:], dtype=torch.bool)
        mask[_face_slice(face)] = True
        out = wrong_permutation(out, mask, axis)
    mass_delta = float(out.sum() - exact.sum())
    strict_contract = bool(torch.equal(out, exact))
    x_only = runner.non_equilibrium_far_field_bc_3d(state, u_in=U_IN, faces=("x-", "x+"))
    exact_delta = exact - x_only
    return {
        "target_contract_pass": bool(target_row["contract_pass"]),
        "target_mass_delta": float(target_row["mass_delta"]),
        "target_reported_active": bool(target_row["active"]),
        "x120_state_exact_operator_max_delta_vs_x_only": float(exact_delta.abs().max()),
        "x120_state_exact_operator_changed_populations": int(torch.count_nonzero(exact_delta)),
        "strict_specular_contract_pass": strict_contract,
        "wrong_operator_mass_delta_vs_exact": mass_delta,
        "wrong_operator_max_abs_difference_vs_exact": float((out - exact).abs().max()),
        "wrong_operator": "masked reverse D3Q19 population permutation on each lateral face",
        "interpretation": "The wrong operator conserves total mass but is not the specular mirror map; X120's mass-only contract accepts it. On X120's direction-independent synthetic perturbation, the exact free-slip operator is itself a no-op relative to the x-only reference, so reported activity comes from omitting the original lateral boundary rather than demonstrating specular reflection.",
    }


def _domain_ftt_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for L in DEFAULT_LS:
        run = next(r for r in payload["runs"] if r["L"] == L and r["variant"] == "baseline" and not r["repeat"])
        reported = float(run["flow_through_steps"])
        correct = 2.0 * L / U_IN
        rows.append({
            "L": L,
            "x120_flow_through_steps": reported,
            "domain_flow_through_steps": correct,
            "ratio_correct_over_x120": correct / reported,
            "x120_warmup_ftt": float(run["stationarity"]["warmup_ftt"]),
            "domain_warmup_ftt": DEFAULT_WARMUP / correct,
            "classification_unchanged": True,
        })
    return rows


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X133-F1",
            "severity": "high_blocking",
            "title": "Domain flow-through is understated by 2x",
            "evidence": "X120 stores L/u_in although the production streamwise domain has nx=2L; domain FTT is 2L/u_in. Warmup FTT is therefore 2x too large at both scales.",
            "remediation": "Bind flow_through_steps to nx/u_in and recompute all stationarity metadata before H4/SP1 reuse.",
        },
        {
            "id": "X133-F2",
            "severity": "high_blocking",
            "title": "Evidence validator leaves force, area, stationarity, geometry and field values unbound",
            "evidence": "M01-M08 are accepted by X120 validate_payload; the strict reference rejects all eight.",
            "remediation": "Recompute force_mean, denominator, stationarity triple, geometry and field hash from raw evidence.",
        },
        {
            "id": "X133-F3",
            "severity": "high_blocking",
            "title": "Repeat, synthetic and provenance summaries are not validated",
            "evidence": "M09-M14 are accepted by X120 validate_payload, including a fabricated job_id and false per-run preregistration flag.",
            "remediation": "Validate repeat force deltas, synthetic hashes/counts/mass, job_id and per-run preregistration fields.",
        },
        {
            "id": "X133-F4",
            "severity": "medium_blocking",
            "title": "Scope speed and boolean/integer type confusion are accepted",
            "evidence": "M15 changes scope.u_in to 0.12 and M16 changes repeat=true to 1; X120 accepts both.",
            "remediation": "Use exact typed schemas for scope and run metadata; do not coerce repeat with bool().",
        },
        {
            "id": "X133-F5",
            "severity": "high_blocking",
            "title": "File-level --check accepts duplicate JSON keys and ignores Markdown drift",
            "evidence": "M17 duplicate schema key and M18 Markdown tamper both yield target rc=0; strict file validation rejects both.",
            "remediation": "Parse with duplicate-key rejection and compare checked-in Markdown to the validated renderer output.",
        },
        {
            "id": "X133-F6",
            "severity": "high_blocking",
            "title": "Free-slip contract checks mass only, not specular reflection",
            "evidence": "A masked reverse population permutation conserves mass and receives contract_pass=true from X120, but differs from the exact D3Q19 mirror map. On X120's direction-independent synthetic perturbation, the exact free-slip operator changes zero populations relative to the x-only reference, so reported activity comes from omitting the original lateral boundary.",
            "remediation": "Use a direction-dependent synthetic state and check the exact mirror map or an equivalent tangential-momentum/normal-reversal invariant, not mass alone.",
        },
    ]


def run_audit() -> dict[str, Any]:
    started = time.perf_counter()
    identity = verify_target_identity()
    payload = strict_json_load(TARGET_JSON)
    reproduction = reproduce_target(payload)
    corrected = corrected_payload(payload)
    corrected_check = strict_validate_payload(corrected, TARGET_MD.read_text(encoding="utf-8"))
    try:
        strict_validate_payload(payload, TARGET_MD.read_text(encoding="utf-8"))
        real_strict = {"accepted": True, "error": None}
    except Exception as exc:
        real_strict = {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
    mutation_rows = []
    for mutation in payload_mutations():
        mutated = copy.deepcopy(corrected)
        _set_path(mutated, mutation["path"], mutation["value"])
        target_accepted, target_error = _target_accepts_payload(mutated)
        strict_accepted, strict_error = _strict_accepts_payload(mutated)
        mutation_rows.append({
            "id": mutation["id"],
            "class": mutation["class"],
            "path": mutation["path"],
            "target_route": "validate_payload",
            "target_accepted": target_accepted,
            "target_error": target_error,
            "strict_accepted": strict_accepted,
            "strict_error": strict_error,
        })
    mutation_rows.extend([duplicate_key_probe(), markdown_drift_probe()])
    free_slip = free_slip_counterexample()
    domain_ftt = _domain_ftt_rows(payload)
    target_false_accepts = sum(row["target_accepted"] for row in mutation_rows)
    strict_rejections = sum(not row["strict_accepted"] for row in mutation_rows)
    hypothesis_supported = bool(
        reproduction["runs_reproduced"] == 12
        and reproduction["ct_samples_reproduced"] == 720
        and reproduction["force_samples_reproduced"] == 720
        and reproduction["pairwise_rows_reproduced"] == 20
        and reproduction["baseline_repeats_reproduced"] == 2
        and reproduction["synthetic_rows_reproduced"] == 5
        and reproduction["max_relative_or_absolute_difference"] <= 1.0e-12
        and target_false_accepts >= 16
        and strict_rejections == 18
        and all(abs(row["ratio_correct_over_x120"] - 2.0) <= 1.0e-12 for row in domain_ftt)
        and free_slip["target_contract_pass"] is True
        and free_slip["strict_specular_contract_pass"] is False
    )
    return {
        "schema": SCHEMA,
        "reviewed_commit": identity["commit"],
        "reviewed_files": identity["files"],
        "independence_limitations": [
            "The same executor performed the review; no second model or human repeated it.",
            "No production solver arm was rerun; reproduction uses the checked-in raw force histories.",
            "The synthetic operator probe shares production boundary primitives but uses an independent mirror-map implementation.",
        ],
        "scope": {
            "production_runs": 12,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "solver_steps": 0,
            "mutation_classes": 18,
        },
        "reproduction": reproduction,
        "corrected_baseline_strict_check": corrected_check,
        "real_x120_strict_check": real_strict,
        "domain_flow_through": domain_ftt,
        "mutations": mutation_rows,
        "target_false_accepts": target_false_accepts,
        "strict_rejections": strict_rejections,
        "free_slip_counterexample": free_slip,
        "findings": _findings(),
        "checks_not_run": [
            "production solver rerun",
            "remote or GPU computation",
            "main-anchor experimental C_T comparison",
            "full repository test suite",
            "independent second-model review",
        ],
        "overstated_claims_avoided": [
            "No physical boundary-sensitivity bound is claimed.",
            "No archived C_T is claimed stationary or experimentally accurate.",
            "The X120 qualitative non-stationary classification is not reversed.",
        ],
        "disposition": "REQUEST_CHANGES",
        "hypothesis_supported": hypothesis_supported,
        "status": "pending independent review",
        "resource": {"wall_s": time.perf_counter() - started, "remote_node_hours": 0.0, "gpu_hours": 0.0},
    }


def render_markdown(payload: dict[str, Any]) -> str:
    rep = payload["reproduction"]
    lines = [
        "# X133 — independent adversarial audit of X120",
        "",
        f"**Disposition:** `{payload['disposition']}`. X120 false accepts: **{payload['target_false_accepts']}/18**; X133 strict rejections: **{payload['strict_rejections']}/18**.",
        "",
        "## Scope and independence",
        "",
        f"- Reviewed commit: `{payload['reviewed_commit']}`.",
        "- Independently reconstructed run means, force series, hashes, pairwise rows, repeats, geometry and the synthetic probe from raw evidence.",
        "- No production solver step, remote job, GPU job, or physical C_T accuracy claim.",
        "- The same executor performed this review; no second model or human repeated it.",
        "",
        "## Reproduction",
        "",
        f"- Runs: **{rep['runs_reproduced']}/12**; C_T samples: **{rep['ct_samples_reproduced']}/720**; force samples: **{rep['force_samples_reproduced']}/720**.",
        f"- Pairwise rows: **{rep['pairwise_rows_reproduced']}/20**; baseline repeats: **{rep['baseline_repeats_reproduced']}/2**; synthetic rows: **{rep['synthetic_rows_reproduced']}/5**.",
        f"- Maximum reproduced difference: **{rep['max_relative_or_absolute_difference']:.3e}** (relative gate 1e-12, absolute gate 1e-15).",
        "",
        "## Domain flow-through correction",
        "",
        "| L | X120 FTT steps | domain FTT steps | correct/X120 | X120 warmup FTT | domain warmup FTT |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["domain_flow_through"]:
        lines.append(
            f"| {row['L']} | {row['x120_flow_through_steps']:.10g} | {row['domain_flow_through_steps']:.10g} | "
            f"{row['ratio_correct_over_x120']:.10g} | {row['x120_warmup_ftt']:.10g} | {row['domain_warmup_ftt']:.10g} |"
        )
    lines.extend([
        "",
        "The qualitative `未定常` classification is unchanged because both warmup values remain below two domain flow-through times.",
        "",
        "## Predeclared evidence mutations",
        "",
        "| id | class | X120 | X133 strict |",
        "|---|---|:---:|:---:|",
    ])
    for row in payload["mutations"]:
        lines.append(f"| {row['id']} | {row['class']} | {'ACCEPT' if row['target_accepted'] else 'REJECT'} | {'ACCEPT' if row['strict_accepted'] else 'REJECT'} |")
    lines.extend([
        "",
        "## Free-slip semantic counterexample",
        "",
        f"- X120 mass-only contract: **{payload['free_slip_counterexample']['target_contract_pass']}**.",
        f"- X120 reported free-slip activity: **{payload['free_slip_counterexample']['target_reported_active']}**.",
        f"- Exact free-slip operator changed populations on the X120 synthetic state: **{payload['free_slip_counterexample']['x120_state_exact_operator_changed_populations']}**.",
        f"- Exact specular contract for the wrong operator: **{payload['free_slip_counterexample']['strict_specular_contract_pass']}**.",
        f"- Wrong-operator mass delta: **{payload['free_slip_counterexample']['wrong_operator_mass_delta_vs_exact']:.3e}**.",
        f"- Wrong-operator maximum difference from the exact mirror map: **{payload['free_slip_counterexample']['wrong_operator_max_abs_difference_vs_exact']:.3e}**.",
        "",
        "## Severity-ranked findings",
        "",
    ])
    for finding in payload["findings"]:
        lines.extend([
            f"### {finding['id']} — {finding['severity']} — {finding['title']}",
            "",
            f"Evidence: {finding['evidence']}",
            "",
            f"Remediation: {finding['remediation']}",
            "",
        ])
    lines.extend([
        "## Checks not run",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend([
        "",
        "## Overstated claims avoided",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["overstated_claims_avoided"])
    lines.extend([
        "",
        "## Reproduction commands",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x133_x120_adversarial_audit.py --check",
        "PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x133_test_x120_adversarial_audit.py",
        "```",
        "",
        "`--check` writes deterministic JSON/Markdown evidence and exits 1 while the reviewed X120 defect is present.",
        "",
        f"Status: {payload['status']}.",
        "",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md.write_text(render_markdown(payload), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute the audit and write evidence")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    payload = run_audit()
    write_evidence(payload, args.out, args.md)
    print(
        "X133 audit: "
        f"runs={payload['reproduction']['runs_reproduced']}/12, "
        f"false_accepts={payload['target_false_accepts']}/18, "
        f"strict_rejections={payload['strict_rejections']}/18, "
        f"hypothesis_supported={payload['hypothesis_supported']}"
    )
    print(f"wrote {args.out} and {args.md}")
    if not payload["hypothesis_supported"]:
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
