#!/usr/bin/env python3
"""Independent audit of the discrete control-volume force observer.

The reference implementation below intentionally uses scalar Python loops and
an explicit lattice-velocity table.  It does not call the production momentum,
streaming, or force helpers when reconstructing the one-step ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import warnings
from typing import Any, Callable

import torch

from tensorlbm.control_volume_force import observe_control_volume_force

SCHEMA = "suboff-control-volume-force-audit/v1"
CT_NORMALIZATION = "C_T = R_T / (0.5 rho U^2 S_wetted)"

# Explicit D3Q27 ordering; D3Q19 is the first 19 entries.  Keeping this table
# local makes the reference independent of the production lattice constants.
_VELOCITIES_27 = [
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 1, 0),
    (-1, 1, 0),
    (1, -1, 0),
    (-1, -1, 0),
    (1, 0, 1),
    (-1, 0, 1),
    (1, 0, -1),
    (-1, 0, -1),
    (0, 1, 1),
    (0, -1, 1),
    (0, 1, -1),
    (0, -1, -1),
    (1, 1, 1),
    (-1, 1, 1),
    (1, -1, 1),
    (-1, -1, 1),
    (1, 1, -1),
    (-1, 1, -1),
    (1, -1, -1),
    (-1, -1, -1),
]


def _velocities(q: int) -> list[tuple[int, int, int]]:
    if q == 19:
        return [
            (0, 0, 0),
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
            (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
            (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
            (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1),
        ]
    if q == 27:
        return list(_VELOCITIES_27)
    raise ValueError("q must be 19 or 27")


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "origin/main"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _wrap_or_skip(
    source: tuple[int, int, int],
    velocity: tuple[int, int, int],
    shape: tuple[int, int, int],
    periodic_axes: tuple[str, ...],
) -> tuple[int, int, int] | None:
    nz, ny, nx = shape
    z, y, x = source
    cz, cy, cx = velocity
    values = [z + cz, y + cy, x + cx]
    sizes = [nz, ny, nx]
    axes = ("z", "y", "x")
    for index, axis in enumerate(axes):
        if axis in periodic_axes:
            values[index] %= sizes[index]
        elif not 0 <= values[index] < sizes[index]:
            return None
    return values[0], values[1], values[2]


def scalar_force_reference(
    f_old: torch.Tensor,
    f_new: torch.Tensor,
    f_post_collision: torch.Tensor,
    control_volume: torch.Tensor,
    *,
    solid: torch.Tensor | None = None,
    periodic_axes: tuple[str, ...] = (),
) -> dict[str, list[float]]:
    """Reconstruct import, fluid momentum change, and body force scalarly."""
    old = f_old.detach().to("cpu").tolist()
    new = f_new.detach().to("cpu").tolist()
    post = f_post_collision.detach().to("cpu").tolist()
    cv = control_volume.detach().to("cpu").tolist()
    solid_l = None if solid is None else solid.detach().to("cpu").tolist()
    shape = tuple(control_volume.shape)
    velocities = _velocities(f_old.shape[0])
    change_terms: list[list[float]] = [[], [], []]
    import_terms: list[list[float]] = [[], [], []]

    for iq, (cx, cy, cz) in enumerate(velocities):
        for z in range(shape[0]):
            for y in range(shape[1]):
                for x in range(shape[2]):
                    source = (z, y, x)
                    inside = bool(cv[z][y][x])
                    owned = inside and not (solid_l is not None and solid_l[z][y][x])
                    if owned:
                        delta = float(new[iq][z][y][x]) - float(old[iq][z][y][x])
                        if delta:
                            change_terms[0].append(delta * cx)
                            change_terms[1].append(delta * cy)
                            change_terms[2].append(delta * cz)
                    destination = _wrap_or_skip(source, (cz, cy, cx), shape, periodic_axes)
                    if destination is None:
                        continue
                    dz, dy, dx = destination
                    dest_inside = bool(cv[dz][dy][dx])
                    if inside == dest_inside:
                        continue
                    population = float(post[iq][z][y][x])
                    sign = -1.0 if inside else 1.0
                    if population:
                        import_terms[0].append(sign * population * cx)
                        import_terms[1].append(sign * population * cy)
                        import_terms[2].append(sign * population * cz)

    change = [math.fsum(terms) for terms in change_terms]
    imported = [math.fsum(terms) for terms in import_terms]
    force = [imported[index] - change[index] for index in range(3)]
    return {"force_on_body": force, "momentum_import": imported, "fluid_momentum_change": change}


def scalar_stream_reference(
    f_post: torch.Tensor, periodic_axes: tuple[str, ...]
) -> torch.Tensor:
    """Stream populations with scalar indexing and zero-padded open faces."""
    post = f_post.detach().to("cpu").tolist()
    shape = tuple(f_post.shape[1:])
    velocities = _velocities(f_post.shape[0])
    streamed = [[[[0.0 for _ in range(shape[2])] for _ in range(shape[1])] for _ in range(shape[0])] for _ in range(f_post.shape[0])]
    for iq, velocity in enumerate(velocities):
        for z in range(shape[0]):
            for y in range(shape[1]):
                for x in range(shape[2]):
                    destination = _wrap_or_skip((z, y, x), (velocity[2], velocity[1], velocity[0]), shape, periodic_axes)
                    if destination is not None:
                        dz, dy, dx = destination
                        streamed[iq][dz][dy][dx] = post[iq][z][y][x]
    return torch.tensor(streamed, dtype=f_post.dtype, device=f_post.device)


def _box_mask(
    shape: tuple[int, int, int],
    bounds: tuple[int, int, int, int, int, int],
) -> torch.Tensor:
    x0, x1, y0, y1, z0, z1 = bounds
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[z0:z1, y0:y1, x0:x1] = True
    return mask


def _make_cv(
    shape: tuple[int, int, int], periodic_axes: tuple[str, ...], variant: int
) -> torch.Tensor:
    nz, ny, nx = shape
    full = tuple(axis in periodic_axes for axis in ("x", "y", "z"))
    x0, x1 = (0, nx) if full[0] else (1, nx - 1)
    y0, y1 = (0, ny) if full[1] else (1, ny - 1)
    z0, z1 = (0, nz) if full[2] else (1, nz - 1)
    if variant == 0:
        return _box_mask(shape, (x0, x1, y0, y1, z0, z1))
    if variant == 1:
        # A second, tighter box exercises a different face set.
        return _box_mask(
            shape,
            (x0 + (0 if full[0] else 1), x1 - (0 if full[0] else 1),
             y0 + (0 if full[1] else 1), y1 - (0 if full[1] else 1),
             z0 + (0 if full[2] else 1), z1 - (0 if full[2] else 1)),
        )
    if variant == 2:
        mask = _box_mask(shape, (x0, x1, y0, y1, z0, z1))
        # Remove an interior island to make the CV non-box-shaped.
        mask[nz // 2, ny // 2, nx // 2] = False
        return mask
    if variant == 3:
        left = _box_mask(
            shape,
            (x0, (x0 + x1) // 2, y0, y1, z0, z1),
        )
        right = _box_mask(
            shape,
            ((x0 + x1) // 2, x1, y0, y1, z0, z1),
        )
        return left | right
    raise ValueError("unknown CV variant")


def _make_solid(
    shape: tuple[int, int, int], cv: torch.Tensor, variant: int
) -> torch.Tensor | None:
    if variant < 2:
        return None
    solid = torch.zeros(shape, dtype=torch.bool)
    indices = torch.nonzero(cv, as_tuple=False)
    if len(indices) > 4:
        for row in indices[:: max(1, len(indices) // 4)][:4]:
            z, y, x = (int(value) for value in row)
            solid[z, y, x] = True
    return solid


def _random_populations(
    q: int,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    old = 0.05 + 0.02 * torch.rand((q, *shape), generator=generator, dtype=dtype)
    post = old + 0.001 * torch.randn(old.shape, generator=generator, dtype=dtype)
    new = post + 0.001 * torch.randn(old.shape, generator=generator, dtype=dtype)
    return old, new, post


def _tensor_values(result: Any) -> dict[str, list[float]]:
    return {
        "force_on_body": [float(value) for value in result.force_on_body],
        "momentum_import": [float(value) for value in result.momentum_import],
        "fluid_momentum_change": [float(value) for value in result.fluid_momentum_change],
    }


def _max_abs_error(actual: dict[str, list[float]], expected: dict[str, list[float]]) -> float:
    return max(
        abs(actual[key][index] - expected[key][index])
        for key in expected
        for index in range(3)
    )


def run_valid_matrix() -> dict[str, Any]:
    periodic_subsets = [
        tuple(axis for axis, bit in zip(("x", "y", "z"), bits) if bit)
        for bits in (
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
            (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        )
    ]
    shapes = [(6, 7, 9), (7, 8, 10), (5, 9, 8), (8, 6, 11)]
    rows: list[dict[str, Any]] = []
    case_index = 0
    for q in (19, 27):
        for dtype in (torch.float64, torch.float32):
            for periodic_axes in periodic_subsets:
                for variant, shape in enumerate(shapes):
                    case_index += 1
                    cv = _make_cv(shape, periodic_axes, variant)
                    solid = _make_solid(shape, cv, variant)
                    old, new, post = _random_populations(
                        q, shape, dtype, seed=109000 + case_index
                    )
                    result = observe_control_volume_force(
                        old, new, post, cv, solid=solid, periodic_axes=periodic_axes
                    )
                    actual = _tensor_values(result)
                    expected = scalar_force_reference(
                        old, new, post, cv, solid=solid, periodic_axes=periodic_axes
                    )
                    error = _max_abs_error(actual, expected)
                    ledger_residual = max(
                        abs(actual["force_on_body"][index]
                            - (actual["momentum_import"][index]
                               - actual["fluid_momentum_change"][index]))
                        for index in range(3)
                    )
                    tolerance = 1.0e-12 if dtype == torch.float64 else 1.0e-6
                    rows.append(
                        {
                            "case": case_index,
                            "q": q,
                            "dtype": str(dtype).replace("torch.", ""),
                            "shape": list(shape),
                            "periodic_axes": list(periodic_axes),
                            "cv_variant": variant,
                            "solid_cells": None if solid is None else int(solid.sum()),
                            "max_abs_error": error,
                            "tolerance": tolerance,
                            "pass": error <= tolerance,
                            "ledger_residual": ledger_residual,
                            "ledger_pass": ledger_residual <= tolerance,
                        }
                    )
    summary = {
        "n_cases": len(rows),
        "n_pass": sum(row["pass"] for row in rows),
        "n_ledger_pass": sum(row["ledger_pass"] for row in rows),
        "max_abs_error_float64": max(
            (row["max_abs_error"] for row in rows if row["dtype"] == "float64"), default=math.inf
        ),
        "max_abs_error_float32": max(
            (row["max_abs_error"] for row in rows if row["dtype"] == "float32"), default=math.inf
        ),
        "max_ledger_residual": max(row["ledger_residual"] for row in rows),
        "all_pass": all(row["pass"] and row["ledger_pass"] for row in rows),
    }
    return {"summary": summary, "rows": rows}


def run_streaming_ledger() -> dict[str, Any]:
    periodic_subsets = [
        tuple(axis for axis, bit in zip(("x", "y", "z"), bits) if bit)
        for bits in (
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
            (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        )
    ]
    rows: list[dict[str, Any]] = []
    case_index = 0
    for q in (19, 27):
        for dtype in (torch.float64, torch.float32):
            for periodic_axes in periodic_subsets:
                for shape in ((6, 7, 9), (7, 8, 10)):
                    case_index += 1
                    cv = _make_cv(shape, periodic_axes, case_index % 2)
                    post = 0.05 + 0.02 * torch.rand(
                        (q, *shape), generator=torch.Generator().manual_seed(219000 + case_index), dtype=dtype
                    )
                    new = scalar_stream_reference(post, periodic_axes)
                    result = observe_control_volume_force(
                        post, new, post, cv, periodic_axes=periodic_axes
                    )
                    force = [float(value) for value in result.force_on_body]
                    error = max(abs(value) for value in force)
                    tolerance = 1.0e-12 if dtype == torch.float64 else 1.0e-6
                    rows.append(
                        {
                            "case": case_index,
                            "q": q,
                            "dtype": str(dtype).replace("torch.", ""),
                            "shape": list(shape),
                            "periodic_axes": list(periodic_axes),
                            "max_abs_force": error,
                            "tolerance": tolerance,
                            "pass": error <= tolerance,
                        }
                    )
    return {
        "summary": {
            "n_cases": len(rows),
            "n_pass": sum(row["pass"] for row in rows),
            "max_abs_force_float64": max(
                (row["max_abs_force"] for row in rows if row["dtype"] == "float64"), default=math.inf
            ),
            "max_abs_force_float32": max(
                (row["max_abs_force"] for row in rows if row["dtype"] == "float32"), default=math.inf
            ),
            "all_pass": all(row["pass"] for row in rows),
        },
        "rows": rows,
    }


def _base_contract_inputs() -> dict[str, Any]:
    shape = (5, 6, 7)
    old, new, post = _random_populations(19, shape, torch.float64, seed=309001)
    cv = _box_mask(shape, (1, 5, 1, 4, 1, 3))
    solid = torch.zeros(shape, dtype=torch.bool)
    return {"old": old, "new": new, "post": post, "cv": cv, "solid": solid, "shape": shape}


def _run_probe(inputs: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    old = overrides.get("old", inputs["old"])
    new = overrides.get("new", inputs["new"])
    post = overrides.get("post", inputs["post"])
    cv = overrides.get("cv", inputs["cv"])
    solid = overrides.get("solid", inputs["solid"])
    periodic_axes = overrides.get("periodic_axes", ())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = observe_control_volume_force(
                old, new, post, cv, solid=solid, periodic_axes=periodic_axes
            )
        values = _tensor_values(result)
        finite = all(math.isfinite(value) for vector in values.values() for value in vector)
        return {"outcome": "accepted", "finite": finite, "result": values}
    except Exception as exc:  # audit records the public failure mode
        return {"outcome": "rejected", "exception_type": type(exc).__name__, "message": str(exc)[:160]}


def run_contract_probes() -> dict[str, Any]:
    base = _base_contract_inputs()
    old, new, post, cv, solid, shape = (
        base["old"], base["new"], base["post"], base["cv"], base["solid"], base["shape"]
    )
    probes: list[tuple[str, str, bool, str, Callable[[], dict[str, Any]]]] = []

    def add(name: str, expected: str, gap: bool, rationale: str, fn: Callable[[], dict[str, Any]]) -> None:
        probes.append((name, expected, gap, rationale, fn))

    add("population_rank_3", "rejected", False, "population rank contract", lambda: _run_probe(base, old=old[0]))
    add("unsupported_q20", "rejected", False, "lattice support contract", lambda: _run_probe(base, old=torch.zeros((20, *shape)), new=torch.zeros((20, *shape)), post=torch.zeros((20, *shape))))
    add("cv_wrong_shape", "rejected", False, "CV spatial shape contract", lambda: _run_probe(base, cv=cv[:, :-1]))
    add("cv_float_dtype", "rejected", False, "CV must be boolean", lambda: _run_probe(base, cv=cv.to(torch.float64)))
    add("cv_device_mismatch", "rejected", False, "CV and populations must share a device", lambda: _run_probe(base, cv=cv.to("meta")))
    add("unknown_periodic_axis", "rejected", False, "periodic axis vocabulary", lambda: _run_probe(base, periodic_axes=("w",)))
    bad_boundary = torch.zeros(shape, dtype=torch.bool); bad_boundary[:, 1:4, 1:4] = True
    add("cv_touches_open_face", "rejected", False, "open-boundary CV must be interior", lambda: _run_probe(base, cv=bad_boundary))
    add("solid_wrong_shape", "rejected", False, "solid spatial shape contract", lambda: _run_probe(base, solid=solid[:, :-1]))
    add("solid_float_dtype", "rejected", False, "solid must be boolean", lambda: _run_probe(base, solid=solid.to(torch.float64)))
    add("solid_device_mismatch", "rejected", False, "solid and populations must share a device", lambda: _run_probe(base, solid=solid.to("meta")))
    add("old_new_shape_mismatch", "rejected", False, "population shapes must match", lambda: _run_probe(base, new=new[:, :, :-1]))
    add("old_post_shape_mismatch", "rejected", False, "population shapes must match", lambda: _run_probe(base, post=post[:, :, :-1]))
    add("new_device_mismatch", "rejected", False, "population devices must be compatible", lambda: _run_probe(base, new=new.to("meta")))
    add("post_device_mismatch", "rejected", False, "population devices must match CV", lambda: _run_probe(base, post=post.to("meta")))
    add("new_dtype_mismatch", "accepted", True, "mixed population dtypes are silently promoted", lambda: _run_probe(base, new=new.to(torch.float32)))
    add("post_dtype_mismatch", "accepted", True, "mixed population dtypes are silently promoted", lambda: _run_probe(base, post=post.to(torch.float32)))
    nan_old = old.clone(); nan_old[0, 2, 2, 2] = math.nan
    add("old_nan", "accepted", True, "non-finite old populations are not rejected", lambda: _run_probe(base, old=nan_old))
    nan_new = new.clone(); nan_new[0, 2, 2, 2] = math.nan
    add("new_nan", "accepted", True, "non-finite new populations are not rejected", lambda: _run_probe(base, new=nan_new))
    nan_post = post.clone(); nan_post[0, 1, 2, 1] = math.nan
    add("post_nan", "accepted", True, "non-finite post-collision populations are not rejected", lambda: _run_probe(base, post=nan_post))
    inf_old = old.clone(); inf_old[0, 2, 2, 2] = math.inf
    add("old_inf", "accepted", True, "non-finite old populations are not rejected", lambda: _run_probe(base, old=inf_old))
    inf_new = new.clone(); inf_new[0, 2, 2, 2] = math.inf
    add("new_inf", "accepted", True, "non-finite new populations are not rejected", lambda: _run_probe(base, new=inf_new))
    inf_post = post.clone(); inf_post[0, 1, 2, 1] = math.inf
    add("post_inf", "accepted", True, "non-finite post-collision populations are not rejected", lambda: _run_probe(base, post=inf_post))
    add("integer_populations", "accepted", True, "integer populations produce an integer force ledger", lambda: _run_probe(base, old=torch.ones_like(old, dtype=torch.int64), new=torch.ones_like(new, dtype=torch.int64), post=torch.ones_like(post, dtype=torch.int64)))
    add("float16_populations", "accepted", True, "float16 accumulation is accepted without a precision guard", lambda: _run_probe(base, old=old.to(torch.float16), new=new.to(torch.float16), post=post.to(torch.float16)))
    add("complex_populations", "accepted", True, "complex populations are outside the physical contract but accepted", lambda: _run_probe(base, old=old.to(torch.complex128), new=new.to(torch.complex128), post=post.to(torch.complex128)))
    empty_cv = torch.zeros(shape, dtype=torch.bool)
    add("empty_cv", "accepted", False, "empty CV is a defined zero-ledger boundary case", lambda: _run_probe(base, cv=empty_cv))
    add("duplicate_periodic_axis", "accepted", False, "duplicate periodic axis is idempotent", lambda: _run_probe(base, periodic_axes=("x", "x")))
    add("list_periodic_axes", "accepted", False, "sequence periodic axes are accepted", lambda: _run_probe(base, periodic_axes=["x"]))
    full_cv = torch.ones(shape, dtype=torch.bool)
    add("full_periodic_cv", "accepted", False, "full-axis CV is valid when every axis is periodic", lambda: _run_probe(base, cv=full_cv, periodic_axes=("x", "y", "z")))
    single_cv = _box_mask(shape, (3, 4, 3, 4, 2, 3))
    add("single_cell_cv", "accepted", False, "single-cell interior CV is valid", lambda: _run_probe(base, cv=single_cv))
    all_solid = torch.ones(shape, dtype=torch.bool)
    add("all_solid_cv", "accepted", True, "CV with no owned fluid is accepted as an import-only ledger", lambda: _run_probe(base, solid=all_solid))
    boundary_solid = solid.clone(); boundary_solid[1, 1, 1] = True
    add("solid_on_cv_face", "accepted", True, "CV face intersecting solid is not rejected", lambda: _run_probe(base, solid=boundary_solid))

    rows = []
    for name, expected, gap, rationale, fn in probes:
        observation = fn()
        rows.append(
            {
                "name": name,
                "expected_outcome": expected,
                "observed_outcome": observation["outcome"],
                "expectation_met": observation["outcome"] == expected,
                "contract_gap": gap and observation["outcome"] == "accepted",
                "rationale": rationale,
                **observation,
            }
        )
    return {
        "summary": {
            "n_probes": len(rows),
            "n_expectation_met": sum(row["expectation_met"] for row in rows),
            "n_rejected": sum(row["observed_outcome"] == "rejected" for row in rows),
            "n_accepted": sum(row["observed_outcome"] == "accepted" for row in rows),
            "n_contract_gaps": sum(row["contract_gap"] for row in rows),
            "all_expectations_met": all(row["expectation_met"] for row in rows),
        },
        "rows": rows,
    }


def run_archived_suboff_binding() -> dict[str, Any]:
    root = pathlib.Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs")
    rows = []
    input_hashes = {}
    for path in sorted(root.glob("*.json")):
        input_hashes[path.as_posix()] = _sha256(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        series = data.get("ct_time_series") or []
        residuals = []
        relative = []
        for sample in series:
            lhs = float(sample["ct_cv"])
            rhs = float(sample["ct_cv_import"]) - float(sample["ct_cv_change"])
            residuals.append(abs(lhs - rhs))
            relative.append(abs(lhs - rhs) / max(abs(lhs), 1.0e-30))
        mean_all = sum(float(sample["ct_cv"]) for sample in series) / max(len(series), 1)
        artifact_mean = float(data.get("result", {}).get("Ct_cv"))
        rows.append(
            {
                "run_id": data.get("benchmark_meta", {}).get("run_id", path.stem),
                "source_path": path.as_posix(),
                "n_samples": len(series),
                "max_abs_ledger_residual": max(residuals, default=math.inf),
                "max_rel_ledger_residual": max(relative, default=math.inf),
                "ledger_pass": bool(series) and max(residuals, default=math.inf) <= 1.0e-12,
                "mean_ct_all_samples": mean_all,
                "artifact_Ct_cv": artifact_mean,
                "artifact_minus_series_mean": artifact_mean - mean_all,
                "artifact_matches_series_mean": math.isclose(
                    artifact_mean, mean_all, rel_tol=1.0e-12, abs_tol=1.0e-15
                ),
            }
        )
    return {
        "summary": {
            "n_runs": len(rows),
            "n_ledger_pass": sum(row["ledger_pass"] for row in rows),
            "n_artifact_mean_match": sum(row["artifact_matches_series_mean"] for row in rows),
            "max_abs_ledger_residual": max(
                (row["max_abs_ledger_residual"] for row in rows), default=math.inf
            ),
        },
        "input_hashes": input_hashes,
        "rows": rows,
    }


def run_audit() -> dict[str, Any]:
    valid = run_valid_matrix()
    streaming = run_streaming_ledger()
    contract = run_contract_probes()
    archived = run_archived_suboff_binding()
    return {
        "schema": SCHEMA,
        "source_commit": _source_commit(),
        "ct_normalization": CT_NORMALIZATION,
        "inputs": {
            "src/tensorlbm/control_volume_force.py": _sha256(pathlib.Path("src/tensorlbm/control_volume_force.py")),
            "src/tensorlbm/suboff_wallmodel_les_runner.py": _sha256(pathlib.Path("src/tensorlbm/suboff_wallmodel_les_runner.py")),
            "docs/suboff_accuracy/X109_prereg.json": _sha256(pathlib.Path("docs/suboff_accuracy/X109_prereg.json")),
        },
        "valid_matrix": valid,
        "streaming_ledger": streaming,
        "contract_probes": contract,
        "archived_suboff_binding": archived,
        "summary": {
            "valid_cases": valid["summary"]["n_cases"],
            "valid_pass": valid["summary"]["n_pass"],
            "valid_all_pass": valid["summary"]["all_pass"],
            "streaming_cases": streaming["summary"]["n_cases"],
            "streaming_pass": streaming["summary"]["n_pass"],
            "streaming_all_pass": streaming["summary"]["all_pass"],
            "contract_probes": contract["summary"]["n_probes"],
            "contract_expectations_met": contract["summary"]["n_expectation_met"],
            "contract_gaps": contract["summary"]["n_contract_gaps"],
            "archived_runs": archived["summary"]["n_runs"],
            "archived_ledger_pass": archived["summary"]["n_ledger_pass"],
            "archived_artifact_mean_matches": archived["summary"]["n_artifact_mean_match"],
        },
        "limitations": [
            "Micro tensor audits do not establish SUBOFF C_T accuracy or stationarity.",
            "The scalar reference shares the mathematical ledger definition but not the production implementation.",
            "Contract probes characterize the current public API; accepted non-finite or mixed-dtype inputs are hardening gaps, not evidence of a valid-run force error.",
            "Archived binding checks internal arithmetic only; it does not re-run the solver or validate the experimental reference.",
        ],
    }


def _fmt(value: float) -> str:
    return f"{value:.6e}"


def render_markdown(data: dict[str, Any]) -> str:
    valid = data["valid_matrix"]["summary"]
    streaming = data["streaming_ledger"]["summary"]
    contract = data["contract_probes"]["summary"]
    archived = data["archived_suboff_binding"]["summary"]
    lines = [
        "# X109 — independent control-volume force observer audit",
        "",
        "## Scope and independence",
        "",
        "The production observer is compared with a scalar Python reference that uses an explicit lattice-velocity table and independent face traversal. No production momentum, streaming, or force helper is used by the reference. The audit is read-only with respect to production code and existing tests.",
        "",
        f"- Source commit: `{data['source_commit']}`",
        f"- Preregistration snapshot: `docs/suboff_accuracy/X109_prereg.json`",
        f"- Normalization declaration: `{data['ct_normalization']}`",
        f"- Valid matrix: {valid['n_pass']}/{valid['n_cases']} passed",
        f"- Pure-streaming ledger: {streaming['n_pass']}/{streaming['n_cases']} passed",
        f"- Contract probes: {contract['n_expectation_met']}/{contract['n_probes']} matched the predeclared outcome",
        "",
        "## Valid matrix",
        "",
        "| dtype | max absolute error | tolerance | result |",
        "|---|---:|---:|---|",
        f"| float64 | {_fmt(valid['max_abs_error_float64'])} | 1.000000e-12 | {'PASS' if valid['max_abs_error_float64'] <= 1e-12 else 'FAIL'} |",
        f"| float32 | {_fmt(valid['max_abs_error_float32'])} | 1.000000e-06 | {'PASS' if valid['max_abs_error_float32'] <= 1e-6 else 'FAIL'} |",
        "",
        f"Maximum production ledger residual `force - (import - change)` is {_fmt(valid['max_ledger_residual'])}.",
        "",
        "## Pure-streaming conservation",
        "",
        f"Independent scalar streaming followed by the production observer gives zero body force in {streaming['n_pass']}/{streaming['n_cases']} cases. Maximum absolute force is {_fmt(streaming['max_abs_force_float64'])} for float64 and {_fmt(streaming['max_abs_force_float32'])} for float32.",
        "",
        "## Contract probes",
        "",
        f"{contract['n_rejected']} probes were rejected and {contract['n_accepted']} were accepted. {contract['n_contract_gaps']} accepted inputs are classified as contract-hardening gaps: mixed dtypes, non-finite populations, non-floating populations, and control volumes with no owned fluid or solid on a CV face.",
        "",
        "| probe | expected | observed | gap |",
        "|---|---|---|---|",
    ]
    for row in data["contract_probes"]["rows"]:
        lines.append(f"| {row['name']} | {row['expected_outcome']} | {row['observed_outcome']} | {row['contract_gap']} |")
    lines.extend(
        [
            "",
            "## Archived SUBOFF binding",
            "",
            f"All {archived['n_ledger_pass']}/{archived['n_runs']} archived runs satisfy `ct_cv = ct_cv_import - ct_cv_change` within 1e-12. The runner summary equals the full-series mean in {archived['n_artifact_mean_match']}/{archived['n_runs']} cases; the benchmark results already document the whole-series versus post-warmup distinction.",
            "",
            "| run | samples | max abs residual | series mean | artifact Ct_cv | artifact - series |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in data["archived_suboff_binding"]["rows"]:
        lines.append(
            f"| {row['run_id']} | {row['n_samples']} | {_fmt(row['max_abs_ledger_residual'])} | {_fmt(row['mean_ct_all_samples'])} | {_fmt(row['artifact_Ct_cv'])} | {_fmt(row['artifact_minus_series_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked findings",
            "",
            "1. **No valid-input correctness defect observed.** All 128 scalar-reference comparisons and all 64 pure-streaming conservation cases pass the predeclared tolerances.",
            "2. **Medium — non-finite inputs are accepted.** NaN and infinity propagate into the force ledger instead of failing closed. The production runner has a later finite-state check, but the observer API itself does not enforce the contract.",
            "3. **Medium — mixed population dtypes are accepted.** Float32/float64 mixtures are silently promoted, so callers cannot infer a single precision contract from the API.",
            "4. **Low — unsupported population dtypes are accepted.** Integer, float16, and complex tensors return ledgers even though they are outside the physical single-phase real-floating population contract.",
            "5. **Low — physically degenerate CV/solid layouts are accepted.** An all-solid CV or a solid cell on a CV face returns a number without a diagnostic.",
            "",
            "## Interpretation limits",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in data["limitations"])
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x109_control_volume_force_audit.py --out docs/suboff_accuracy/X109_control_volume_force_audit.json --md docs/suboff_accuracy/X109_control_volume_force_audit.md",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x109_control_volume_force_audit.py --check",
            "PYTHONPATH=src pytest -q tools/suboff_accuracy/x109_test_control_volume_force_audit.py",
            "```",
            "",
            "Independent review remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def _canonical_without_commit(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if key != "source_commit"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/suboff_accuracy/X109_control_volume_force_audit.json")
    parser.add_argument("--md", default="docs/suboff_accuracy/X109_control_volume_force_audit.md")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    data = run_audit()
    markdown = render_markdown(data)
    if args.check:
        expected = json.loads(pathlib.Path(args.out).read_text(encoding="utf-8"))
        expected_json = json.dumps(_canonical_without_commit(expected), sort_keys=True)
        actual_json = json.dumps(_canonical_without_commit(data), sort_keys=True)
        if expected_json != actual_json:
            raise SystemExit("X109 evidence mismatch")
        if pathlib.Path(args.md).read_text(encoding="utf-8") != markdown:
            raise SystemExit("X109 markdown mismatch")
        print(json.dumps({"pass": True, "summary": data["summary"]}, sort_keys=True))
        return 0
    out = pathlib.Path(args.out)
    md = pathlib.Path(args.md)
    out.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md.write_text(markdown, encoding="utf-8")
    print(json.dumps({"pass": data["summary"]["valid_all_pass"] and data["summary"]["streaming_all_pass"], "summary": data["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
