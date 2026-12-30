#!/usr/bin/env python3
"""Reproduce and verify the no-LAPACK wall-pressure diagnostic fallback."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.boundary import wall_pressure_gradient as wpg  # noqa: E402

SCHEMA_VERSION = "tensorlbm.siteadapt.wall_pressure_no_lapack.v1"
CASE_TOLERANCE = 1.0e-10
MATRIX_TOLERANCE = 1.0e-12


def _mesh(shape: tuple[int, int, int], dtype: torch.dtype = torch.float64):
    return torch.meshgrid(
        *(torch.arange(size, dtype=dtype) for size in shape),
        indexing="ij",
    )


def _linear_case() -> dict[str, Any]:
    shape = (7, 7, 7)
    z, y, x = _mesh(shape)
    pressure = 2.0 * x + 3.0 * y + 5.0 * z
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[:, :3, :] = True
    pressure[solid] = 1.0e9
    active = torch.zeros_like(solid)
    active[1:-1, 3, 1:-1] = True
    normals = (torch.zeros_like(pressure), torch.zeros_like(pressure), torch.zeros_like(pressure))
    normals[1][active] = 1.0
    return {
        "name": "linear_fluid_fit",
        "pressure": pressure,
        "solid": solid,
        "active": active,
        "normals": normals,
        "periodic_axes": (),
    }


def _periodic_case() -> dict[str, Any]:
    shape = (3, 5, 7)
    z, y, x = _mesh(shape)
    pressure = 2.0 * x + 3.0 * y
    solid = torch.zeros(shape, dtype=torch.bool)
    active = torch.zeros_like(solid)
    active[:, 2, 1:-1] = True
    normals = (torch.zeros_like(pressure), torch.zeros_like(pressure), torch.zeros_like(pressure))
    normals[1][active] = 1.0
    return {
        "name": "periodic_thin_axis",
        "pressure": pressure,
        "solid": solid,
        "active": active,
        "normals": normals,
        "periodic_axes": (0,),
    }


def _rank_deficient_case() -> dict[str, Any]:
    shape = (5, 5, 5)
    pressure = torch.ones(shape, dtype=torch.float64)
    active = torch.zeros(shape, dtype=torch.bool)
    active[2, 2, 2] = True
    solid = torch.ones(shape, dtype=torch.bool)
    solid[2, 2, 2] = False
    solid[2, 2, 3] = False
    normals = (torch.zeros_like(pressure), torch.zeros_like(pressure), torch.zeros_like(pressure))
    normals[0][active] = 1.0
    return {
        "name": "rank_deficient_neighbourhood",
        "pressure": pressure,
        "solid": solid,
        "active": active,
        "normals": normals,
        "periodic_axes": (),
    }


def _empty_case() -> dict[str, Any]:
    shape = (4, 4, 4)
    pressure = torch.zeros(shape, dtype=torch.float64)
    solid = torch.zeros(shape, dtype=torch.bool)
    active = torch.zeros(shape, dtype=torch.bool)
    normals = (torch.zeros_like(pressure), torch.zeros_like(pressure), torch.zeros_like(pressure))
    return {
        "name": "empty_active_set",
        "pressure": pressure,
        "solid": solid,
        "active": active,
        "normals": normals,
        "periodic_axes": (),
    }


def _nonfinite_case() -> dict[str, Any]:
    case = _linear_case()
    case["name"] = "nonfinite_neighbour_fail_closed"
    case["pressure"][1, 3, 1] = float("nan")
    return case


def _zero_normal_case() -> dict[str, Any]:
    case = _linear_case()
    case["name"] = "zero_normal_fail_closed"
    case["normals"] = tuple(torch.zeros_like(case["pressure"]) for _ in range(3))
    return case


def _two_wall_case() -> dict[str, Any]:
    shape = (8, 8, 8)
    z, y, x = _mesh(shape)
    pressure = 0.01 * x * x + 0.02 * y * y + 0.03 * z * z + 0.4 * x - 0.2 * z
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[:, :2, :] = True
    solid[:, -2:, :] = True
    pressure[solid] = 1.0e8
    active = torch.zeros_like(solid)
    active[1:-1, 2, 1:-1] = True
    active[1:-1, 5, 1:-1] = True
    normals = (torch.zeros_like(pressure), torch.zeros_like(pressure), torch.zeros_like(pressure))
    normals[1][active] = torch.where(
        y[active] < 4, -torch.ones_like(y[active]), torch.ones_like(y[active])
    )
    return {
        "name": "two_wall_planes",
        "pressure": pressure,
        "solid": solid,
        "active": active,
        "normals": normals,
        "periodic_axes": (),
    }


def _polynomial_case() -> dict[str, Any]:
    shape = (9, 8, 10)
    z, y, x = _mesh(shape)
    pressure = 0.5 * x + 0.25 * y - 0.75 * z + 0.01 * x * y + 0.02 * z * z
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[:, :, :2] = True
    pressure[solid] = -1.0e8
    active = torch.zeros_like(solid)
    active[1:-1, 1:-1, 2] = True
    normals = (torch.zeros_like(pressure), torch.zeros_like(pressure), torch.zeros_like(pressure))
    normals[0][active] = -1.0
    return {
        "name": "polynomial_wall_fit",
        "pressure": pressure,
        "solid": solid,
        "active": active,
        "normals": normals,
        "periodic_axes": (),
    }


def _cases() -> list[dict[str, Any]]:
    return [
        _linear_case(),
        _periodic_case(),
        _rank_deficient_case(),
        _empty_case(),
        _nonfinite_case(),
        _zero_normal_case(),
        _two_wall_case(),
        _polynomial_case(),
    ]


def _run_case(case: dict[str, Any]):
    return wpg.sample_wall_tangential_pressure_gradient(
        case["pressure"],
        case["solid"],
        case["active"],
        case["normals"],
        periodic_axes=case["periodic_axes"],
    )


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 0.0
    return float((left - right).abs().max().item())


def _max_rel(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 0.0
    denominator = right.abs().clamp_min(torch.finfo(right.dtype).eps)
    return float(((left - right).abs() / denominator).max().item())


def _unavailable(*_args: Any, **_kwargs: Any) -> None:
    raise RuntimeError("LAPACK unavailable")


def _legacy_reproduction(cases: list[dict[str, Any]]) -> dict[str, Any]:
    original_eig_impl = wpg._eigvalsh_impl
    original_solve_impl = wpg._solve_impl
    original_eig = torch.linalg.eigvalsh
    original_solve = torch.linalg.solve
    selected = [cases[index] for index in (0, 1, 2, 4)]
    failures: list[dict[str, str]] = []
    try:
        wpg._eigvalsh_impl = lambda matrix: torch.linalg.eigvalsh(matrix)
        wpg._solve_impl = lambda matrix, rhs: torch.linalg.solve(matrix, rhs)
        torch.linalg.eigvalsh = _unavailable
        torch.linalg.solve = _unavailable
        for case in selected:
            try:
                _run_case(case)
            except RuntimeError as exc:
                failures.append({"name": case["name"], "error": str(exc)})
            else:
                failures.append({"name": case["name"], "error": "unexpected success"})
    finally:
        wpg._eigvalsh_impl = original_eig_impl
        wpg._solve_impl = original_solve_impl
        torch.linalg.eigvalsh = original_eig
        torch.linalg.solve = original_solve
    return {
        "cases": len(selected),
        "runtime_failures": sum(item["error"] == "LAPACK unavailable" for item in failures),
        "details": failures,
    }


def _matrix_evidence() -> dict[str, Any]:
    generator = torch.Generator().manual_seed(20261230)
    raw = torch.randn(100, 3, 3, generator=generator, dtype=torch.float64)
    matrix = raw @ raw.transpose(-1, -2) + 0.05 * torch.eye(3, dtype=torch.float64)
    rhs = torch.randn(100, 3, 1, generator=generator, dtype=torch.float64)
    reference_eig = torch.linalg.eigvalsh(matrix)
    reference_solve = torch.linalg.solve(matrix, rhs)

    fallback_eig = wpg._eigvalsh3_pure_torch(matrix)
    fallback_solve = wpg._solve3_spd_pure_torch(matrix, rhs)

    original_eig = torch.linalg.eigvalsh
    original_solve = torch.linalg.solve
    original_batch = wpg.LINALG_MAX_BATCH
    try:
        torch.linalg.eigvalsh = _unavailable
        torch.linalg.solve = _unavailable
        wpg.LINALG_MAX_BATCH = 7
        wrapped_eig = wpg._eigvalsh_chunked(matrix)
        wrapped_solve = wpg._solve_chunked(matrix, rhs)
    finally:
        torch.linalg.eigvalsh = original_eig
        torch.linalg.solve = original_solve
        wpg.LINALG_MAX_BATCH = original_batch

    residual = (matrix @ fallback_solve - rhs).abs().amax(dim=(-2, -1))
    return {
        "count": 100,
        "eig_max_abs": _max_abs(fallback_eig, reference_eig),
        "eig_max_rel": _max_rel(fallback_eig, reference_eig),
        "solve_max_abs": _max_abs(fallback_solve, reference_solve),
        "solve_max_rel": _max_rel(fallback_solve, reference_solve),
        "solve_residual_max_abs": float(residual.max().item()),
        "chunked_eig_max_abs": _max_abs(wrapped_eig, reference_eig),
        "chunked_solve_max_abs": _max_abs(wrapped_solve, reference_solve),
    }


def build_evidence() -> dict[str, Any]:
    cases = _cases()
    references = [_run_case(case) for case in cases]
    legacy = _legacy_reproduction(cases)

    original_eig = torch.linalg.eigvalsh
    original_solve = torch.linalg.solve
    try:
        torch.linalg.eigvalsh = _unavailable
        torch.linalg.solve = _unavailable
        observed = [_run_case(case) for case in cases]
    finally:
        torch.linalg.eigvalsh = original_eig
        torch.linalg.solve = original_solve

    case_results: list[dict[str, Any]] = []
    for case, reference, got in zip(cases, references, observed):
        mask_equal = torch.equal(reference.valid, got.valid)
        finite = bool(torch.isfinite(got.vector).all() and torch.isfinite(got.magnitude).all())
        case_results.append(
            {
                "name": case["name"],
                "requested_nodes": reference.requested_nodes,
                "reference_valid_nodes": reference.valid_nodes,
                "fallback_valid_nodes": got.valid_nodes,
                "valid_mask_equal": mask_equal,
                "finite": finite,
                "vector_max_abs": _max_abs(got.vector, reference.vector),
                "vector_max_rel": _max_rel(got.vector, reference.vector),
                "magnitude_max_abs": _max_abs(got.magnitude, reference.magnitude),
                "magnitude_max_rel": _max_rel(got.magnitude, reference.magnitude),
            }
        )

    matrices = _matrix_evidence()
    max_case_rel = max(
        max(item["vector_max_rel"], item["magnitude_max_rel"]) for item in case_results
    )
    all_passed = (
        legacy["cases"] == 4
        and legacy["runtime_failures"] == 4
        and len(case_results) == 8
        and all(item["valid_mask_equal"] and item["finite"] for item in case_results)
        and max_case_rel <= CASE_TOLERANCE
        and matrices["count"] == 100
        and matrices["eig_max_rel"] <= MATRIX_TOLERANCE
        and matrices["solve_max_rel"] <= MATRIX_TOLERANCE
        and matrices["chunked_eig_max_abs"] <= MATRIX_TOLERANCE
        and matrices["chunked_solve_max_abs"] <= MATRIX_TOLERANCE
        and case_results[2]["fallback_valid_nodes"] == 0
        and case_results[3]["fallback_valid_nodes"] == 0
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "thresholds": {
            "case_max_rel": CASE_TOLERANCE,
            "matrix_max_rel": MATRIX_TOLERANCE,
            "chunked_max_abs": MATRIX_TOLERANCE,
        },
        "legacy_no_lapack": legacy,
        "cases": case_results,
        "matrices": matrices,
        "summary": {
            "case_count": len(case_results),
            "case_max_rel": max_case_rel,
            "all_passed": all_passed,
        },
    }


def check_evidence(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    legacy = data.get("legacy_no_lapack", {})
    if legacy.get("cases") != 4 or legacy.get("runtime_failures") != 4:
        errors.append("legacy reproduction must show 4/4 runtime failures")
    cases = data.get("cases", [])
    if len(cases) != 8:
        errors.append("expected 8 sampler cases")
    for item in cases:
        if not item.get("valid_mask_equal") or not item.get("finite"):
            errors.append(f"invalid fallback case: {item.get('name')}")
        if max(item.get("vector_max_rel", math.inf), item.get("magnitude_max_rel", math.inf)) > CASE_TOLERANCE:
            errors.append(f"case tolerance exceeded: {item.get('name')}")
    by_name = {item.get("name"): item for item in cases}
    if by_name.get("rank_deficient_neighbourhood", {}).get("fallback_valid_nodes") != 0:
        errors.append("rank-deficient neighbourhood was not rejected")
    if by_name.get("empty_active_set", {}).get("fallback_valid_nodes") != 0:
        errors.append("empty active set contract changed")
    matrices = data.get("matrices", {})
    if matrices.get("count") != 100:
        errors.append("expected 100 SPD matrices")
    for key in ("eig_max_rel", "solve_max_rel", "chunked_eig_max_abs", "chunked_solve_max_abs"):
        if matrices.get(key, math.inf) > MATRIX_TOLERANCE:
            errors.append(f"matrix tolerance exceeded: {key}")
    if data.get("summary", {}).get("all_passed") is not True:
        errors.append("summary all_passed is not true")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        data = json.loads(args.check.read_text(encoding="utf-8"))
        errors = check_evidence(data)
        print(json.dumps({"check": "PASS" if not errors else "FAIL", "errors": errors}, ensure_ascii=False))
        return 0 if not errors else 1
    data = build_evidence()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(data["summary"], ensure_ascii=False))
    return 0 if data["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
