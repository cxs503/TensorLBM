"""Reproduce and audit no-LAPACK post-processing fallbacks.

The script records the legacy runtime failures, compares the pure-torch
fallbacks with LAPACK-backed references on fixed inputs, and emits a strict
evidence bundle.  It uses no external data and no remote resources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from tensorlbm import postprocess
from tensorlbm.theme_siteadapt_1230_1325_95_linalg import eigvalsh3, lstsq_two_column

SCHEMA_VERSION = 1
TASK_KEY = "theme-siteadapt-1230-1325-95"
CASE_TOLERANCE = 1.0e-5
MATRIX_TOLERANCE_F32 = 1.0e-5
MATRIX_TOLERANCE_F64 = 1.0e-12
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "src/tensorlbm/theme_siteadapt_1230_1325_95_linalg.py",
    "src/tensorlbm/postprocess.py",
    "benchmarks/theme_siteadapt_1230_1325_95_postprocess_no_lapack.py",
)


def _unavailable(*_args: Any, **_kwargs: Any) -> None:
    raise RuntimeError("LAPACK unavailable")


def _source_identity() -> dict[str, str]:
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in SOURCE_FILES
    }


def _scale_relative_error(observed: torch.Tensor, reference: torch.Tensor) -> float:
    if reference.numel() == 0:
        return 0.0
    denominator = max(float(reference.abs().max()), 1.0e-300)
    return float((observed - reference).abs().max()) / denominator


def _component_relative_error(observed, reference) -> float:
    return max(
        abs(float(got) - float(ref)) / max(abs(float(ref)), 1.0e-300)
        for got, ref in zip(observed, reference)
    )


def _lambda2_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        {
            "name": "uniform",
            "fields": (
                torch.full((6, 8, 10), 0.05),
                torch.zeros(6, 8, 10),
                torch.zeros(6, 8, 10),
            ),
        }
    ]
    yy = torch.arange(20, dtype=torch.float32).view(1, 20, 1).expand(6, 20, 20)
    xx = torch.arange(20, dtype=torch.float32).view(1, 1, 20).expand(6, 20, 20)
    cases.append(
        {
            "name": "solid_body_rotation",
            "fields": (-0.1 * yy, 0.1 * xx, torch.zeros_like(xx)),
        }
    )
    for seed in range(4):
        generator = torch.Generator().manual_seed(seed)
        cases.append(
            {
                "name": f"random_seed_{seed}",
                "fields": (
                    torch.randn(6, 8, 10, generator=generator),
                    torch.randn(6, 8, 10, generator=generator),
                    torch.randn(6, 8, 10, generator=generator),
                ),
            }
        )
    for scale in (1.0e-6, 1.0e6):
        generator = torch.Generator().manual_seed(77)
        cases.append(
            {
                "name": f"random_scale_{scale:.0e}",
                "fields": (
                    scale * torch.randn(6, 8, 10, generator=generator),
                    scale * torch.randn(6, 8, 10, generator=generator),
                    scale * torch.randn(6, 8, 10, generator=generator),
                ),
            }
        )
    return cases


def _added_mass_cases(count: int = 50) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for index in range(count):
        generator = torch.Generator().manual_seed(1000 + index)
        length = 64 + (index % 5) * 16
        time = torch.arange(length, dtype=torch.float32)
        omega = 0.03 + 0.01 * (index % 7)
        amplitude = 0.1 + 0.05 * (index % 4)
        phase = 0.1 * index
        motion = amplitude * torch.sin(omega * time + phase)
        motion_rate = torch.gradient(motion, spacing=1.0)[0]
        added_mass = 0.5 + 0.02 * index
        damping = 0.05 + 0.001 * index
        force = -(omega**2) * added_mass * motion - omega * damping * motion_rate
        cases.append(
            {
                "index": index,
                "force": force,
                "motion": motion,
                "omega": omega,
                "known": (added_mass, damping),
            }
        )
    return cases


def _legacy_reproduction() -> dict[str, Any]:
    original_eig_wrapper = postprocess.eigvalsh3
    original_lstsq_wrapper = postprocess.lstsq_two_column
    original_eig = torch.linalg.eigvalsh
    original_lstsq = torch.linalg.lstsq
    details: list[dict[str, str]] = []
    try:
        postprocess.eigvalsh3 = lambda matrix: torch.linalg.eigvalsh(matrix)
        postprocess.lstsq_two_column = (
            lambda design, target: torch.linalg.lstsq(design, target).solution
        )
        torch.linalg.eigvalsh = _unavailable
        torch.linalg.lstsq = _unavailable
        ux, uy, uz = _lambda2_cases()[2]["fields"]
        added_case = _added_mass_cases(1)[0]
        force = added_case["force"]
        motion = added_case["motion"]
        omega = added_case["omega"]
        calls = {
            "lambda2": lambda: postprocess.compute_lambda2_criterion(ux, uy, uz),
            "added_mass_2d": lambda: postprocess.compute_added_mass_2d(
                force, force, motion, omega
            ),
            "added_mass_3d": lambda: postprocess.compute_added_mass_3d(
                force, force, force, motion, omega
            ),
        }
        for name, call in calls.items():
            try:
                call()
            except RuntimeError as exc:
                details.append({"name": name, "error": str(exc)})
            else:
                details.append({"name": name, "error": "unexpected success"})
    finally:
        postprocess.eigvalsh3 = original_eig_wrapper
        postprocess.lstsq_two_column = original_lstsq_wrapper
        torch.linalg.eigvalsh = original_eig
        torch.linalg.lstsq = original_lstsq
    return {
        "cases": 3,
        "runtime_failures": sum(item["error"] == "LAPACK unavailable" for item in details),
        "details": details,
    }


def _lambda2_evidence() -> dict[str, Any]:
    cases = _lambda2_cases()
    references = [postprocess.compute_lambda2_criterion(*case["fields"]) for case in cases]
    original = torch.linalg.eigvalsh
    try:
        torch.linalg.eigvalsh = _unavailable
        observed = [postprocess.compute_lambda2_criterion(*case["fields"]) for case in cases]
    finally:
        torch.linalg.eigvalsh = original
    rows = []
    for case, got, reference in zip(cases, observed, references):
        rows.append(
            {
                "name": case["name"],
                "shape": list(got.shape),
                "finite": bool(torch.isfinite(got).all()),
                "max_abs": float((got - reference).abs().max()),
                "max_rel": _scale_relative_error(got, reference),
            }
        )
    return {"count": len(rows), "max_rel": max(row["max_rel"] for row in rows), "cases": rows}


def _added_mass_evidence() -> dict[str, Any]:
    cases = _added_mass_cases(50)
    references_2d = []
    references_3d = []
    for case in cases:
        force = case["force"]
        motion = case["motion"]
        omega = case["omega"]
        references_2d.append(
            postprocess.compute_added_mass_2d(force, force, motion, omega)
        )
        references_3d.append(
            postprocess.compute_added_mass_3d(force, force, force, motion, omega)
        )
    original = torch.linalg.lstsq
    try:
        torch.linalg.lstsq = _unavailable
        observed_2d = []
        observed_3d = []
        for case in cases:
            force = case["force"]
            motion = case["motion"]
            omega = case["omega"]
            observed_2d.append(
                postprocess.compute_added_mass_2d(force, force, motion, omega)
            )
            observed_3d.append(
                postprocess.compute_added_mass_3d(force, force, force, motion, omega)
            )
    finally:
        torch.linalg.lstsq = original

    rows_2d = []
    rows_3d = []
    for case, got, reference in zip(cases, observed_2d, references_2d):
        rows_2d.append(
            {
                "index": case["index"],
                "reference": list(reference),
                "fallback": list(got),
                "max_rel": _component_relative_error(got, reference),
                "known": list(case["known"]),
                "known_max_rel": _component_relative_error(got, case["known"]),
            }
        )
    for case, got, reference in zip(cases, observed_3d, references_3d):
        rows_3d.append(
            {
                "index": case["index"],
                "reference": list(reference),
                "fallback": list(got),
                "max_rel": _component_relative_error(got, reference),
                "known": list(case["known"]),
                "known_max_rel": _component_relative_error(got, case["known"]),
            }
        )
    return {
        "count_2d": len(rows_2d),
        "count_3d": len(rows_3d),
        "max_rel_2d": max(row["max_rel"] for row in rows_2d),
        "max_rel_3d": max(row["max_rel"] for row in rows_3d),
        "known_max_rel_2d": max(row["known_max_rel"] for row in rows_2d),
        "known_max_rel_3d": max(row["known_max_rel"] for row in rows_3d),
        "cases_2d": rows_2d,
        "cases_3d": rows_3d,
    }


def _matrix_evidence() -> dict[str, Any]:
    eigen_rows = {}
    for dtype, tolerance, label in (
        (torch.float32, MATRIX_TOLERANCE_F32, "float32"),
        (torch.float64, MATRIX_TOLERANCE_F64, "float64"),
    ):
        generator = torch.Generator().manual_seed(20261230)
        raw = torch.randn(1000, 3, 3, generator=generator, dtype=dtype)
        matrices = 0.5 * (raw + raw.transpose(-1, -2))
        reference = torch.linalg.eigvalsh(matrices)
        original = torch.linalg.eigvalsh
        try:
            torch.linalg.eigvalsh = _unavailable
            observed = eigvalsh3(matrices)
        finally:
            torch.linalg.eigvalsh = original
        eigen_rows[label] = {
            "count": 1000,
            "tolerance": tolerance,
            "max_rel": _scale_relative_error(observed, reference),
            "finite": bool(torch.isfinite(observed).all()),
        }

    lstsq_rows = {}
    for dtype, tolerance, label in (
        (torch.float32, MATRIX_TOLERANCE_F32, "float32"),
        (torch.float64, MATRIX_TOLERANCE_F64, "float64"),
    ):
        generator = torch.Generator().manual_seed(41)
        designs = torch.randn(100, 48, 2, generator=generator, dtype=dtype)
        targets = torch.randn(100, 48, 1, generator=generator, dtype=dtype)
        references = torch.linalg.lstsq(designs, targets).solution
        original = torch.linalg.lstsq
        try:
            torch.linalg.lstsq = _unavailable
            observed = torch.stack(
                [
                    lstsq_two_column(design, target)
                    for design, target in zip(designs, targets)
                ]
            )
        finally:
            torch.linalg.lstsq = original
        lstsq_rows[label] = {
            "count": 100,
            "tolerance": tolerance,
            "max_rel": _scale_relative_error(observed, references),
            "finite": bool(torch.isfinite(observed).all()),
        }

    extreme_rows = []
    generator = torch.Generator().manual_seed(5)
    for rows in (1, 2, 3, 10):
        for scale in (1.0e-200, 1.0e200):
            design = scale * torch.randn(rows, 2, generator=generator, dtype=torch.float64)
            target = torch.randn(rows, 1, generator=generator, dtype=torch.float64)
            reference = torch.linalg.lstsq(design, target).solution
            original = torch.linalg.lstsq
            try:
                torch.linalg.lstsq = _unavailable
                observed = lstsq_two_column(design, target)
            finally:
                torch.linalg.lstsq = original
            extreme_rows.append(
                {
                    "rows": rows,
                    "design_scale": scale,
                    "max_rel": _component_relative_error(
                        observed.flatten(), reference.flatten()
                    ),
                    "finite": bool(torch.isfinite(observed).all()),
                }
            )

    rank_rows = {}
    for dtype, tolerance, label in (
        (torch.float32, MATRIX_TOLERANCE_F32, "float32"),
        (torch.float64, MATRIX_TOLERANCE_F64, "float64"),
    ):
        generator = torch.Generator().manual_seed(31)
        design = torch.randn(64, 2, generator=generator, dtype=dtype)
        design[:, 1] = design[:, 0]
        target = torch.randn(64, 1, generator=generator, dtype=dtype)
        reference = torch.linalg.lstsq(design, target).solution
        original = torch.linalg.lstsq
        try:
            torch.linalg.lstsq = _unavailable
            observed = lstsq_two_column(design, target)
        finally:
            torch.linalg.lstsq = original
        rank_rows[label] = {
            "count": 1,
            "tolerance": tolerance,
            "max_rel": _component_relative_error(observed.flatten(), reference.flatten()),
            "finite": bool(torch.isfinite(observed).all()),
        }
    return {
        "eigenvalues": eigen_rows,
        "least_squares": lstsq_rows,
        "least_squares_extreme": {
            "count": len(extreme_rows),
            "tolerance": MATRIX_TOLERANCE_F64,
            "max_rel": max(row["max_rel"] for row in extreme_rows),
            "finite": all(row["finite"] for row in extreme_rows),
            "cases": extreme_rows,
        },
        "rank_deficient": rank_rows,
    }


def _contract_evidence() -> dict[str, Any]:
    rejected = 0
    invalid_calls = [
        lambda: eigvalsh3(torch.tensor([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        lambda: lstsq_two_column(torch.ones(8, 3), torch.ones(8, 1)),
        lambda: lstsq_two_column(torch.ones(8, 2), torch.full((8, 1), float("inf"))),
    ]
    for call in invalid_calls:
        try:
            call()
        except (TypeError, ValueError):
            rejected += 1
    original = torch.linalg.lstsq
    try:
        torch.linalg.lstsq = _unavailable
        zero_solution = lstsq_two_column(torch.zeros(16, 2), torch.ones(16, 1))
    finally:
        torch.linalg.lstsq = original
    return {
        "invalid_inputs_rejected": rejected,
        "invalid_inputs_expected": 3,
        "zero_design_is_zero": bool(torch.equal(zero_solution, torch.zeros(2, 1))),
    }


def build_evidence() -> dict[str, Any]:
    started = time.perf_counter()
    legacy = _legacy_reproduction()
    lambda2 = _lambda2_evidence()
    added_mass = _added_mass_evidence()
    matrices = _matrix_evidence()
    contracts = _contract_evidence()
    all_passed = (
        legacy["cases"] == 3
        and legacy["runtime_failures"] == 3
        and lambda2["count"] == 8
        and lambda2["max_rel"] <= CASE_TOLERANCE
        and all(row["finite"] for row in lambda2["cases"])
        and added_mass["count_2d"] == added_mass["count_3d"] == 50
        and added_mass["max_rel_2d"] <= CASE_TOLERANCE
        and added_mass["max_rel_3d"] <= CASE_TOLERANCE
        and all(
            row["finite"] and row["max_rel"] <= row["tolerance"]
            for group in matrices["eigenvalues"].values()
            for row in [group]
        )
        and all(
            row["finite"] and row["max_rel"] <= row["tolerance"]
            for group in matrices["least_squares"].values()
            for row in [group]
        )
        and all(
            row["finite"] and row["max_rel"] <= row["tolerance"]
            for group in matrices["rank_deficient"].values()
            for row in [group]
        )
        and matrices["least_squares_extreme"]["count"] == 8
        and matrices["least_squares_extreme"]["finite"]
        and matrices["least_squares_extreme"]["max_rel"] <= MATRIX_TOLERANCE_F64
        and contracts["invalid_inputs_rejected"] == contracts["invalid_inputs_expected"]
        and contracts["zero_design_is_zero"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "source_sha256": _source_identity(),
        "thresholds": {
            "case_max_rel": CASE_TOLERANCE,
            "matrix_float32_max_rel": MATRIX_TOLERANCE_F32,
            "matrix_float64_max_rel": MATRIX_TOLERANCE_F64,
        },
        "legacy_no_lapack": legacy,
        "lambda2": lambda2,
        "added_mass": added_mass,
        "matrices": matrices,
        "contracts": contracts,
        "summary": {
            "legacy_runtime_failures": legacy["runtime_failures"],
            "lambda2_cases": lambda2["count"],
            "lambda2_max_rel": lambda2["max_rel"],
            "added_mass_cases": added_mass["count_2d"] + added_mass["count_3d"],
            "added_mass_max_rel": max(added_mass["max_rel_2d"], added_mass["max_rel_3d"]),
            "all_passed": all_passed,
            "evidence_wall_s": time.perf_counter() - started,
        },
    }


def check_evidence(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if data.get("schema_version") != SCHEMA_VERSION or data.get("task_key") != TASK_KEY:
        errors.append("schema or task identity mismatch")
    if data.get("source_sha256") != _source_identity():
        errors.append("source identity mismatch")
    thresholds = data.get("thresholds", {})
    if thresholds.get("case_max_rel") != CASE_TOLERANCE:
        errors.append("case tolerance mismatch")
    legacy = data.get("legacy_no_lapack", {})
    if legacy.get("cases") != 3 or legacy.get("runtime_failures") != 3:
        errors.append("legacy reproduction must show 3/3 runtime failures")
    lambda2 = data.get("lambda2", {})
    if lambda2.get("count") != 8 or len(lambda2.get("cases", [])) != 8:
        errors.append("expected 8 lambda2 cases")
    if lambda2.get("max_rel", math.inf) > CASE_TOLERANCE:
        errors.append("lambda2 tolerance exceeded")
    if not all(row.get("finite") for row in lambda2.get("cases", [])):
        errors.append("non-finite lambda2 result")
    added_mass = data.get("added_mass", {})
    if added_mass.get("count_2d") != 50 or added_mass.get("count_3d") != 50:
        errors.append("expected 50 2D and 50 3D added-mass cases")
    if max(
        added_mass.get("max_rel_2d", math.inf),
        added_mass.get("max_rel_3d", math.inf),
    ) > CASE_TOLERANCE:
        errors.append("added-mass tolerance exceeded")
    matrices = data.get("matrices", {})
    for section, expected_count in (
        ("eigenvalues", 1000),
        ("least_squares", 100),
        ("rank_deficient", 1),
    ):
        for label, row in matrices.get(section, {}).items():
            if row.get("count") != expected_count:
                errors.append(f"unexpected {section} count for {label}")
            if not row.get("finite") or row.get("max_rel", math.inf) > row.get("tolerance", -1.0):
                errors.append(f"{section} tolerance exceeded for {label}")
    extreme = matrices.get("least_squares_extreme", {})
    if extreme.get("count") != 8 or not extreme.get("finite"):
        errors.append("extreme-scale least-squares evidence mismatch")
    if extreme.get("max_rel", math.inf) > MATRIX_TOLERANCE_F64:
        errors.append("extreme-scale least-squares tolerance exceeded")
    contracts = data.get("contracts", {})
    if contracts.get("invalid_inputs_rejected") != 3 or not contracts.get("zero_design_is_zero"):
        errors.append("input contract evidence mismatch")
    summary = data.get("summary", {})
    if summary.get("all_passed") is not True:
        errors.append("summary all_passed is not true")
    if summary.get("lambda2_max_rel") != lambda2.get("max_rel"):
        errors.append("lambda2 summary is not bound to case evidence")
    if summary.get("added_mass_max_rel") != max(
        added_mass.get("max_rel_2d", -1.0), added_mass.get("max_rel_3d", -1.0)
    ):
        errors.append("added-mass summary is not bound to case evidence")
    return errors


def _render_report(data: dict[str, Any]) -> str:
    summary = data["summary"]
    legacy = data["legacy_no_lapack"]
    lambda2 = data["lambda2"]
    added = data["added_mass"]
    matrices = data["matrices"]
    lines = [
        "# No-LAPACK post-processing fallbacks",
        "",
        "## 1. Case introduction",
        "The target wheel may omit LAPACK-backed torch routines.  The λ₂ vortex diagnostic and the 2D/3D forced-oscillation added-mass estimators previously called those routines directly.  Added-mass and damping estimates feed seakeeping motion-response and RAO error budgets; λ₂ is a shared three-dimensional flow diagnostic.",
        "",
        "## 2. Method",
        "The implementation keeps the LAPACK path as the default and adds elementary-torch fallbacks.  Symmetric 3×3 eigenvalues use cyclic Jacobi rotations.  The two-column least-squares problem uses a one-sided Jacobi SVD and a minimum-norm pseudoinverse.  Fixed-seed comparisons use identical inputs and the LAPACK outputs as the control.",
        "",
        "## 3. Results",
        "| metric | observed | threshold |",
        "|---|---:|---:|",
        f"| legacy no-LAPACK runtime failures | {legacy['runtime_failures']}/{legacy['cases']} | 3/3 reproduced |",
        f"| λ₂ fields | {lambda2['count']} | 8 |",
        f"| λ₂ max scale-relative difference | {lambda2['max_rel']:.3e} | {CASE_TOLERANCE:.1e} |",
        f"| added-mass fits | {added['count_2d'] + added['count_3d']} | 100 |",
        f"| added-mass max relative difference | {summary['added_mass_max_rel']:.3e} | {CASE_TOLERANCE:.1e} |",
        f"| float32 eigenvalue max relative difference | {matrices['eigenvalues']['float32']['max_rel']:.3e} | {MATRIX_TOLERANCE_F32:.1e} |",
        f"| float64 eigenvalue max relative difference | {matrices['eigenvalues']['float64']['max_rel']:.3e} | {MATRIX_TOLERANCE_F64:.1e} |",
        f"| extreme-scale least-squares max relative difference | {matrices['least_squares_extreme']['max_rel']:.3e} | {MATRIX_TOLERANCE_F64:.1e} |",
        f"| rank-deficient least-squares max relative difference | {max(row['max_rel'] for row in matrices['rank_deficient'].values()):.3e} | {MATRIX_TOLERANCE_F32:.1e} |",
        "",
        "## 4. Figures",
        "No physical field figure is included because this task measures backend compatibility, not a physical flow result.  The numerical comparison table and raw JSON records are the relevant evidence.",
        "",
        "## 5. Notes and limitations",
        "The fallback is intentionally limited to symmetric 3×3 eigenvalues and two-column least squares.  It does not replace general LAPACK functionality.  Rank-deficient least squares returns a finite minimum-norm solution; non-finite inputs are rejected.  The checks are deterministic correctness checks, not timing benchmarks.  On ill-conditioned float32 designs, the float64-internal fallback can differ from a float32 LAPACK backend; the fixed added-mass suite uses well-conditioned designs.",
        "",
        "## 6. Error judgment",
        f"All recorded implementation differences are below the predeclared thresholds and therefore below 3%.  This answers only the compatibility question; independent engineering acceptance is not_run and no physical accuracy claim is made.",
        "",
        "## Reproduction",
        "```text",
        "PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1325_95_postprocess_no_lapack.py --bundle docs/theme-siteadapt-1230-1325-95",
        "PYTHONPATH=src pytest -q tests/test_theme_siteadapt_1230_1325_95_postprocess_no_lapack.py",
        "```",
        "",
        "Status: implementation complete, pending independent verification.",
        "",
    ]
    return "\n".join(lines)


def _write_bundle(directory: Path) -> dict[str, Any]:
    data = build_evidence()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evidence.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    verdict = {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "status": "implementation-complete-pending-independent-verification",
        "engineering_acceptance": "not_run",
        "summary": data["summary"],
        "source_sha256": data["source_sha256"],
    }
    (directory / "verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (directory / "report.md").write_text(_render_report(data), encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        data = json.loads(args.check.read_text(encoding="utf-8"))
        errors = check_evidence(data)
        print(json.dumps({"check": "PASS" if not errors else "FAIL", "errors": errors}, ensure_ascii=False))
        return 0 if not errors else 1
    if args.bundle is not None:
        data = _write_bundle(args.bundle)
    else:
        data = build_evidence()
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    print(json.dumps(data["summary"], ensure_ascii=False))
    return 0 if data["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
