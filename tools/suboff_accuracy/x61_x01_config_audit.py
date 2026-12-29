#!/usr/bin/env python3
"""X61 - independent adversarial audit of X01 geometry-reference handling.

The audit has two parts:

* reproduce the published X01 ``area_proj`` values and compare them with the
  exact production BFL raw-area path on the default bare-hull configuration;
* show that X01's analytic area/volume reference is not variant-aware even
  though ``voxel_metrics`` accepts hull-form configurations.

No solver step is executed.  All quantities are deterministic geometry or
boundary-link accounting.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x61_x01_config_audit.py \
        --json docs/suboff_accuracy/X61_x01_config_audit.json \
        --markdown docs/suboff_accuracy/X61_x01_config_audit.md

    PYTHONPATH=src python3 tools/suboff_accuracy/x61_x01_config_audit.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from tensorlbm.drag_pressure import SurfaceMesh, get_near_wall_3d
from tensorlbm.interpolated_bc_suboff import compute_q_suboff
from tensorlbm.suboff_cad import (
    _HULL_NODES_FT,
    _SUBOFF_L_FT,
    SuboffConfig,
    _pw_map_np,
    _variant_nodes_ft,
    build_suboff_mask,
    suboff_radius_profile,
)
from tensorlbm.surface_area_weights import bfl_surface_area_weights

_X01_PATH = Path(__file__).with_name("x01_geometry_fidelity.py")
_X01_SPEC = importlib.util.spec_from_file_location("_x61_x01_geometry_fidelity", _X01_PATH)
if _X01_SPEC is None or _X01_SPEC.loader is None:
    raise ImportError("cannot load the X01 geometry audit")
_X01 = importlib.util.module_from_spec(_X01_SPEC)
_X01_SPEC.loader.exec_module(_X01)
voxel_metrics = _X01.voxel_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
LANE = "X61"
DEFAULT_LENGTHS = (30.0, 40.0, 60.0, 120.0)
VARIANT_LENGTH = 40.0
DEFAULT_BFL_BOUND = 0.014
PUBLISHED_REPRO_BOUND = 1.0e-12


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _input_manifest(published_path: Path) -> dict[str, str]:
    paths = [
        published_path,
        _X01_PATH,
        REPO_ROOT / "src/tensorlbm/suboff_cad.py",
        REPO_ROOT / "src/tensorlbm/drag_pressure.py",
        REPO_ROOT / "src/tensorlbm/interpolated_bc_suboff.py",
        REPO_ROOT / "src/tensorlbm/surface_area_weights.py",
    ]
    manifest: dict[str, str] = {}
    for path in paths:
        resolved = path.resolve()
        try:
            name = resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            name = resolved.name
        manifest[name] = _sha256_file(resolved)
    return manifest


def _grid(length: float) -> tuple[int, int, int, float, float, float]:
    nx = int(round(2.0 * length))
    ny = int(round(length))
    nz = int(round(length))
    return nx, ny, nz, 0.35 * nx, ny / 2.0, nz / 2.0


def config_issues(config: SuboffConfig) -> list[str]:
    """Return fail-closed reasons why X01's mother-hull reference is unsafe."""
    issues: list[str] = []
    for name in ("l_over_d_mult", "nose_len_mult", "stern_len_mult"):
        value = float(getattr(config, name))
        if not math.isfinite(value) or value <= 0.0:
            issues.append(f"{name} must be finite and positive")
        elif abs(value - 1.0) > 1.0e-15:
            issues.append(f"{name}={value:g} changes the mother-hull axial/radius reference")
    return issues


def validate_x01_config(config: SuboffConfig) -> None:
    """Reject configurations for which X01 has no variant-aware reference."""
    issues = config_issues(config)
    if issues:
        raise ValueError("X01 voxel_metrics is validated only for the mother hull: " + "; ".join(issues))


def independent_variant_reference(
    length: float,
    config: SuboffConfig,
    *,
    samples: int = 200_001,
) -> dict[str, float]:
    """Independently integrate the production variant profile.

    The production mask maps variant-frame axial coordinates back to the
    mother profile.  This routine repeats that mapping on a dense uniform
    grid, then integrates area and displacement with the effective radius.
    It does not call X01's analytic quadrature or ``suboff_statistics``.
    """
    if length <= 0.0:
        raise ValueError("length must be positive")
    if samples < 1000:
        raise ValueError("samples must be >= 1000")
    xi = np.linspace(0.0, 1.0, int(samples))
    nodes = _variant_nodes_ft(config)
    x_ft_variant = xi * nodes[-1]
    x_ft_mother = _pw_map_np(x_ft_variant, nodes, _HULL_NODES_FT)
    rho = suboff_radius_profile(x_ft_mother / _SUBOFF_L_FT, config)
    radius = float(config.r_over_l) * float(length) / float(config.l_over_d_mult)
    drho_dxi = np.gradient(rho, xi, edge_order=2)
    volume = math.pi * radius**2 * float(length) * float(np.trapezoid(rho**2, xi))
    metric = np.sqrt(1.0 + (radius / float(length) * drho_dxi) ** 2)
    area = 2.0 * math.pi * radius * float(length) * float(np.trapezoid(rho * metric, xi))
    return {
        "radius_effective_lu": radius,
        "area_lu2": area,
        "volume_lu3": volume,
        "samples": int(samples),
    }


def x01_case(length: float, config: SuboffConfig | None = None) -> dict[str, Any]:
    """Compute X01 metrics and an independent variant-aware reference."""
    cfg = config or SuboffConfig()
    nx, ny, nz, cx, cy, cz = _grid(length)
    metrics = voxel_metrics(
        length,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        config=cfg,
    )
    reference = independent_variant_reference(length, cfg)
    area = metrics["area_analytic_lu2"]
    volume = metrics["volume_analytic_lu3"]
    ref_area = reference["area_lu2"]
    ref_volume = reference["volume_lu3"]
    return {
        "config": {
            "r_over_l": float(cfg.r_over_l),
            "l_over_d_mult": float(cfg.l_over_d_mult),
            "nose_len_mult": float(cfg.nose_len_mult),
            "stern_len_mult": float(cfg.stern_len_mult),
        },
        "x01": metrics,
        "independent_reference": reference,
        "area_reference_rel_diff_pct": float((area / ref_area - 1.0) * 100.0),
        "volume_reference_rel_diff_pct": float((volume / ref_volume - 1.0) * 100.0),
        "area_proj_ratio_x01": float(metrics["area_proj_ratio"]),
        "area_proj_ratio_independent_denominator": float(metrics["area_proj_lu2"] / ref_area),
        "area_proj_ratio_rel_diff_pct": float(
            (metrics["area_proj_ratio"] / (metrics["area_proj_lu2"] / ref_area) - 1.0) * 100.0
        ),
        "volume_ratio_x01": float(metrics["volume_ratio"]),
        "volume_ratio_independent_denominator": float(metrics["cells"] / ref_volume),
        "volume_ratio_rel_diff_pct": float(
            (metrics["volume_ratio"] / (metrics["cells"] / ref_volume) - 1.0) * 100.0
        ),
    }


def production_default_bfl(length: float) -> dict[str, Any]:
    """Recompute the exact default-configuration production BFL raw area."""
    nx, ny, nz, cx, cy, cz = _grid(length)
    cfg = SuboffConfig()
    radius = cfg.r_over_l * length
    solid, stats = build_suboff_mask(
        "bare_hull",
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        length,
        device="cpu",
        config=cfg,
    )
    near = get_near_wall_3d(solid)
    mesh = SurfaceMesh.from_suboff(
        solid,
        near,
        cx,
        cy,
        cz,
        length,
        radius,
        config=cfg,
    )
    bfl_mask, _ = compute_q_suboff(
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        length,
        hull_type="bare_hull",
        config=cfg,
        device="cpu",
        solid_mask=solid,
    )
    _, diagnostics = bfl_surface_area_weights(
        bfl_mask,
        (mesh.nx_n, mesh.ny_n, mesh.nz_n),
        boundary_mask=near,
    )
    return {
        "raw_area_lu2": float(diagnostics.raw_area),
        "boundary_nodes": int(diagnostics.boundary_nodes),
        "unweighted_nodes": int(diagnostics.unweighted_nodes),
        "axial_links": int(bfl_mask.sum().item()),
        "solid_cells": int(stats["solid_cells"]),
    }


def _published_x01_rows(path: Path) -> dict[float, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {float(row["length_lu"]): row for row in data["voxel_ladder"]}


def _relative_difference(a: float, b: float) -> float:
    return float(abs(a / b - 1.0))


def run_audit(published_path: Path | None = None) -> dict[str, Any]:
    """Run the complete deterministic audit and return JSON-ready evidence."""
    published_path = published_path or Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
    published = _published_x01_rows(published_path)

    default_rows: list[dict[str, Any]] = []
    for length in DEFAULT_LENGTHS:
        metrics = voxel_metrics(
            length,
            nx=int(round(2.0 * length)),
            ny=int(round(length)),
            nz=int(round(length)),
            cx=0.35 * int(round(2.0 * length)),
            cy=int(round(length)) / 2.0,
            cz=int(round(length)) / 2.0,
        )
        production = production_default_bfl(length)
        published_value = float(published[float(length)]["area_proj_lu2"])
        default_rows.append(
            {
                "length_lu": float(length),
                "x01_area_proj_lu2": float(metrics["area_proj_lu2"]),
                "published_x01_area_proj_lu2": published_value,
                "published_reproduction_rel_diff": _relative_difference(
                    float(metrics["area_proj_lu2"]), published_value
                ),
                "production_bfl": production,
                "production_over_x01": float(production["raw_area_lu2"] / metrics["area_proj_lu2"]),
                "production_over_x01_rel_diff_pct": float(
                    (production["raw_area_lu2"] / metrics["area_proj_lu2"] - 1.0) * 100.0
                ),
            }
        )

    variant_configs = {
        "default": SuboffConfig(),
        "l_over_d_1p2": SuboffConfig(l_over_d_mult=1.2),
        "nose_1p2": SuboffConfig(nose_len_mult=1.2),
        "stern_1p2": SuboffConfig(stern_len_mult=1.2),
    }
    variant_rows = {name: x01_case(VARIANT_LENGTH, cfg) for name, cfg in variant_configs.items()}

    max_default_diff_pct = max(abs(row["production_over_x01_rel_diff_pct"]) for row in default_rows)
    max_published_diff = max(row["published_reproduction_rel_diff"] for row in default_rows)
    volume_checks = {
        "l_over_d_gt_30pct": abs(variant_rows["l_over_d_1p2"]["volume_reference_rel_diff_pct"]) > 30.0,
        "nose_gt_1pct": abs(variant_rows["nose_1p2"]["volume_reference_rel_diff_pct"]) > 1.0,
        "stern_gt_1pct": abs(variant_rows["stern_1p2"]["volume_reference_rel_diff_pct"]) > 1.0,
    }
    area_checks = {
        "l_over_d_gt_15pct": abs(variant_rows["l_over_d_1p2"]["area_reference_rel_diff_pct"]) > 15.0,
        "nose_gt_1pct": abs(variant_rows["nose_1p2"]["area_reference_rel_diff_pct"]) > 1.0,
        "stern_gt_2pct": abs(variant_rows["stern_1p2"]["area_reference_rel_diff_pct"]) > 2.0,
    }
    validator_checks = {
        name: bool(config_issues(cfg)) for name, cfg in variant_configs.items()
    }

    verdicts = {
        "published_x01_reproduced": max_published_diff <= PUBLISHED_REPRO_BOUND,
        "default_bfl_equivalence_within_1p4pct": max_default_diff_pct <= DEFAULT_BFL_BOUND * 100.0,
        "original_3_of_4_gt_5pct_hypothesis_falsified": sum(
            abs(row["production_over_x01_rel_diff_pct"]) > 5.0 for row in default_rows
        )
        < 3,
        "variant_volume_mismatches_confirmed": all(volume_checks.values()),
        "variant_area_mismatches_confirmed": all(area_checks.values()),
        "fail_closed_validator_rejects_all_variants": all(
            validator_checks[name] for name in ("l_over_d_1p2", "nose_1p2", "stern_1p2")
        ),
        "fail_closed_validator_accepts_default": not validator_checks["default"],
    }
    return {
        "lane": LANE,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "deterministic geometry and BFL boundary-link accounting; no solver step",
        "inputs_sha256": _input_manifest(published_path),
        "thresholds": {
            "published_reproduction_rel_diff": PUBLISHED_REPRO_BOUND,
            "default_bfl_abs_rel_diff_pct": DEFAULT_BFL_BOUND * 100.0,
            "variant_volume_l_over_d_pct": 30.0,
            "variant_volume_nose_pct": 1.0,
            "variant_volume_stern_pct": 1.0,
            "variant_area_l_over_d_pct": 15.0,
            "variant_area_nose_pct": 1.0,
            "variant_area_stern_pct": 2.0,
        },
        "default_bfl_rows": default_rows,
        "variant_rows": variant_rows,
        "volume_checks": volume_checks,
        "area_checks": area_checks,
        "validator_checks": validator_checks,
        "summary": {
            "max_published_reproduction_rel_diff": float(max_published_diff),
            "max_default_bfl_rel_diff_pct": float(max_default_diff_pct),
            "default_rows_over_5pct": int(
                sum(abs(row["production_over_x01_rel_diff_pct"]) > 5.0 for row in default_rows)
            ),
        },
        "verdicts": verdicts,
    }


def compare_evidence(saved: dict[str, Any], recomputed: dict[str, Any]) -> dict[str, Any]:
    """Compare two evidence objects, ignoring only the generation timestamp."""
    left = copy.deepcopy(saved)
    right = copy.deepcopy(recomputed)
    left.pop("generated_utc", None)
    right.pop("generated_utc", None)
    missing: list[str] = []
    mismatched: list[str] = []
    differences: dict[str, float] = {}
    scales: dict[str, float] = {}

    def walk(a: Any, b: Any, path: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                child = f"{path}.{key}" if path else str(key)
                if key not in a or key not in b:
                    missing.append(child)
                else:
                    walk(a[key], b[key], child)
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                mismatched.append(path)
            for index in range(min(len(a), len(b))):
                walk(a[index], b[index], f"{path}[{index}]")
            return
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
            differences[path] = abs(float(a) - float(b))
            scales[path] = abs(float(b))
            return
        if a != b:
            mismatched.append(path)

    walk(left, right, "")
    max_abs = max(differences.values(), default=0.0)
    max_rel = max(
        (value / max(scales[path], 1.0e-300) for path, value in differences.items()),
        default=0.0,
    )
    return {
        "same_keys": not missing,
        "missing_keys": missing,
        "mismatched_keys": mismatched,
        "max_abs_diff": float(max_abs),
        "max_rel_diff": float(max_rel),
        "passed": not missing and not mismatched and max_rel <= 1.0e-12,
    }


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    summary = audit["summary"]
    lines = [
        "# X61 - adversarial audit of X01 geometry-reference handling",
        "",
        f"Generated {audit['generated_utc']} by `tools/suboff_accuracy/x61_x01_config_audit.py`.",
        "Every number below is produced by that script; nothing is transcribed by hand.",
        "",
        "## 1. Default-configuration production BFL versus X01",
        "",
        "| L (lu) | X01 A_proj (lu^2) | production BFL raw area (lu^2) | production/X01 - 1 (%) | published reproduction rel diff |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in audit["default_bfl_rows"]:
        lines.append(
            f"| {row['length_lu']:g} | {row['x01_area_proj_lu2']:.12g} | "
            f"{row['production_bfl']['raw_area_lu2']:.12g} | "
            f"{row['production_over_x01_rel_diff_pct']:.9g} | "
            f"{row['published_reproduction_rel_diff']:.3g} |"
        )
    lines.extend(
        [
            "",
            f"Maximum absolute default-path difference: **{summary['max_default_bfl_rel_diff_pct']:.9g}%**.",
            f"Rows above 5%: **{summary['default_rows_over_5pct']}/4**.",
            "The original prediction of at least three rows above 5% is therefore falsified.",
            "",
            "## 2. Non-default hull-form configurations",
            "",
            "X01 accepts a `SuboffConfig` but keeps the mother-hull analytic reference.",
            "The independent reference below maps the variant axial frame back to the mother profile,",
            "uses the effective radius, and integrates on 200001 points.",
            "",
            "| variant | area ref diff (%) | volume ref diff (%) | A_proj ratio diff (%) | volume ratio diff (%) | validator |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for name, row in audit["variant_rows"].items():
        lines.append(
            f"| {name} | {row['area_reference_rel_diff_pct']:.9g} | "
            f"{row['volume_reference_rel_diff_pct']:.9g} | "
            f"{row['area_proj_ratio_rel_diff_pct']:.9g} | "
            f"{row['volume_ratio_rel_diff_pct']:.9g} | "
            f"{'reject' if audit['validator_checks'][name] else 'accept'} |"
        )
    l_over_d = audit["variant_rows"]["l_over_d_1p2"]
    nose = audit["variant_rows"]["nose_1p2"]
    stern = audit["variant_rows"]["stern_1p2"]
    lines.extend(
        [
            "",
            "## 3. Findings",
            "",
            f"- **F1 (falsified hypothesis):** the default production BFL raw-area estimator and X01 `A_proj` agree within {DEFAULT_BFL_BOUND * 100.0:g}%; the predeclared >5% discrepancy is not present.",
            f"- **F2 (high, variant scope):** `l_over_d_mult=1.2` leaves X01's analytic area and volume at the mother-hull values; the independent volume mismatch is {l_over_d['volume_reference_rel_diff_pct']:.2f}%.",
            f"- **F3 (medium, variant scope):** nose and stern length multipliers change the production displacement by {abs(nose['volume_reference_rel_diff_pct']):.2f}% and {abs(stern['volume_reference_rel_diff_pct']):.2f}%, while X01's analytic volume remains unchanged.",
            f"- **F4 (high, variant scope):** the wrong denominator propagates to `area_proj_ratio` and `volume_ratio`; the `l_over_d_mult=1.2` area-ratio mismatch is {abs(l_over_d['area_proj_ratio_rel_diff_pct']):.2f}%.",
            "- **Disposition:** default AFF-1 geometry conclusions are supported with notes; request changes before `voxel_metrics(config=...)` is used for hull-form variants. The delivered validator fails closed on all three variant axes.",
            "",
            "## 4. Scope and limits",
            "",
            "- No solver step, force, or C_T is computed; this audit covers deterministic geometry references only.",
            "- The production BFL comparison is restricted to the default bare-hull configuration.",
            "- The independent variant reference uses the production profile mapping but a separate dense quadrature.",
            "- Independent review is pending.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("docs/suboff_accuracy/X61_x01_config_audit.json"))
    parser.add_argument(
        "--markdown", type=Path, default=Path("docs/suboff_accuracy/X61_x01_config_audit.md")
    )
    parser.add_argument("--check", action="store_true", help="recompute and compare with saved JSON")
    args = parser.parse_args(argv)
    audit = run_audit()
    if args.check:
        saved = json.loads(args.json.read_text(encoding="utf-8"))
        comparison = compare_evidence(saved, audit)
        print(json.dumps(comparison, ensure_ascii=False, sort_keys=True))
        return 0 if comparison["passed"] else 1
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(audit, args.markdown)
    print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
    print(json.dumps(audit["verdicts"], ensure_ascii=False, sort_keys=True))
    return 0 if all(audit["verdicts"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
