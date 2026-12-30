"""Adversarial sufficiency audit of the X08 SUBOFF bare-hull topology gate.

X08 establishes a useful generic closed-manifold condition.  This audit asks a
narrower question: is that condition sufficient for a bare hull embedded in a
fluid domain?  It reproduces the archived X08 evidence, then probes two
high-impact omissions with small in-memory voxel masks:

* solid touching the computational-domain boundary;
* a closed boundary with nonzero genus (Euler characteristic below two).

No solver step, force history, or remote computation is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from tools.suboff_accuracy import x08_voxel_topology as x08

LANE = "X131"
SCHEMA = "suboff-acc/x131-x08-topology-sufficiency/v1"
ROOT = Path(__file__).resolve().parents[2]
TARGET_TOOL = ROOT / "tools/suboff_accuracy/x08_voxel_topology.py"
TARGET_EVIDENCE = ROOT / "docs/suboff_accuracy/X08_voxel_topology.json"
TARGET_MARKDOWN = ROOT / "docs/suboff_accuracy/X08_voxel_topology.md"
PRODUCTION_SOURCE = ROOT / "src/tensorlbm/suboff_cad.py"
X01_EVIDENCE = ROOT / "docs/suboff_accuracy/X01_geometry_fidelity.json"
PREREG = ROOT / "docs/suboff_accuracy/X131_prereg.json"
DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X131_x08_topology_sufficiency.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X131_x08_topology_sufficiency.md"

_VERTEX_OFFSETS = np.asarray(
    [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ],
    dtype=np.int64,
)
_FACE_VERTICES = (
    (0, 3, 7, 4),
    (1, 5, 6, 2),
    (0, 4, 5, 1),
    (3, 2, 6, 7),
    (0, 1, 2, 3),
    (4, 7, 6, 5),
)
# Stored as (dz, dy, dx) to match the neighbor update in independent_euler.
_DIRECTIONS = (
    (0, 0, -1),
    (0, 0, 1),
    (0, -1, 0),
    (0, 1, 0),
    (-1, 0, 0),
    (1, 0, 0),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validated_mask(mask: np.ndarray) -> np.ndarray:
    if not isinstance(mask, np.ndarray):
        raise x08.TopologyContractError("mask must be a numpy.ndarray")
    if mask.ndim != 3:
        raise x08.TopologyContractError(f"mask must be 3-D, got shape {mask.shape}")
    if any(int(n) <= 0 for n in mask.shape):
        raise x08.TopologyContractError(f"mask dimensions must be positive, got shape {mask.shape}")
    if mask.dtype != np.bool_:
        raise x08.TopologyContractError(f"mask dtype must be bool, got {mask.dtype}")
    if not bool(mask.any()):
        raise x08.TopologyContractError("mask must contain at least one solid cell")
    return np.ascontiguousarray(mask, dtype=np.bool_)


def boundary_contact_cells(mask: np.ndarray) -> int:
    """Count unique solid cells on any of the six domain-boundary planes."""
    solid = _validated_mask(mask)
    touched = np.zeros_like(solid, dtype=np.bool_)
    touched[0, :, :] |= solid[0, :, :]
    touched[-1, :, :] |= solid[-1, :, :]
    touched[:, 0, :] |= solid[:, 0, :]
    touched[:, -1, :] |= solid[:, -1, :]
    touched[:, :, 0] |= solid[:, :, 0]
    touched[:, :, -1] |= solid[:, :, -1]
    return int(np.count_nonzero(touched))


def independent_euler(mask: np.ndarray) -> int:
    """Compute V-E+F directly from exposed unit-cube faces.

    This deliberately does not call X08's boundary, edge, or Euler helpers.
    The face-vertex table is local to X131 so a shared X08 implementation error
    cannot silently define the reference result.
    """
    solid = _validated_mask(mask)
    nz, ny, nx = solid.shape
    faces: list[np.ndarray] = []
    for z, y, x in np.argwhere(solid):
        origin = np.asarray((int(x), int(y), int(z)), dtype=np.int64)
        for (dz, dy, dx), vertex_ids in zip(_DIRECTIONS, _FACE_VERTICES):
            zz, yy, xx = int(z + dz), int(y + dy), int(x + dx)
            outside = not (0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx)
            if outside or not solid[zz, yy, xx]:
                faces.append(origin + _VERTEX_OFFSETS[list(vertex_ids)])
    if not faces:
        raise x08.TopologyContractError("mask has no solid-fluid boundary")

    face_array = np.asarray(faces, dtype=np.int64)
    vertices = np.unique(face_array.reshape(-1, 3), axis=0)
    edges = np.concatenate(
        (face_array[:, [0, 1]], face_array[:, [1, 2]], face_array[:, [2, 3]], face_array[:, [3, 0]]),
        axis=0,
    )
    edges.sort(axis=1)
    unique_edges = np.unique(edges, axis=0)
    return int(len(vertices) - len(unique_edges) + len(face_array))


def strict_metrics(mask: np.ndarray) -> dict[str, Any]:
    """Reference bare-hull gate: generic manifold plus domain clearance and genus zero."""
    old = x08.topology_metrics(mask)
    contact = boundary_contact_cells(mask)
    euler = independent_euler(mask)
    reasons: list[str] = []
    if not old["passed"]:
        reasons.append("x08_generic_topology_failed")
    if contact != 0:
        reasons.append("solid_touches_domain_boundary")
    if euler != 2:
        reasons.append("bare_hull_requires_euler_characteristic_two")
    if euler != old["euler_characteristic"]:
        reasons.append("independent_euler_mismatch")
    return {
        "old_passed": bool(old["passed"]),
        "old_reasons": list(old["reasons"]),
        "boundary_contact_cells": contact,
        "euler_x08": int(old["euler_characteristic"]),
        "euler_independent": euler,
        "euler_match": euler == old["euler_characteristic"],
        "strict_passed": not reasons,
        "strict_reasons": reasons,
    }


def _box(shape: tuple[int, int, int], start: tuple[int, int, int], size: tuple[int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.bool_)
    x, y, z = start
    sx, sy, sz = size
    mask[z : z + sz, y : y + sy, x : x + sx] = True
    return mask


def _through_hole(shape: tuple[int, int, int], axis: int, holes: Iterable[tuple[int, int]] = ()) -> np.ndarray:
    """Embed a drilled block in one cell of fluid padding on every side."""
    nz, ny, nx = shape
    mask = np.zeros((nz + 2, ny + 2, nx + 2), dtype=np.bool_)
    mask[1:-1, 1:-1, 1:-1] = True
    if axis in (0, 1):
        if holes:
            raise ValueError("explicit holes are only supported for axis=2")
        cx, cy, cz = nx // 2, ny // 2, nz // 2
        if axis == 0:
            mask[1 + cz, 1 + cy, 1:-1] = False
        else:
            mask[1 + cz, 1:-1, 1 + cx] = False
        return mask
    if axis != 2:
        raise ValueError("axis must be 0, 1, or 2")
    if not holes:
        holes = [(nx // 2, ny // 2)]
    for x, y in holes:
        if not (0 <= x < nx and 0 <= y < ny):
            raise ValueError("hole coordinate outside block")
        mask[1:-1, 1 + y, 1 + x] = False
    return mask


def counterexample_catalog() -> list[tuple[str, str, np.ndarray]]:
    """Twelve predeclared masks that are invalid for a bare hull."""
    two_holes = _through_hole((3, 3, 5), axis=2, holes=((1, 1), (3, 1)))
    three_holes = _through_hole((3, 3, 7), axis=2, holes=((1, 1), (3, 1), (5, 1)))
    return [
        ("corner_cube", "domain_boundary_contact", _box((5, 5, 5), (0, 0, 0), (1, 1, 1))),
        ("face_center_cube", "domain_boundary_contact", _box((5, 5, 5), (2, 2, 0), (1, 1, 1))),
        ("edge_center_cube", "domain_boundary_contact", _box((5, 5, 5), (0, 0, 2), (1, 1, 1))),
        ("full_domain", "domain_boundary_contact", np.ones((3, 3, 3), dtype=np.bool_)),
        ("boundary_slab", "domain_boundary_contact", _box((5, 5, 5), (0, 1, 1), (1, 3, 3))),
        ("boundary_block", "domain_boundary_contact", _box((5, 5, 5), (0, 1, 1), (2, 3, 3))),
        ("through_hole_z", "nonzero_genus", _through_hole((3, 3, 3), axis=2)),
        ("through_hole_x", "nonzero_genus", _through_hole((3, 3, 3), axis=0)),
        ("through_hole_y", "nonzero_genus", _through_hole((3, 3, 3), axis=1)),
        ("rectangular_through_hole", "nonzero_genus", _through_hole((5, 5, 3), axis=2)),
        ("two_through_holes", "nonzero_genus", two_holes),
        ("three_through_holes", "nonzero_genus", three_holes),
    ]


def legal_control_catalog() -> list[tuple[str, np.ndarray]]:
    """Valid simply connected solids clear of the domain boundary."""
    return [
        ("center_cube", _box((5, 5, 5), (2, 2, 2), (1, 1, 1))),
        ("centered_block", _box((7, 7, 7), (2, 2, 2), (3, 3, 3))),
        ("centered_rectangular_block", _box((9, 8, 7), (3, 3, 2), (3, 2, 4))),
        ("production_L20", x08.build_production_mask(20.0)),
        ("production_L30", x08.build_production_mask(30.0)),
        ("production_L40", x08.build_production_mask(40.0)),
        ("production_L60", x08.build_production_mask(60.0)),
    ]


def _evaluate_mask(name: str, category: str, mask: np.ndarray) -> dict[str, Any]:
    metrics = strict_metrics(mask)
    return {
        "name": name,
        "category": category,
        "shape": [int(v) for v in mask.shape],
        "solid_cells": int(mask.sum()),
        **metrics,
    }


def _compare_rows(actual: list[dict[str, Any]], expected: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, Any]:
    if len(actual) != len(expected):
        return {"match": False, "actual_count": len(actual), "expected_count": len(expected), "mismatches": []}
    mismatches: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(zip(actual, expected)):
        for field in fields:
            if left.get(field) != right.get(field):
                mismatches.append({"index": index, "field": field, "actual": left.get(field), "expected": right.get(field)})
    return {
        "match": not mismatches,
        "actual_count": len(actual),
        "expected_count": len(expected),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:8],
    }


def reproduce_x08() -> dict[str, Any]:
    """Recompute the archived X08 baseline, ladder, and phase grid."""
    archived = json.loads(TARGET_EVIDENCE.read_text(encoding="utf-8"))
    x01 = x08.x01_reproduction()
    ladder: list[dict[str, Any]] = []
    for source in archived["length_ladder"]:
        length = float(source["length_lu"])
        offsets = (float(source["offset_x"]), float(source["offset_y"]), float(source["offset_z"]))
        metrics = x08.topology_metrics(x08.build_production_mask(length, *offsets))
        ladder.append(x08._compact_row(length, offsets, metrics))
    phases = x08.phase_grid()

    x01_fields = (
        "length_lu",
        "archived_cells",
        "measured_cells",
        "cells_match",
        "archived_boundary_faces",
        "measured_boundary_faces",
        "boundary_faces_match",
        "topology_passed",
    )
    ladder_fields = (
        "length_lu",
        "offset_x",
        "offset_y",
        "offset_z",
        "solid_cells",
        "solid_components",
        "cavities",
        "boundary_faces",
        "nonmanifold_edges",
        "bad_vertex_count",
        "euler_characteristic",
        "passed",
        "reasons",
    )
    phase_summary_fields = (
        "length_lu",
        "offsets",
        "expected_rows",
        "row_count",
        "passed_count",
        "failed_count",
        "failed_rows",
        "min_solid_cells",
        "max_solid_cells",
        "min_boundary_faces",
        "max_boundary_faces",
        "max_solid_components",
        "max_cavities",
        "max_nonmanifold_edges",
        "max_bad_vertex_count",
        "euler_characteristics",
    )
    x01_compare = _compare_rows(x01["rows"], archived["x01_reproduction"]["rows"], x01_fields)
    ladder_compare = _compare_rows(ladder, archived["length_ladder"], ladder_fields)
    phase_rows_compare = _compare_rows(phases["rows"], archived["phase_grid"]["rows"], ladder_fields)
    phase_summary_compare = _compare_rows([phases], [archived["phase_grid"]], phase_summary_fields)
    source_hash = _sha256(PRODUCTION_SOURCE)
    source_hash_match = source_hash == archived["source_sha256"]
    all_match = all(
        (
            x01_compare["match"],
            ladder_compare["match"],
            phase_rows_compare["match"],
            phase_summary_compare["match"],
            source_hash_match,
            x01["all_cells_match"],
            x01["all_boundary_faces_match"],
            x01["all_topology_passed"],
        )
    )
    return {
        "target_evidence_sha256": _sha256(TARGET_EVIDENCE),
        "target_tool_sha256": _sha256(TARGET_TOOL),
        "production_source_sha256": source_hash,
        "archived_production_source_sha256": archived["source_sha256"],
        "production_source_hash_match": source_hash_match,
        "x01": {
            "comparison": x01_compare,
            "all_cells_match": x01["all_cells_match"],
            "all_boundary_faces_match": x01["all_boundary_faces_match"],
            "all_topology_passed": x01["all_topology_passed"],
        },
        "length_ladder": ladder_compare,
        "phase_grid": {
            "rows": phase_rows_compare,
            "summary": phase_summary_compare,
            "row_count": phases["row_count"],
            "passed_count": phases["passed_count"],
        },
        "all_archived_facts_reproduced": bool(all_match),
    }


def build_report() -> dict[str, Any]:
    reproduction = reproduce_x08()
    counterexamples = [_evaluate_mask(name, category, mask) for name, category, mask in counterexample_catalog()]
    controls = [_evaluate_mask(name, "legal_control", mask) for name, mask in legal_control_catalog()]

    boundary_false_accepts = [
        row["name"] for row in counterexamples if row["category"] == "domain_boundary_contact" and row["old_passed"]
    ]
    genus_false_accepts = [
        row["name"] for row in counterexamples if row["category"] == "nonzero_genus" and row["old_passed"]
    ]
    strict_rejections = sum(not row["strict_passed"] for row in counterexamples)
    control_passes = sum(row["strict_passed"] for row in controls)
    euler_matches = all(row["euler_match"] for row in counterexamples + controls)
    findings: list[dict[str, Any]] = []
    if boundary_false_accepts:
        findings.append(
            {
                "id": "X131-F1",
                "severity": "major",
                "blocking": True,
                "title": "X08 accepts solids touching the computational-domain boundary",
                "evidence": boundary_false_accepts,
                "remediation": "Require zero solid cells on all six domain-boundary planes for a bare-hull gate.",
            }
        )
    if genus_false_accepts:
        findings.append(
            {
                "id": "X131-F2",
                "severity": "major",
                "blocking": True,
                "title": "X08 accepts nonzero-genus closed manifolds",
                "evidence": genus_false_accepts,
                "remediation": "Require Euler characteristic exactly two for the appendage-free SUBOFF bare hull.",
            }
        )
    target_gate_pass = not findings
    strict_reference_pass = all(
        (
            reproduction["all_archived_facts_reproduced"],
            len(counterexamples) == 12,
            strict_rejections == 12,
            len(controls) >= 6,
            control_passes == len(controls),
            euler_matches,
            len(boundary_false_accepts) >= 6,
            len(genus_false_accepts) >= 6,
        )
    )
    prereg_sha256 = _sha256(PREREG) if PREREG.is_file() else None
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "stationarity_claim": False,
            "experimental_accuracy_claim": False,
            "note": "Static reproduction and small in-memory voxel counterexamples only.",
        },
        "inputs": {
            "x08_tool": {"path": _relative(TARGET_TOOL), "sha256": _sha256(TARGET_TOOL)},
            "x08_evidence": {"path": _relative(TARGET_EVIDENCE), "sha256": _sha256(TARGET_EVIDENCE)},
            "x08_markdown": {"path": _relative(TARGET_MARKDOWN), "sha256": _sha256(TARGET_MARKDOWN)},
            "production_source": {"path": _relative(PRODUCTION_SOURCE), "sha256": _sha256(PRODUCTION_SOURCE)},
            "x01_evidence": {"path": _relative(X01_EVIDENCE), "sha256": _sha256(X01_EVIDENCE)},
            "prereg": {"path": _relative(PREREG), "sha256": prereg_sha256},
        },
        "reproduction": reproduction,
        "counterexamples": counterexamples,
        "legal_controls": controls,
        "summary": {
            "x01_rows_reproduced": reproduction["x01"]["comparison"]["actual_count"],
            "length_rows_reproduced": reproduction["length_ladder"]["actual_count"],
            "phase_rows_reproduced": reproduction["phase_grid"]["rows"]["actual_count"],
            "all_archived_facts_reproduced": reproduction["all_archived_facts_reproduced"],
            "counterexample_count": len(counterexamples),
            "x08_false_accept_count": len(boundary_false_accepts) + len(genus_false_accepts),
            "domain_boundary_false_accepts": len(boundary_false_accepts),
            "nonzero_genus_false_accepts": len(genus_false_accepts),
            "strict_rejection_count": strict_rejections,
            "legal_control_count": len(controls),
            "legal_control_pass_count": control_passes,
            "independent_euler_all_match": euler_matches,
            "blocking_finding_count": len(findings),
            "target_gate_pass": target_gate_pass,
            "strict_reference_pass": strict_reference_pass,
        },
        "findings": findings,
        "disposition": "request_changes_to_x08_bare_hull_sufficiency_claim",
        "limitations": [
            "The audit establishes gate sufficiency, not hydrodynamic accuracy or stationarity.",
            "The strict genus-zero rule is specific to the appendage-free AFF-1 bare hull.",
            "No solver step, force history, C_T, or remote computation is used.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# X131 — adversarial sufficiency audit of the X08 bare-hull topology gate",
        "",
        "## Scope",
        "",
        "X08 is reproduced from its committed evidence, then challenged with two bare-hull failure classes: domain-boundary contact and nonzero genus. The X131 reference gate keeps X08's generic manifold checks and adds zero domain-boundary contact plus Euler characteristic exactly two.",
        "",
        "## Reproduction",
        "",
        f"- X01 rows: **{summary['x01_rows_reproduced']}/7**",
        f"- Resolution rows: **{summary['length_rows_reproduced']}/8**",
        f"- Phase rows: **{summary['phase_rows_reproduced']}/512**",
        f"- All archived facts reproduced: **{summary['all_archived_facts_reproduced']}**",
        "",
        "## Counterexamples",
        "",
        "| case | class | X08 passed | boundary cells | Euler X08 | Euler X131 | X131 passed |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["counterexamples"]:
        lines.append(
            f"| {row['name']} | {row['category']} | {row['old_passed']} | {row['boundary_contact_cells']} | {row['euler_x08']} | {row['euler_independent']} | {row['strict_passed']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            f"Strict reference gate passed **{summary['legal_control_pass_count']}/{summary['legal_control_count']}** legal controls.",
            "",
            "| case | boundary cells | Euler X08 | Euler X131 | X131 passed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["legal_controls"]:
        lines.append(
            f"| {row['name']} | {row['boundary_contact_cells']} | {row['euler_x08']} | {row['euler_independent']} | {row['strict_passed']} |"
        )
    lines.extend(
        [
            "",
            "## Findings and disposition",
            "",
            f"- X08 false accepts: **{summary['x08_false_accept_count']}/12**",
            f"- Domain-boundary false accepts: **{summary['domain_boundary_false_accepts']}/6**",
            f"- Nonzero-genus false accepts: **{summary['nonzero_genus_false_accepts']}/6**",
            f"- X131 strict rejections: **{summary['strict_rejection_count']}/12**",
            f"- Target gate pass: **{summary['target_gate_pass']}**",
            f"- X131 strict reference pass: **{summary['strict_reference_pass']}**",
            "",
        ]
    )
    for finding in report["findings"]:
        lines.append(f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})** — {finding['title']}. Evidence: {', '.join(finding['evidence'])}. Remediation: {finding['remediation']}")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            *[f"- {item}" for item in report["limitations"]],
            "",
            "Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(report: dict[str, Any], json_path: Path = DEFAULT_JSON, markdown_path: Path = DEFAULT_MD) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(_canonical_json(report) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="rebuild evidence and fail closed if X08 is insufficient")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    report = build_report()
    write_outputs(report, args.json, args.markdown)
    print(_canonical_json(report["summary"]))
    if args.check and not report["summary"]["target_gate_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
