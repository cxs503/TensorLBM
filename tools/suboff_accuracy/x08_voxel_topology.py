"""Independent topology audit for the production SUBOFF bare-hull voxel mask.

The audit checks invariants that are orthogonal to the area/volume audits:
six-connected solid components, six-connected enclosed fluid cavities,
closed boundary edges, and cyclic vertex links.  It performs no solver step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import ndimage

from tensorlbm.suboff_cad import suboff_hull_mask

LANE = "X08"
LENGTHS = (20.0, 30.0, 40.0, 60.0, 90.0, 120.0, 180.0, 240.0)
PHASE_OFFSETS = tuple(float(i) / 8.0 for i in range(8))
X01_EVIDENCE = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
PRODUCTION_SOURCE = Path("src/tensorlbm/suboff_cad.py")
DEFAULT_JSON = Path("docs/suboff_accuracy/X08_voxel_topology.json")
DEFAULT_MD = Path("docs/suboff_accuracy/X08_voxel_topology.md")


class TopologyContractError(ValueError):
    """Raised when an input cannot represent a nonempty boolean voxel solid."""


def _validated_mask(mask: np.ndarray) -> np.ndarray:
    if not isinstance(mask, np.ndarray):
        raise TopologyContractError("mask must be a numpy.ndarray")
    if mask.ndim != 3:
        raise TopologyContractError(f"mask must be 3-D, got shape {mask.shape}")
    if any(int(n) <= 0 for n in mask.shape):
        raise TopologyContractError(f"mask dimensions must be positive, got shape {mask.shape}")
    if mask.dtype != np.bool_:
        raise TopologyContractError(f"mask dtype must be bool, got {mask.dtype}")
    if not bool(mask.any()):
        raise TopologyContractError("mask must contain at least one solid cell")
    return np.ascontiguousarray(mask, dtype=np.bool_)


def build_production_mask(
    length: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    offset_z: float = 0.0,
) -> np.ndarray:
    """Build the production bare-hull mask at one lattice phase."""
    values = np.asarray([length, offset_x, offset_y, offset_z], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise TopologyContractError("length and phase offsets must be finite")
    if float(length) <= 0.0:
        raise TopologyContractError("length must be positive")
    nx = int(round(2.0 * float(length)))
    ny = int(round(float(length)))
    nz = ny
    radius = float(length) / (2.0 * 8.57)
    mask = suboff_hull_mask(
        nx=nx,
        ny=ny,
        nz=nz,
        cx=0.35 * nx + float(offset_x),
        cy=ny / 2.0 + float(offset_y),
        cz=nz / 2.0 + float(offset_z),
        length=float(length),
        radius=radius,
        device="cpu",
    )
    return _validated_mask(mask.cpu().numpy())


def boundary_faces(mask: np.ndarray) -> np.ndarray:
    """Return all unit solid-fluid interface quads as vertex coordinates.

    Vertex coordinates are integer lattice corners.  An exterior face is
    emitted exactly once for each solid cell whose six-neighbour is fluid or
    outside the array.
    """
    solid = _validated_mask(mask)
    nz, ny, nx = solid.shape
    faces: list[tuple[tuple[int, int, int], ...]] = []

    # Low-side exterior faces at plane zero.  The loop below emits the
    # high-side exterior faces and every internal solid-fluid interface.
    ys, xs = np.nonzero(solid[0])
    for y, x in zip(ys, xs):
        x0, y0 = int(x), int(y)
        faces.append(
            (
                (x0, y0, 0),
                (x0 + 1, y0, 0),
                (x0 + 1, y0 + 1, 0),
                (x0, y0 + 1, 0),
            )
        )

    for z in range(nz):
        neighbour = solid[z + 1] if z + 1 < nz else False
        exposed = solid[z] != neighbour
        ys, xs = np.nonzero(exposed)
        plane = z + 1
        for y, x in zip(ys, xs):
            x0, y0 = int(x), int(y)
            faces.append(
                (
                    (x0, y0, plane),
                    (x0 + 1, y0, plane),
                    (x0 + 1, y0 + 1, plane),
                    (x0, y0 + 1, plane),
                )
            )

    zs, xs = np.nonzero(solid[:, 0, :])
    for z, x in zip(zs, xs):
        x0, z0 = int(x), int(z)
        faces.append(
            (
                (x0, 0, z0),
                (x0 + 1, 0, z0),
                (x0 + 1, 0, z0 + 1),
                (x0, 0, z0 + 1),
            )
        )

    for y in range(ny):
        neighbour = solid[:, y + 1, :] if y + 1 < ny else False
        exposed = solid[:, y, :] != neighbour
        zs, xs = np.nonzero(exposed)
        plane = y + 1
        for z, x in zip(zs, xs):
            x0, z0 = int(x), int(z)
            faces.append(
                (
                    (x0, plane, z0),
                    (x0 + 1, plane, z0),
                    (x0 + 1, plane, z0 + 1),
                    (x0, plane, z0 + 1),
                )
            )

    zs, ys = np.nonzero(solid[:, :, 0])
    for z, y in zip(zs, ys):
        y0, z0 = int(y), int(z)
        faces.append(
            (
                (0, y0, z0),
                (0, y0 + 1, z0),
                (0, y0 + 1, z0 + 1),
                (0, y0, z0 + 1),
            )
        )

    for x in range(nx):
        neighbour = solid[:, :, x + 1] if x + 1 < nx else False
        exposed = solid[:, :, x] != neighbour
        zs, ys = np.nonzero(exposed)
        plane = x + 1
        for z, y in zip(zs, ys):
            y0, z0 = int(y), int(z)
            faces.append(
                (
                    (plane, y0, z0),
                    (plane, y0 + 1, z0),
                    (plane, y0 + 1, z0 + 1),
                    (plane, y0, z0 + 1),
                )
            )

    if not faces:
        raise TopologyContractError("mask has no solid-fluid boundary")
    return np.asarray(faces, dtype=np.int32)


def _edge_incidence(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]], faces[:, [3, 0]]),
        axis=0,
    )
    edges.sort(axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def _vertex_link_metrics(faces: np.ndarray) -> dict[str, Any]:
    links: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = defaultdict(list)
    for face in faces:
        vertices = [tuple(int(c) for c in vertex) for vertex in face]
        for i, vertex in enumerate(vertices):
            links[vertex].append((vertices[(i - 1) % 4], vertices[(i + 1) % 4]))

    component_histogram: dict[int, int] = defaultdict(int)
    degree_histogram: dict[int, int] = defaultdict(int)
    bad: list[dict[str, Any]] = []
    for vertex, link_edges in links.items():
        adjacency: dict[tuple[int, int, int], set[tuple[int, int, int]]] = defaultdict(set)
        for a, b in link_edges:
            adjacency[a].add(b)
            adjacency[b].add(a)

        seen: set[tuple[int, int, int]] = set()
        component_count = 0
        for start in adjacency:
            if start in seen:
                continue
            component_count += 1
            stack = [start]
            seen.add(start)
            while stack:
                current = stack.pop()
                for neighbour in adjacency[current]:
                    if neighbour not in seen:
                        seen.add(neighbour)
                        stack.append(neighbour)

        degrees = sorted(len(adjacency[node]) for node in adjacency)
        component_histogram[component_count] += 1
        for degree in degrees:
            degree_histogram[degree] += 1
        if component_count != 1 or any(degree != 2 for degree in degrees) or len(adjacency) < 3:
            bad.append(
                {
                    "vertex": list(vertex),
                    "link_components": component_count,
                    "link_degrees": degrees,
                    "incident_faces": len(link_edges),
                }
            )

    return {
        "vertex_count": len(links),
        "bad_vertex_count": len(bad),
        "bad_vertices": bad[:8],
        "link_component_histogram": {str(k): int(v) for k, v in sorted(component_histogram.items())},
        "link_degree_histogram": {str(k): int(v) for k, v in sorted(degree_histogram.items())},
    }


def _components_and_cavities(mask: np.ndarray) -> dict[str, Any]:
    structure = ndimage.generate_binary_structure(3, 1)
    solid_labels, solid_count = ndimage.label(mask, structure=structure)
    solid_sizes = np.bincount(solid_labels.ravel())[1:]
    fluid_labels, fluid_count = ndimage.label(~mask, structure=structure)
    border_labels = np.unique(
        np.concatenate(
            (
                fluid_labels[0, :, :].ravel(),
                fluid_labels[-1, :, :].ravel(),
                fluid_labels[:, 0, :].ravel(),
                fluid_labels[:, -1, :].ravel(),
                fluid_labels[:, :, 0].ravel(),
                fluid_labels[:, :, -1].ravel(),
            )
        )
    )
    border_set = {int(label) for label in border_labels if int(label) != 0}
    cavity_labels = [label for label in range(1, int(fluid_count) + 1) if label not in border_set]
    cavity_sizes = [int(np.count_nonzero(fluid_labels == label)) for label in cavity_labels]
    return {
        "solid_components": int(solid_count),
        "solid_component_sizes": sorted((int(v) for v in solid_sizes), reverse=True),
        "fluid_components": int(fluid_count),
        "cavities": len(cavity_labels),
        "cavity_sizes": sorted(cavity_sizes, reverse=True),
    }


def topology_metrics(mask: np.ndarray) -> dict[str, Any]:
    """Compute all topology invariants and the pass/fail disposition."""
    solid = _validated_mask(mask)
    faces = boundary_faces(solid)
    unique_edges, edge_counts = _edge_incidence(faces)
    unique_vertices = np.unique(faces.reshape(-1, 3), axis=0)
    incidence_values, incidence_counts = np.unique(edge_counts, return_counts=True)
    incidence_histogram = {str(int(k)): int(v) for k, v in zip(incidence_values, incidence_counts)}
    nonmanifold_edges = int(np.count_nonzero(edge_counts != 2))
    vertex_metrics = _vertex_link_metrics(faces)
    component_metrics = _components_and_cavities(solid)
    euler = int(len(unique_vertices) - len(unique_edges) + len(faces))

    reasons: list[str] = []
    if component_metrics["solid_components"] != 1:
        reasons.append("not_single_six_connected_component")
    if component_metrics["cavities"] != 0:
        reasons.append("enclosed_six_connected_fluid_cavity")
    if nonmanifold_edges != 0:
        reasons.append("boundary_edge_incidence_not_two")
    if vertex_metrics["bad_vertex_count"] != 0:
        reasons.append("boundary_vertex_link_not_single_cycle")
    if euler > 2 or euler % 2 != 0:
        reasons.append("inconsistent_euler_characteristic")

    return {
        "shape": [int(v) for v in solid.shape],
        "solid_cells": int(solid.sum()),
        "fluid_cells": int((~solid).sum()),
        **component_metrics,
        "boundary_faces": int(len(faces)),
        "boundary_edges": int(len(unique_edges)),
        "boundary_vertices": int(len(unique_vertices)),
        "surface_area_lu2": int(len(faces)),
        "euler_characteristic": euler,
        "edge_incidence_histogram": incidence_histogram,
        "nonmanifold_edges": nonmanifold_edges,
        **vertex_metrics,
        "passed": not reasons,
        "reasons": reasons,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def x01_reproduction() -> dict[str, Any]:
    if not X01_EVIDENCE.is_file():
        raise FileNotFoundError(f"missing {X01_EVIDENCE}")
    archived = json.loads(X01_EVIDENCE.read_text(encoding="utf-8"))
    rows = []
    for source in archived["voxel_ladder"]:
        length = float(source["length_lu"])
        measured = topology_metrics(build_production_mask(length))
        archived_cells = int(source["cells"])
        archived_faces = int(source["area_face_lu2"])
        rows.append(
            {
                "length_lu": length,
                "archived_cells": archived_cells,
                "measured_cells": measured["solid_cells"],
                "cells_match": archived_cells == measured["solid_cells"],
                "archived_boundary_faces": archived_faces,
                "measured_boundary_faces": measured["boundary_faces"],
                "boundary_faces_match": archived_faces == measured["boundary_faces"],
                "topology_passed": measured["passed"],
            }
        )
    return {
        "source_path": X01_EVIDENCE.as_posix(),
        "source_sha256": _sha256(X01_EVIDENCE),
        "rows": rows,
        "all_cells_match": all(row["cells_match"] for row in rows),
        "all_boundary_faces_match": all(row["boundary_faces_match"] for row in rows),
        "all_topology_passed": all(row["topology_passed"] for row in rows),
    }


def _compact_row(length: float, offsets: tuple[float, float, float], metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "length_lu": float(length),
        "offset_x": float(offsets[0]),
        "offset_y": float(offsets[1]),
        "offset_z": float(offsets[2]),
        "solid_cells": metrics["solid_cells"],
        "solid_components": metrics["solid_components"],
        "cavities": metrics["cavities"],
        "boundary_faces": metrics["boundary_faces"],
        "nonmanifold_edges": metrics["nonmanifold_edges"],
        "bad_vertex_count": metrics["bad_vertex_count"],
        "euler_characteristic": metrics["euler_characteristic"],
        "passed": metrics["passed"],
        "reasons": metrics["reasons"],
    }


def phase_grid() -> dict[str, Any]:
    rows = []
    for ox in PHASE_OFFSETS:
        for oy in PHASE_OFFSETS:
            for oz in PHASE_OFFSETS:
                metrics = topology_metrics(build_production_mask(40.0, ox, oy, oz))
                rows.append(_compact_row(40.0, (ox, oy, oz), metrics))
    failed = [row for row in rows if not row["passed"]]
    return {
        "length_lu": 40.0,
        "offsets": list(PHASE_OFFSETS),
        "expected_rows": 512,
        "row_count": len(rows),
        "passed_count": len(rows) - len(failed),
        "failed_count": len(failed),
        "failed_rows": failed,
        "min_solid_cells": min(row["solid_cells"] for row in rows),
        "max_solid_cells": max(row["solid_cells"] for row in rows),
        "min_boundary_faces": min(row["boundary_faces"] for row in rows),
        "max_boundary_faces": max(row["boundary_faces"] for row in rows),
        "max_solid_components": max(row["solid_components"] for row in rows),
        "max_cavities": max(row["cavities"] for row in rows),
        "max_nonmanifold_edges": max(row["nonmanifold_edges"] for row in rows),
        "max_bad_vertex_count": max(row["bad_vertex_count"] for row in rows),
        "euler_characteristics": sorted({row["euler_characteristic"] for row in rows}),
        "rows": rows,
    }


def _cube(shape: tuple[int, int, int], start: tuple[int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    x, y, z = start
    mask[z, y, x] = True
    return mask


def _shell(shape: tuple[int, int, int]) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    mask[1:-1, 1:-1, 1:-1] = False
    return mask


def counterexample_catalog() -> list[tuple[str, np.ndarray]]:
    edge_path = np.zeros((3, 4, 4), dtype=bool)
    for x, y, z in ((0, 0, 0), (1, 1, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)):
        edge_path[z, y, x] = True

    diagonal_cavity = np.ones((3, 3, 3), dtype=bool)
    diagonal_cavity[1, 1, 1] = False
    diagonal_cavity[0, 0, 0] = False

    two_shells = np.zeros((7, 7, 7), dtype=bool)
    two_shells[0:3, 0:3, 0:3] = _shell((3, 3, 3))
    two_shells[4:7, 4:7, 4:7] = _shell((3, 3, 3))

    shell_and_core = _shell((5, 5, 5))
    shell_and_core[2, 2, 2] = True

    block_and_cube = np.zeros((7, 3, 3), dtype=bool)
    block_and_cube[0:3, 0:3, 0:3] = True
    block_and_cube[6, 0, 0] = True

    checkerboard = np.zeros((3, 3, 3), dtype=bool)
    for z in range(3):
        for y in range(3):
            for x in range(3):
                checkerboard[z, y, x] = (x + y + z) % 2 == 0

    two_cavities = np.ones((5, 5, 5), dtype=bool)
    two_cavities[1, 1, 1] = False
    two_cavities[3, 3, 3] = False

    return [
        ("empty_mask", np.zeros((3, 3, 3), dtype=bool)),
        ("two_separated_cubes", _cube((5, 5, 5), (0, 0, 0)) | _cube((5, 5, 5), (4, 4, 4))),
        ("edge_touching_cubes", _cube((3, 3, 3), (0, 0, 0)) | _cube((3, 3, 3), (1, 1, 0))),
        ("vertex_touching_cubes", _cube((3, 3, 3), (0, 0, 0)) | _cube((3, 3, 3), (1, 1, 1))),
        ("hollow_3x3x3_shell", _shell((3, 3, 3))),
        ("hollow_5x5x5_shell", _shell((5, 5, 5))),
        ("two_enclosed_cavities", two_cavities),
        ("shell_plus_inner_cube", shell_and_core),
        ("two_disconnected_shells", two_shells),
        ("checkerboard_3x3x3", checkerboard),
        ("connected_edge_nonmanifold", edge_path),
        ("connected_edge_nonmanifold_transposed", edge_path.transpose(1, 0, 2)),
        ("solid_block_plus_separated_cube", block_and_cube),
        ("cavity_with_diagonal_fluid_contact", diagonal_cavity),
    ]


def positive_control_catalog() -> list[tuple[str, np.ndarray]]:
    through_hole = np.ones((3, 3, 3), dtype=bool)
    through_hole[:, 1, 1] = False
    return [
        ("single_cube", _cube((3, 3, 3), (1, 1, 1))),
        ("two_by_two_by_two_block", np.ones((2, 2, 2), dtype=bool)),
        ("full_domain", np.ones((3, 3, 3), dtype=bool)),
        ("through_hole_torus", through_hole),
    ]


def _evaluate_catalog(catalog: Iterable[tuple[str, np.ndarray]]) -> list[dict[str, Any]]:
    rows = []
    for name, mask in catalog:
        try:
            metrics = topology_metrics(mask)
        except Exception as exc:  # noqa: BLE001 - catalog records fail-closed behavior
            rows.append({"name": name, "accepted": False, "error": type(exc).__name__, "message": str(exc)})
        else:
            rows.append(
                {
                    "name": name,
                    "accepted": bool(metrics["passed"]),
                    "solid_components": metrics["solid_components"],
                    "cavities": metrics["cavities"],
                    "nonmanifold_edges": metrics["nonmanifold_edges"],
                    "bad_vertex_count": metrics["bad_vertex_count"],
                    "euler_characteristic": metrics["euler_characteristic"],
                    "reasons": metrics["reasons"],
                }
            )
    return rows


def input_contract_catalog() -> list[dict[str, Any]]:
    cases: list[tuple[str, Any]] = [
        ("not_ndarray", [[[True]]]),
        ("two_dimensional", np.ones((2, 2), dtype=bool)),
        ("float_dtype", np.ones((2, 2, 2), dtype=np.float64)),
        ("zero_dimension", np.ones((0, 2, 2), dtype=bool)),
        ("all_false", np.zeros((2, 2, 2), dtype=bool)),
    ]
    rows = []
    for name, value in cases:
        try:
            topology_metrics(value)
        except Exception as exc:  # noqa: BLE001
            rows.append({"name": name, "rejected": True, "error": type(exc).__name__})
        else:
            rows.append({"name": name, "rejected": False, "error": None})
    return rows


def run_audit() -> dict[str, Any]:
    if not PRODUCTION_SOURCE.is_file():
        raise FileNotFoundError(f"missing {PRODUCTION_SOURCE}")
    reproduction = x01_reproduction()
    ladder = []
    for length in LENGTHS:
        metrics = topology_metrics(build_production_mask(length))
        ladder.append(_compact_row(length, (0.0, 0.0, 0.0), metrics))
    phases = phase_grid()
    counterexamples = _evaluate_catalog(counterexample_catalog())
    positive_controls = _evaluate_catalog(positive_control_catalog())
    input_contract = input_contract_catalog()

    verdicts = {
        "x01_cells_exact": bool(reproduction["all_cells_match"]),
        "x01_boundary_faces_exact": bool(reproduction["all_boundary_faces_match"]),
        "x01_topology_passed": bool(reproduction["all_topology_passed"]),
        "all_lengths_passed": all(row["passed"] for row in ladder),
        "all_512_phases_passed": phases["row_count"] == 512 and phases["passed_count"] == 512,
        "all_counterexamples_rejected": len(counterexamples) >= 12 and all(not row["accepted"] for row in counterexamples),
        "all_positive_controls_accepted": all(row["accepted"] for row in positive_controls),
        "all_input_contract_cases_rejected": all(row["rejected"] for row in input_contract),
    }
    verdicts["all_passed"] = all(verdicts.values())
    return {
        "schema_version": 1,
        "lane": LANE,
        "scope": "production DARPA SUBOFF bare-hull voxel mask; deterministic geometry only",
        "definitions": {
            "solid_connectivity": "6-connected face neighbours",
            "fluid_connectivity": "6-connected face neighbours; corner/edge-only contact is not a passage",
            "closed_boundary": "every boundary edge is incident to exactly two quads",
            "manifold_vertex": "vertex link is one connected cycle with all link degrees equal to two",
            "euler_rule": "connected closed orientable boundary has chi=2-2g, hence chi<=2 and even",
        },
        "source_sha256": _sha256(PRODUCTION_SOURCE),
        "x01_reproduction": reproduction,
        "length_ladder": ladder,
        "phase_grid": phases,
        "counterexamples": counterexamples,
        "positive_controls": positive_controls,
        "input_contract": input_contract,
        "verdicts": verdicts,
        "solver_steps": 0,
        "remote_jobs": 0,
        "C_T": None,
        "stationary": "not_applicable_no_solver_run",
    }


def canonical_json(evidence: dict[str, Any]) -> str:
    return json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_evidence(evidence: dict[str, Any], json_path: Path, md_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(canonical_json(evidence), encoding="utf-8")
    md_path.write_text(render_markdown(evidence), encoding="utf-8")


def render_markdown(evidence: dict[str, Any]) -> str:
    v = evidence["verdicts"]
    lines = [
        "# X08 - SUBOFF bare-hull voxel topology audit",
        "",
        "## Scope and independence",
        "",
        "- Reconstructs the solid-fluid boundary directly from the production boolean mask.",
        "- Uses six-connected labelling for solids and enclosed fluid cavities.",
        "- Checks edge incidence and vertex links instead of inferring topology from cell count or area.",
        "- No solver step, force history, C_T, stationarity assessment, or remote job is used.",
        "",
        "## Frozen definitions",
        "",
    ]
    for key, value in evidence["definitions"].items():
        lines.append(f"- `{key}`: {value}.")
    lines.extend(
        [
            "",
            "## X01 reproduction",
            "",
            "| L (lu) | archived cells | measured cells | archived faces | measured faces | topology |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in evidence["x01_reproduction"]["rows"]:
        lines.append(
            f"| {row['length_lu']:.0f} | {row['archived_cells']} | {row['measured_cells']} | "
            f"{row['archived_boundary_faces']} | {row['measured_boundary_faces']} | {row['topology_passed']} |"
        )
    lines.extend(
        [
            "",
            "## Production length ladder",
            "",
            "| L (lu) | cells | components | cavities | faces | nonmanifold edges | bad vertices | chi | pass |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in evidence["length_ladder"]:
        lines.append(
            f"| {row['length_lu']:.0f} | {row['solid_cells']} | {row['solid_components']} | {row['cavities']} | "
            f"{row['boundary_faces']} | {row['nonmanifold_edges']} | {row['bad_vertex_count']} | "
            f"{row['euler_characteristic']} | {row['passed']} |"
        )
    phase = evidence["phase_grid"]
    lines.extend(
        [
            "",
            "## L=40 full phase grid",
            "",
            f"- Grid: 8 x 8 x 8 = {phase['row_count']} rows; expected {phase['expected_rows']}.",
            f"- Passed: {phase['passed_count']}; failed: {phase['failed_count']}.",
            f"- Solid cells range: {phase['min_solid_cells']} to {phase['max_solid_cells']}.",
            f"- Boundary faces range: {phase['min_boundary_faces']} to {phase['max_boundary_faces']}.",
            f"- Maximum components/cavities/nonmanifold edges/bad vertices: "
            f"{phase['max_solid_components']}/{phase['max_cavities']}/"
            f"{phase['max_nonmanifold_edges']}/{phase['max_bad_vertex_count']}.",
            f"- Euler characteristics: {phase['euler_characteristics']}.",
            "",
            "## Predeclared counterexamples",
            "",
            "| case | accepted | components | cavities | nonmanifold edges | bad vertices | reasons |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in evidence["counterexamples"]:
        if "error" in row:
            lines.append(f"| {row['name']} | false | - | - | - | - | {row['error']} |")
        else:
            lines.append(
                f"| {row['name']} | {str(row['accepted']).lower()} | {row['solid_components']} | "
                f"{row['cavities']} | {row['nonmanifold_edges']} | {row['bad_vertex_count']} | "
                f"{', '.join(row['reasons']) or '-'} |"
            )
    lines.extend(
        [
            "",
            "## Positive controls",
            "",
            "| case | accepted | components | cavities | nonmanifold edges | bad vertices | chi |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in evidence["positive_controls"]:
        lines.append(
            f"| {row['name']} | {str(row['accepted']).lower()} | {row['solid_components']} | "
            f"{row['cavities']} | {row['nonmanifold_edges']} | {row['bad_vertex_count']} | "
            f"{row['euler_characteristic']} |"
        )
    lines.extend(
        [
            "",
            "## Verdicts",
            "",
        ]
    )
    for key, value in v.items():
        lines.append(f"- `{key}`: {str(value).lower()}.")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- A closed manifold voxel boundary is necessary but not sufficient for hydrodynamic accuracy.",
            "- The audit does not validate the analytic profile transcription, wetted-area normalization, or force calculation.",
            "- Six-connected fluid is a discrete modelling choice; corner/edge-only contact is not treated as a finite passage.",
            "- Geometry ratios and topology invariants are not C_T error estimates.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x08_voxel_topology.py --out docs/suboff_accuracy/X08_voxel_topology.json --md docs/suboff_accuracy/X08_voxel_topology.md",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x08_voxel_topology.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x08_test_voxel_topology.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def check_evidence(json_path: Path = DEFAULT_JSON) -> bool:
    if not json_path.is_file():
        raise FileNotFoundError(f"missing {json_path}")
    archived = json.loads(json_path.read_text(encoding="utf-8"))
    fresh = run_audit()
    return canonical_json(archived) == canonical_json(fresh)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true", help="recompute and compare with committed JSON")
    args = parser.parse_args(argv)
    evidence = run_audit()
    if args.check:
        archived = json.loads(args.out.read_text(encoding="utf-8"))
        passed = canonical_json(archived) == canonical_json(evidence)
        print(f"passed={str(passed).lower()} all_passed={str(evidence['verdicts']['all_passed']).lower()}")
        return 0 if passed and evidence["verdicts"]["all_passed"] else 1
    write_evidence(evidence, args.out, args.md)
    print(f"passed={str(evidence['verdicts']['all_passed']).lower()} rows={len(evidence['phase_grid']['rows'])}")
    return 0 if evidence["verdicts"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
