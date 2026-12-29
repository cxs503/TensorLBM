"""Tests for the X08 SUBOFF voxel-topology audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x08_voxel_topology as x08


@pytest.fixture(scope="module")
def audit() -> dict:
    return x08.run_audit()


def _catalog_row(rows: list[dict], name: str) -> dict:
    return next(row for row in rows if row["name"] == name)


def test_single_cube_exact_invariants() -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    metrics = x08.topology_metrics(mask)
    assert metrics["passed"] is True
    assert metrics["solid_components"] == 1
    assert metrics["cavities"] == 0
    assert metrics["boundary_faces"] == 6
    assert metrics["boundary_edges"] == 12
    assert metrics["boundary_vertices"] == 8
    assert metrics["euler_characteristic"] == 2
    assert metrics["edge_incidence_histogram"] == {"2": 12}


def test_two_by_two_block_exact_invariants() -> None:
    metrics = x08.topology_metrics(np.ones((2, 2, 2), dtype=bool))
    assert metrics["passed"] is True
    assert metrics["boundary_faces"] == 24
    assert metrics["boundary_edges"] == 48
    assert metrics["boundary_vertices"] == 26
    assert metrics["euler_characteristic"] == 2


def test_full_domain_is_closed_manifold() -> None:
    metrics = x08.topology_metrics(np.ones((3, 3, 3), dtype=bool))
    assert metrics["passed"] is True
    assert metrics["boundary_faces"] == 54
    assert metrics["euler_characteristic"] == 2


def test_through_hole_is_valid_genus_one_control() -> None:
    mask = np.ones((3, 3, 3), dtype=bool)
    mask[:, 1, 1] = False
    metrics = x08.topology_metrics(mask)
    assert metrics["passed"] is True
    assert metrics["solid_components"] == 1
    assert metrics["cavities"] == 0
    assert metrics["euler_characteristic"] == 0


def test_separated_cubes_rejected() -> None:
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[0, 0, 0] = True
    mask[4, 4, 4] = True
    metrics = x08.topology_metrics(mask)
    assert metrics["passed"] is False
    assert metrics["solid_components"] == 2
    assert "not_single_six_connected_component" in metrics["reasons"]


def test_edge_touching_cubes_rejected() -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[0, 0, 0] = True
    mask[0, 1, 1] = True
    metrics = x08.topology_metrics(mask)
    assert metrics["passed"] is False
    assert metrics["nonmanifold_edges"] > 0
    assert metrics["bad_vertex_count"] > 0


def test_vertex_touching_cubes_rejected() -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[0, 0, 0] = True
    mask[1, 1, 1] = True
    metrics = x08.topology_metrics(mask)
    assert metrics["passed"] is False
    assert metrics["bad_vertex_count"] > 0
    assert "boundary_vertex_link_not_single_cycle" in metrics["reasons"]


def test_hollow_shell_rejected_by_cavity() -> None:
    metrics = x08.topology_metrics(x08._shell((3, 3, 3)))
    assert metrics["passed"] is False
    assert metrics["solid_components"] == 1
    assert metrics["cavities"] == 1
    assert metrics["nonmanifold_edges"] == 0
    assert metrics["bad_vertex_count"] == 0


def test_two_cavities_counted_separately() -> None:
    mask = np.ones((5, 5, 5), dtype=bool)
    mask[1, 1, 1] = False
    mask[3, 3, 3] = False
    metrics = x08.topology_metrics(mask)
    assert metrics["cavities"] == 2
    assert metrics["passed"] is False


def test_connected_edge_nonmanifold_rejected() -> None:
    mask = dict(x08.counterexample_catalog())["connected_edge_nonmanifold"]
    metrics = x08.topology_metrics(mask)
    assert metrics["solid_components"] == 1
    assert metrics["cavities"] == 0
    assert metrics["nonmanifold_edges"] == 1
    assert metrics["passed"] is False


def test_checkerboard_rejected() -> None:
    mask = dict(x08.counterexample_catalog())["checkerboard_3x3x3"]
    metrics = x08.topology_metrics(mask)
    assert metrics["solid_components"] > 1
    assert metrics["nonmanifold_edges"] > 0
    assert metrics["passed"] is False


def test_empty_mask_rejected() -> None:
    with pytest.raises(x08.TopologyContractError, match="at least one solid cell"):
        x08.topology_metrics(np.zeros((2, 2, 2), dtype=bool))


def test_non_bool_dtype_rejected() -> None:
    with pytest.raises(x08.TopologyContractError, match="dtype must be bool"):
        x08.topology_metrics(np.ones((2, 2, 2), dtype=np.float64))


def test_wrong_dimension_rejected() -> None:
    with pytest.raises(x08.TopologyContractError, match="must be 3-D"):
        x08.topology_metrics(np.ones((2, 2), dtype=bool))


def test_zero_dimension_rejected() -> None:
    with pytest.raises(x08.TopologyContractError, match="dimensions must be positive"):
        x08.topology_metrics(np.ones((0, 2, 2), dtype=bool))


def test_non_array_rejected() -> None:
    with pytest.raises(x08.TopologyContractError, match="numpy.ndarray"):
        x08.topology_metrics([[[True]]])


def test_boundary_face_count_matches_independent_neighbour_sum() -> None:
    rng = np.random.default_rng(801)
    for shape in ((3, 4, 5), (4, 4, 4), (2, 3, 2)):
        for _ in range(8):
            mask = rng.random(shape) < 0.45
            if not mask.any():
                mask[0, 0, 0] = True
            expected = 0
            for z, y, x in np.argwhere(mask):
                for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    zz, yy, xx = int(z + dz), int(y + dy), int(x + dx)
                    inside = 0 <= zz < shape[0] and 0 <= yy < shape[1] and 0 <= xx < shape[2]
                    if not inside or not mask[zz, yy, xx]:
                        expected += 1
            assert len(x08.boundary_faces(mask)) == expected


def test_cube_vertex_links_are_single_cycles() -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    metrics = x08.topology_metrics(mask)
    assert metrics["link_component_histogram"] == {"1": 8}
    assert metrics["link_degree_histogram"] == {"2": 24}
    assert metrics["bad_vertex_count"] == 0


def test_production_length_ladder_passes(audit: dict) -> None:
    rows = audit["length_ladder"]
    assert [row["length_lu"] for row in rows] == list(x08.LENGTHS)
    assert all(row["passed"] for row in rows)
    assert all(row["solid_components"] == 1 for row in rows)
    assert all(row["cavities"] == 0 for row in rows)
    assert all(row["nonmanifold_edges"] == 0 for row in rows)
    assert all(row["bad_vertex_count"] == 0 for row in rows)
    assert all(row["euler_characteristic"] == 2 for row in rows)


def test_x01_cells_and_faces_reproduced_exactly(audit: dict) -> None:
    reproduction = audit["x01_reproduction"]
    assert reproduction["all_cells_match"] is True
    assert reproduction["all_boundary_faces_match"] is True
    assert reproduction["all_topology_passed"] is True
    assert len(reproduction["rows"]) == 7
    assert all(row["cells_match"] and row["boundary_faces_match"] for row in reproduction["rows"])


def test_phase_grid_is_complete_unique_and_all_pass(audit: dict) -> None:
    phase = audit["phase_grid"]
    assert phase["row_count"] == 512
    assert phase["passed_count"] == 512
    assert phase["failed_count"] == 0
    offsets = {(row["offset_x"], row["offset_y"], row["offset_z"]) for row in phase["rows"]}
    assert len(offsets) == 512
    assert phase["max_solid_components"] == 1
    assert phase["max_cavities"] == 0
    assert phase["max_nonmanifold_edges"] == 0
    assert phase["max_bad_vertex_count"] == 0
    assert phase["euler_characteristics"] == [2]


def test_counterexample_catalog_has_at_least_twelve_and_rejects_all(audit: dict) -> None:
    rows = audit["counterexamples"]
    assert len(rows) >= 12
    assert all(row["accepted"] is False for row in rows)


def test_positive_controls_are_accepted(audit: dict) -> None:
    rows = audit["positive_controls"]
    assert len(rows) == 4
    assert all(row["accepted"] is True for row in rows)
    torus = _catalog_row(rows, "through_hole_torus")
    assert torus["euler_characteristic"] == 0


def test_input_contract_catalog_rejects_all(audit: dict) -> None:
    rows = audit["input_contract"]
    assert len(rows) == 5
    assert all(row["rejected"] is True for row in rows)


def test_invalid_production_length_and_phase_rejected() -> None:
    with pytest.raises(x08.TopologyContractError, match="length must be positive"):
        x08.build_production_mask(-1.0)
    with pytest.raises(x08.TopologyContractError, match="must be finite"):
        x08.build_production_mask(40.0, offset_x=float("nan"))


def test_evidence_is_deterministic_json_without_nan(audit: dict) -> None:
    encoded = x08.canonical_json(audit)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
    assert json.loads(encoded) == audit
    assert x08.canonical_json(json.loads(encoded)) == encoded


def test_markdown_contains_key_evidence(audit: dict) -> None:
    text = x08.render_markdown(audit)
    assert "512" in text
    assert "116629" in text
    assert "14" in text
    assert "all_passed" in text
    assert "No solver step" in text


def test_all_verdicts_true(audit: dict) -> None:
    assert audit["verdicts"]["all_passed"] is True
    assert all(value is True for key, value in audit["verdicts"].items() if key != "all_passed")
    assert audit["solver_steps"] == 0
    assert audit["remote_jobs"] == 0
    assert audit["C_T"] is None


def test_committed_evidence_matches_fresh_schema(audit: dict) -> None:
    path = Path(x08.DEFAULT_JSON)
    assert path.is_file()
    archived = json.loads(path.read_text(encoding="utf-8"))
    assert archived["lane"] == "X08"
    assert archived["verdicts"] == audit["verdicts"]
    assert archived["phase_grid"]["passed_count"] == audit["phase_grid"]["passed_count"]
    assert archived["source_sha256"] == audit["source_sha256"]
