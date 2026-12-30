"""Tests for the X131 adversarial audit of X08 bare-hull topology sufficiency."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x08_voxel_topology as x08
from tools.suboff_accuracy import x131_x08_topology_sufficiency as x131


@pytest.fixture(scope="module")
def report() -> dict:
    return x131.build_report()


def _row(rows: list[dict], name: str) -> dict:
    return next(row for row in rows if row["name"] == name)


def test_summary_exact(report: dict) -> None:
    assert report["summary"] == {
        "x01_rows_reproduced": 7,
        "length_rows_reproduced": 8,
        "phase_rows_reproduced": 512,
        "all_archived_facts_reproduced": True,
        "counterexample_count": 12,
        "x08_false_accept_count": 12,
        "domain_boundary_false_accepts": 6,
        "nonzero_genus_false_accepts": 6,
        "strict_rejection_count": 12,
        "legal_control_count": 7,
        "legal_control_pass_count": 7,
        "independent_euler_all_match": True,
        "blocking_finding_count": 2,
        "target_gate_pass": False,
        "strict_reference_pass": True,
    }


def test_archived_x08_facts_are_reproduced(report: dict) -> None:
    reproduction = report["reproduction"]
    assert reproduction["all_archived_facts_reproduced"] is True
    assert reproduction["production_source_hash_match"] is True
    assert reproduction["x01"]["comparison"]["match"] is True
    assert reproduction["length_ladder"]["match"] is True
    assert reproduction["phase_grid"]["rows"]["match"] is True
    assert reproduction["phase_grid"]["summary"]["match"] is True


def test_target_inputs_are_hash_bound(report: dict) -> None:
    for item in report["inputs"].values():
        assert item["sha256"] is not None
        assert len(item["sha256"]) == 64


def test_target_positive_controls_already_demonstrate_scope_gap() -> None:
    archived = json.loads(x131.TARGET_EVIDENCE.read_text(encoding="utf-8"))
    full_domain = _row(archived["positive_controls"], "full_domain")
    torus = _row(archived["positive_controls"], "through_hole_torus")
    assert full_domain["accepted"] is True
    assert torus["accepted"] is True
    assert torus["euler_characteristic"] == 0


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("corner_cube", "domain_boundary_contact"),
        ("face_center_cube", "domain_boundary_contact"),
        ("edge_center_cube", "domain_boundary_contact"),
        ("full_domain", "domain_boundary_contact"),
        ("boundary_slab", "domain_boundary_contact"),
        ("boundary_block", "domain_boundary_contact"),
        ("through_hole_z", "nonzero_genus"),
        ("through_hole_x", "nonzero_genus"),
        ("through_hole_y", "nonzero_genus"),
        ("rectangular_through_hole", "nonzero_genus"),
        ("two_through_holes", "nonzero_genus"),
        ("three_through_holes", "nonzero_genus"),
    ],
)
def test_predeclared_counterexample_is_old_false_accept_and_strict_reject(report: dict, name: str, category: str) -> None:
    row = _row(report["counterexamples"], name)
    assert row["category"] == category
    assert row["old_passed"] is True
    assert row["strict_passed"] is False
    assert row["euler_match"] is True
    if category == "domain_boundary_contact":
        assert row["boundary_contact_cells"] > 0
        assert "solid_touches_domain_boundary" in row["strict_reasons"]
    else:
        assert row["boundary_contact_cells"] == 0
        assert row["euler_independent"] < 2
        assert "bare_hull_requires_euler_characteristic_two" in row["strict_reasons"]


@pytest.mark.parametrize(
    "name",
    [
        "center_cube",
        "centered_block",
        "centered_rectangular_block",
        "production_L20",
        "production_L30",
        "production_L40",
        "production_L60",
    ],
)
def test_legal_control_passes_strict_gate(report: dict, name: str) -> None:
    row = _row(report["legal_controls"], name)
    assert row["old_passed"] is True
    assert row["strict_passed"] is True
    assert row["boundary_contact_cells"] == 0
    assert row["euler_x08"] == row["euler_independent"] == 2
    assert row["strict_reasons"] == []


def test_independent_euler_exact_for_cube_and_block() -> None:
    cube = np.zeros((3, 3, 3), dtype=np.bool_)
    cube[1, 1, 1] = True
    assert x131.independent_euler(cube) == 2
    assert x131.independent_euler(np.ones((2, 2, 2), dtype=np.bool_)) == 2


def test_independent_euler_exact_for_full_domain() -> None:
    assert x131.independent_euler(np.ones((3, 3, 3), dtype=np.bool_)) == 2


def test_independent_euler_exact_for_genus_one() -> None:
    mask = np.ones((3, 3, 3), dtype=np.bool_)
    mask[:, 1, 1] = False
    assert x131.independent_euler(mask) == 0


def test_independent_euler_exact_for_genus_two() -> None:
    mask = x131._through_hole((3, 3, 5), axis=2, holes=((1, 1), (3, 1)))
    assert x131.independent_euler(mask) == -2


def test_boundary_contact_counts_unique_cells() -> None:
    corner = np.zeros((5, 5, 5), dtype=np.bool_)
    corner[0, 0, 0] = True
    assert x131.boundary_contact_cells(corner) == 1
    assert x131.boundary_contact_cells(np.ones((3, 3, 3), dtype=np.bool_)) == 26


@pytest.mark.parametrize(
    "mask",
    [
        [[[True]]],
        np.ones((2, 2), dtype=np.bool_),
        np.ones((2, 2, 2), dtype=np.float64),
        np.ones((0, 2, 2), dtype=np.bool_),
        np.zeros((2, 2, 2), dtype=np.bool_),
    ],
)
def test_strict_gate_rejects_invalid_mask_contract(mask: object) -> None:
    with pytest.raises(x08.TopologyContractError):
        x131.strict_metrics(mask)  # type: ignore[arg-type]


def test_findings_are_blocking_and_scoped(report: dict) -> None:
    assert [item["id"] for item in report["findings"]] == ["X131-F1", "X131-F2"]
    assert all(item["blocking"] is True for item in report["findings"])
    assert report["disposition"] == "request_changes_to_x08_bare_hull_sufficiency_claim"


def test_report_has_no_nonfinite_json_values(report: dict) -> None:
    encoded = x131._canonical_json(report)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
    assert json.loads(encoded) == report


def test_markdown_contains_key_evidence(report: dict) -> None:
    text = x131.render_markdown(report)
    assert "512/512" in text
    assert "12/12" in text
    assert "7/7" in text
    assert "X131-F1" in text
    assert "X131-F2" in text
    assert "pending independent review" in text


def test_outputs_are_deterministic(report: dict, tmp_path: Path) -> None:
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    x131.write_outputs(report, json_path, md_path)
    first_json = json_path.read_bytes()
    first_md = md_path.read_bytes()
    x131.write_outputs(report, json_path, md_path)
    assert json_path.read_bytes() == first_json
    assert md_path.read_bytes() == first_md


def test_check_cli_fails_closed_on_real_target(report: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    monkeypatch.setattr(x131, "build_report", lambda: report)
    rc = x131.main(["--check", "--json", str(json_path), "--markdown", str(md_path)])
    assert rc == 1
    assert json_path.is_file()
    assert md_path.is_file()
    assert json.loads(json_path.read_text(encoding="utf-8"))["summary"]["target_gate_pass"] is False
