#!/usr/bin/env python3
"""Tests for the X19 variant-aware SUBOFF sensitivity audit."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x19_variant_sensitivity as x19  # noqa: E402


@pytest.fixture(scope="module")
def report() -> dict:
    extract = Path(__file__).resolve().parents[2] / "docs/suboff_accuracy/X19_x12_raw_extract.json"
    return x19.build_report(extract)


def _row(report: dict, length: float, axis: str, h: float = 0.001) -> dict:
    return next(
        r
        for r in report["analytic_scan"]["rows"]
        if r["length_lu"] == length and r["axis"] == axis and r["h_rel"] == h
    )


def test_mother_area_matches_existing_helper(report: dict) -> None:
    assert max(abs(r["relative_difference"]) for r in report["analytic_scan"]["mother_parity"]) < 1e-6


def test_radius_area_elasticity_matches_mother_result(report: dict) -> None:
    assert _row(report, 60.0, "r_over_l")["area_elasticity_8000"] == pytest.approx(
        1.0206059615, rel=1e-8
    )


def test_radius_volume_elasticity_is_two(report: dict) -> None:
    assert _row(report, 60.0, "r_over_l")["volume_elasticity_8000"] == pytest.approx(
        2.0, rel=1e-10
    )


def test_length_diameter_axis_is_not_area_invariant(report: dict) -> None:
    value = _row(report, 60.0, "l_over_d_mult")["area_elasticity_8000"]
    assert value < -0.8


def test_nose_axis_is_not_area_invariant(report: dict) -> None:
    assert abs(_row(report, 60.0, "nose_len_mult")["area_elasticity_8000"]) > 1e-4


def test_stern_axis_is_not_area_invariant(report: dict) -> None:
    assert abs(_row(report, 60.0, "stern_len_mult")["area_elasticity_8000"]) > 1e-4


def test_elasticities_are_length_scale_invariant(report: dict) -> None:
    for axis in x19.AXES:
        values = [_row(report, length, axis)["area_elasticity_8000"] for length in (40.0, 60.0, 120.0)]
        assert max(values) - min(values) < 1e-12


def test_quadrature_convergence_gate(report: dict) -> None:
    assert report["summary"]["max_area_convergence_rel"] <= 1e-6
    assert report["summary"]["max_volume_convergence_rel"] <= 1e-6


def test_step_size_does_not_change_sign(report: dict) -> None:
    for axis in x19.AXES:
        values = [_row(report, 60.0, axis, h)["area_elasticity_8000"] for h in (0.001, 0.01, 0.05)]
        assert all(value * values[0] > 0.0 for value in values)
        assert max(values) - min(values) < 0.02


def test_invalid_length_is_rejected() -> None:
    with pytest.raises(ValueError):
        x19.variant_geometry(0.0)


def test_invalid_panel_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        x19.variant_geometry(40.0, panels=2)


def test_invalid_axis_is_rejected() -> None:
    with pytest.raises(ValueError):
        x19.central_elasticity(40.0, "not_an_axis", 0.001)


def test_invalid_step_is_rejected() -> None:
    with pytest.raises(ValueError):
        x19.central_elasticity(40.0, "r_over_l", 0.0)


def test_extract_payload_hash_is_authenticated() -> None:
    path = Path(__file__).resolve().parents[2] / "docs/suboff_accuracy/X19_x12_raw_extract.json"
    extract = x19.load_x12_extract(path)
    assert extract["payload_sha256"] == x19._canonical_sha256(extract["payload"])


def test_tampered_extract_is_rejected(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[2] / "docs/suboff_accuracy/X19_x12_raw_extract.json"
    obj = json.loads(source.read_text(encoding="utf-8"))
    obj["payload"]["rows"][0]["fx0"] += 1.0
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        x19.load_x12_extract(path)


def test_x12_three_hull_form_elasticities_flip_sign(report: dict) -> None:
    flips = set(report["summary"]["sign_flip_tags"])
    assert flips == {"l_over_d_p1pct", "nose_len_p1pct", "stern_len_p1pct"}


def test_x12_non_geometry_rows_are_unchanged(report: dict) -> None:
    rows = {r["tag"]: r for r in report["x12_recompute"]["rows"]}
    for tag in ("u_in_p1pct", "re_p10pct", "eps_m20pct"):
        assert abs(rows[tag]["relative_change"]) < 1e-12


def test_x12_radius_row_is_only_quadrature_limited(report: dict) -> None:
    row = next(r for r in report["x12_recompute"]["rows"] if r["tag"] == "r_over_l_p1pct")
    assert abs(row["relative_change"]) < 1e-6


def test_stable_hash_is_reproducible(report: dict) -> None:
    obj = copy.deepcopy(report)
    stable = obj.pop("stable_sha256")
    obj.pop("wall_s")
    assert stable == x19._canonical_sha256(obj)


def test_all_predeclared_verdicts_pass(report: dict) -> None:
    assert report["all_pass"] is True
    assert all(report["verdicts"].values())
