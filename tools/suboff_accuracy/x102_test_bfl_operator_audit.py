"""Tests for the X102 nonuniform D3Q19 BFL operator audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x102_bfl_operator_audit as x102


@pytest.fixture(scope="module")
def report() -> dict:
    return x102.build_report()


def _one_case(
    direction: int = 1,
    q_value: float = 0.625,
    fraction: float = 0.75,
    force_frame: str = "wall",
) -> dict:
    fields = x102._synthetic_fields()
    mask = torch.zeros_like(fields["f_prev"], dtype=torch.bool)
    mask[direction] = True
    q_field = torch.full_like(fields["f_prev"], q_value)
    production_out, production_force = x102.bouzidi_bounce_back_d3q19(
        fields["f"],
        fields["f_prev"],
        mask,
        q_field,
        wall_velocity=fields["wall_velocity"],
        wall_density=fields["wall_density"],
        boundary_fraction=fraction,
        return_force=True,
        force_frame=force_frame,
    )
    reference = x102.reference_bfl(
        fields["f"],
        fields["f_prev"],
        mask,
        q_field,
        wall_velocity=fields["wall_velocity"],
        wall_density=fields["wall_density"],
        boundary_fraction=fraction,
        force_frame=force_frame,
    )
    production_mass, production_momentum = x102._moments_delta(production_out - fields["f"])
    return {
        "production_out": production_out,
        "production_force": x102._plain_force(production_force),
        "production_mass": production_mass,
        "production_momentum": production_momentum,
        "reference": reference,
    }


def test_report_schema_and_provenance(report: dict) -> None:
    assert report["schema"] == x102.SCHEMA
    assert len(report["inputs"]) == len(x102.SOURCE_PATHS)
    assert all(len(item["sha256"]) == 64 for item in report["inputs"])
    assert report["source_commit"] is None or len(report["source_commit"]) == 40


def test_synthetic_matrix_has_all_720_cases(report: dict) -> None:
    matrix = report["synthetic_matrix"]
    assert matrix["case_count"] == 720
    assert matrix["expected_case_count"] == 720
    assert len(matrix["records"]) == 720


def test_synthetic_matrix_passes(report: dict) -> None:
    assert report["synthetic_matrix"]["pass"] is True
    assert report["summary"]["synthetic_pass"] is True


@pytest.mark.parametrize(
    "key", ["population_max_abs", "mass_max_abs", "momentum_max_abs", "force_max_abs"]
)
def test_synthetic_residuals_are_within_tolerance(report: dict, key: str) -> None:
    assert report["synthetic_matrix"]["max_residuals"][key] <= x102.RESIDUAL_TOL


def test_worst_case_is_bound_to_a_real_matrix_row(report: dict) -> None:
    matrix = report["synthetic_matrix"]
    for key, case in matrix["worst_cases"].items():
        assert case["residuals"][key] == matrix["max_residuals"][key]
        assert case in matrix["records"]


def test_phase_audit_has_all_16_cases(report: dict) -> None:
    phases = report["suboff_phase_audit"]
    assert phases["case_count"] == 16
    assert phases["expected_case_count"] == 16
    assert phases["pass"] is True


@pytest.mark.parametrize("row_index", range(16))
def test_each_phase_row_passes(report: dict, row_index: int) -> None:
    row = report["suboff_phase_audit"]["rows"][row_index]
    assert row["pass"] is True
    assert row["active_links"] > 0
    assert row["active_nodes"] > 0


def test_phase_offsets_are_complete(report: dict) -> None:
    rows = report["suboff_phase_audit"]["rows"]
    for hull_length in (20, 40):
        offsets = [row["phase_offset"] for row in rows if row["hull_cells_L"] == hull_length]
        assert offsets == list(x102.PHASE_OFFSETS)


def test_phase_decomposition_is_exact(report: dict) -> None:
    for row in report["suboff_phase_audit"]["rows"]:
        assert row["decomposition_residual_max_abs"] <= x102.RESIDUAL_TOL
        assert row["production_reference_residual_max_abs"] <= x102.RESIDUAL_TOL
        assert row["interpolation_reference_residual_max_abs"] <= x102.RESIDUAL_TOL
        assert row["correction_reference_residual_max_abs"] <= x102.RESIDUAL_TOL


def test_moving_correction_has_both_signs_on_suboff_masks(report: dict) -> None:
    for row in report["suboff_phase_audit"]["rows"]:
        source = row["moving_correction_source"]
        assert source["min"] < 0.0 < source["max"]
        assert source["nodes_over_1e_12"] > 0


def test_phase_source_summary_is_bound_to_rows(report: dict) -> None:
    rows = report["suboff_phase_audit"]["rows"]
    summary = report["summary"]
    assert summary["phase_total_source_max_abs"] == max(row["total_source"]["max_abs"] for row in rows)
    assert summary["phase_interpolation_source_max_abs"] == max(
        row["interpolation_source"]["max_abs"] for row in rows
    )
    assert summary["phase_moving_correction_source_max_abs"] == max(
        row["moving_correction_source"]["max_abs"] for row in rows
    )
    assert summary["phase_cases_with_both_correction_signs"] == 16
    assert summary["phase_moving_correction_to_total_max_ratio"] < 1.0e-6


def test_full_direction_mass_control(report: dict) -> None:
    control = report["symmetry_controls"]["full_direction"]
    assert abs(control["mass_delta"]) <= x102.RESIDUAL_TOL
    assert control["mass_pass"] is True


def test_full_direction_momentum_control(report: dict) -> None:
    control = report["symmetry_controls"]["full_direction"]
    assert control["momentum_delta"] == pytest.approx([0.12, 0.0, 0.0], abs=x102.RESIDUAL_TOL)
    assert control["momentum_pass"] is True


def test_single_link_mass_counterexample(report: dict) -> None:
    control = report["symmetry_controls"]["single_link"]
    assert control["mass_delta"] == pytest.approx(-0.02, abs=x102.RESIDUAL_TOL)
    assert control["counterexample_pass"] is True


def test_symmetry_controls_pass(report: dict) -> None:
    assert report["symmetry_controls"]["pass"] is True
    assert report["summary"]["controls_pass"] is True


@pytest.mark.parametrize("direction", range(1, 19))
def test_each_direction_matches_production(direction: int) -> None:
    case = _one_case(direction=direction)
    reference = case["reference"]
    assert torch.equal(case["production_out"], reference["f_out"])
    assert torch.equal(case["production_mass"], reference["mass_delta"])
    assert torch.equal(case["production_momentum"], reference["momentum_delta"])
    assert torch.equal(case["production_force"], reference["force"])


@pytest.mark.parametrize("q_value", x102.Q_VALUES)
def test_each_q_branch_matches_production(q_value: float) -> None:
    case = _one_case(q_value=q_value)
    assert torch.equal(case["production_out"], case["reference"]["f_out"])
    assert torch.equal(case["production_force"], case["reference"]["force"])


@pytest.mark.parametrize("fraction", x102.FRACTIONS)
def test_each_boundary_fraction_matches_production(fraction: float) -> None:
    case = _one_case(fraction=fraction)
    assert torch.equal(case["production_out"], case["reference"]["f_out"])
    assert torch.equal(case["production_force"], case["reference"]["force"])


@pytest.mark.parametrize("force_frame", x102.FORCE_FRAMES)
def test_each_force_frame_matches_production(force_frame: str) -> None:
    case = _one_case(force_frame=force_frame)
    assert torch.equal(case["production_out"], case["reference"]["f_out"])
    assert torch.equal(case["production_force"], case["reference"]["force"])


def test_transparent_call_is_exact_noop() -> None:
    case = _one_case(fraction=0.0, force_frame="laboratory")
    fields = x102._synthetic_fields()
    assert torch.equal(case["production_out"], fields["f"])
    assert torch.count_nonzero(case["production_force"]) == 0
    assert torch.count_nonzero(case["reference"]["force"]) == 0


def test_force_frames_differ_by_transparent_background() -> None:
    laboratory = _one_case(force_frame="laboratory")
    wall = _one_case(force_frame="wall")
    assert not torch.equal(laboratory["production_force"], wall["production_force"])
    assert torch.equal(laboratory["production_out"], wall["production_out"])


def test_q_half_branches_are_continuous() -> None:
    below = _one_case(q_value=0.5 - 1.0e-10)
    above = _one_case(q_value=0.5 + 1.0e-10)
    assert torch.allclose(below["production_out"], above["production_out"], atol=1.0e-8, rtol=0.0)


def test_reference_rejects_invalid_force_frame() -> None:
    fields = x102._synthetic_fields()
    mask = torch.zeros_like(fields["f_prev"], dtype=torch.bool)
    with pytest.raises(ValueError, match="force_frame"):
        x102.reference_bfl(
            fields["f"],
            fields["f_prev"],
            mask,
            torch.full_like(fields["f_prev"], 0.5),
            force_frame="invalid",
        )


def test_reference_requires_wall_density() -> None:
    fields = x102._synthetic_fields()
    mask = torch.zeros_like(fields["f_prev"], dtype=torch.bool)
    with pytest.raises(ValueError, match="wall_density"):
        x102.reference_bfl(
            fields["f"],
            fields["f_prev"],
            mask,
            torch.full_like(fields["f_prev"], 0.5),
            wall_velocity=fields["wall_velocity"],
        )


def test_markdown_is_deterministic(report: dict) -> None:
    assert x102.render_md(report) == x102.render_md(report)
    text = x102.render_md(report)
    assert "720" in text
    assert "0.12" in text
    assert "No C_T is reported" in text


def test_report_is_json_serializable(report: dict) -> None:
    encoded = json.dumps(report, ensure_ascii=False)
    assert encoded
    assert json.loads(encoded)["schema"] == x102.SCHEMA


def test_no_solver_or_remote_claim(report: dict) -> None:
    summary = report["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["C_T"] is None
    assert summary["stationary"] == "not_applicable_no_solver_run"


def test_limitations_are_explicit(report: dict) -> None:
    text = "\n".join(report["limitations"])
    assert "not physical accuracy" in text
    assert "No solver step" in text
    assert "external review remains required" in text
