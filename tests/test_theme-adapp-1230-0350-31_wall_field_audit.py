"""Contract and adversarial-regression tests for the wall-field AD audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "tools/theme-adapp-1230-0350-31_wall_field_audit.py"
SPEC = importlib.util.spec_from_file_location("wall_field_audit", AUDIT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive guard
    raise ImportError("cannot load the wall-field audit")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def result() -> dict:
    return audit.run_audit(ROOT / "docs/theme_adapp_1229_2117_11/results.json")


def test_schema_and_reviewed_source_identity(result: dict) -> None:
    assert result["schema"] == audit.SCHEMA
    assert result["reviewed_commit"] != "unknown"
    assert set(result["source_sha256"]) == {
        "src/tensorlbm/theme_adapp_1229_2117_11_wall_field_ad.py",
        "tools/theme_adapp_1229_2117_11_wall_field_probe.py",
        "docs/theme_adapp_1229_2117_11/results.json",
    }
    assert all(len(value) == 64 for value in result["source_sha256"].values())


def test_archived_six_case_probe_is_reproduced_exactly(result: dict) -> None:
    assert result["archived_reproduction"]["exact"] is True
    assert result["archived_reproduction"]["fresh_summary"] == result["archived_reproduction"]["archived_summary"]
    assert result["archived_reproduction"]["archived_summary"]["forward_cases"] == 6


def test_dynamic_grid_has_predeclared_cross_product(result: dict) -> None:
    grid = result["dynamic_grid"]
    assert grid["seed"] == audit.DYNAMIC_SEED
    assert grid["points_per_law"] == 64
    assert [row["law"] for row in grid["rows"]] == list(audit.LAWS)
    assert all(row["points"] == 64 for row in grid["rows"])


def test_dynamic_raw_inputs_and_point_errors_are_archived(result: dict) -> None:
    grid = result["dynamic_grid"]
    assert set(grid["case"]) == set(audit.PARAMETERS)
    assert all(len(values) == 64 for values in grid["case"].values())
    for row in grid["rows"]:
        assert len(row["forward_relative_errors"]) == 64
        assert len(row["fp64"]["points"]) == 64 * len(audit.PARAMETERS)
        assert len(row["fp32"]["points"]) == 64 * len(audit.PARAMETERS)


def test_dynamic_forward_matches_independent_scalar_bisection(result: dict) -> None:
    grid = result["dynamic_grid"]
    assert grid["summary"]["forward_max_rel_error"] <= audit.THRESHOLDS["forward_max_rel_error"]
    assert all(
        row["forward_max_rel_error"] <= audit.THRESHOLDS["forward_max_rel_error"]
        for row in grid["rows"]
    )


def test_fp64_ad_matches_independent_fd(result: dict) -> None:
    grid = result["dynamic_grid"]
    assert grid["summary"]["fp64_max_rel_error"] <= audit.THRESHOLDS["fp64_ad_fd_max_rel_error"]
    assert grid["summary"]["fp64_judged"] == 849
    assert grid["summary"]["failure_count"] == 0


def test_fp32_ad_matches_fp64_reference_at_rounded_inputs(result: dict) -> None:
    grid = result["dynamic_grid"]
    assert grid["summary"]["fp32_max_rel_error"] <= audit.THRESHOLDS["fp32_ad_fp64_fd_max_rel_error"]
    assert grid["summary"]["fp32_judged"] == 849


def test_low_sensitivity_values_are_reported_not_silently_dropped(result: dict) -> None:
    for row in result["dynamic_grid"]["rows"]:
        assert row["fp64"]["low_sensitivity"] > 0
        assert row["fp32"]["low_sensitivity"] > 0
        assert row["fp64"]["max_low_sensitivity_absolute_error"] <= audit.LOW_SENSITIVITY_ATOL
        assert row["fp32"]["max_low_sensitivity_absolute_error"] <= audit.LOW_SENSITIVITY_ATOL


def test_extended_precision_fallback_refines_six_fp64_entries(result: dict) -> None:
    refinements = [
        row["fp64"]["extended_precision_refinement"]["count"]
        for row in result["dynamic_grid"]["rows"]
    ]
    assert refinements == [0, 5, 1]
    assert result["dynamic_grid"]["longdouble_eps"] < 2.220446049250313e-16


def test_legacy_check_false_accepts_failing_summary(result: dict) -> None:
    legacy = result["legacy_gate"]
    assert legacy["legacy_exit_code"] == 0
    assert legacy["legacy_false_accept"] is True
    assert legacy["strict_gate_errors"] == ["summary pass"]


def test_strict_gate_accepts_legitimate_archived_evidence(result: dict) -> None:
    assert result["strict_gate"]["legitimate_errors"] == []
    assert result["strict_gate"]["total"] == 24
    assert result["strict_gate"]["rejected"] == 24


@pytest.mark.parametrize("name,mutate", audit.MUTATIONS, ids=[item[0] for item in audit.MUTATIONS])
def test_strict_gate_rejects_each_predeclared_mutation(name, mutate) -> None:
    archived = json.loads((ROOT / "docs/theme_adapp_1229_2117_11/results.json").read_text(encoding="utf-8"))
    payload = copy.deepcopy(archived)
    mutate(payload)
    errors = audit.validate_evidence(payload)
    assert name
    assert errors


def test_mutation_rows_bind_names_to_rejections(result: dict) -> None:
    assert [row["name"] for row in result["mutations"]] == [name for name, _ in audit.MUTATIONS]
    assert all(row["rejected"] and row["errors"] for row in result["mutations"])


def test_serialization_is_deterministic_and_finite(result: dict) -> None:
    payload = audit.serialize(result)
    assert payload == audit.serialize(json.loads(payload))
    assert payload.endswith("\n")
    assert "NaN" not in payload
    assert "Infinity" not in payload


def test_markdown_contains_key_numbers_and_disposition(result: dict) -> None:
    text = audit.render_markdown(result)
    summary = result["dynamic_grid"]["summary"]
    assert f"{summary['forward_max_rel_error']:.3e}" in text
    assert f"{summary['fp64_max_rel_error']:.3e}" in text
    assert f"{summary['fp32_max_rel_error']:.3e}" in text
    assert "mutations rejected=24/24" in text
    assert "Disposition: request changes" in text


def test_cli_check_accepts_fresh_serialized_evidence(result: dict, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(audit, "run_audit", lambda _: result)
    path = tmp_path / "results.json"
    path.write_text(audit.serialize(result), encoding="utf-8")
    assert audit.main(["--check", "--output", str(path)]) == 0


def test_cli_check_rejects_mutated_stored_evidence(result: dict, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(audit, "run_audit", lambda _: result)
    payload = copy.deepcopy(result)
    payload["strict_gate"]["rejected"] = 23
    path = tmp_path / "results.json"
    path.write_text(audit.serialize(payload), encoding="utf-8")
    assert audit.main(["--check", "--output", str(path)]) == 1


def test_cli_check_rejects_dynamic_failure_even_when_text_matches(result: dict, tmp_path: Path, monkeypatch) -> None:
    failed = copy.deepcopy(result)
    failed["dynamic_grid"]["summary"]["failure_count"] = 1
    monkeypatch.setattr(audit, "run_audit", lambda _: failed)
    path = tmp_path / "results.json"
    path.write_text(audit.serialize(failed), encoding="utf-8")
    assert audit.main(["--check", "--output", str(path)]) == 1


def test_scalar_reference_zero_velocity_is_exact() -> None:
    assert audit.scalar_solve(0.0, 1.0, 1.0e-3, 1.0e-4, 0.41, 5.2, "log") == 0.0


def test_dynamic_case_avoids_floor_kink_and_covers_both_activities() -> None:
    case = audit.make_dynamic_case()
    ratio = case["nu"] / case["nu_floor"]
    assert bool(((ratio < 0.02) | (ratio > 50.0)).all())
    assert int((case["nu_floor"] > case["nu"]).sum()) == 32
    assert int((case["nu_floor"] < case["nu"]).sum()) == 32


def test_invalid_input_name_contract_is_exact() -> None:
    assert len(audit.INVALID_NAMES) == 24
    assert "floor_kink" in audit.INVALID_NAMES
    assert "spalding_out_of_range" in audit.INVALID_NAMES


def test_findings_are_severity_ranked_and_scope_bound(result: dict) -> None:
    assert [item["severity"] for item in result["findings"]] == ["high", "medium"]
    assert result["findings"][0]["scope"] == "evidence admission"
    assert result["disposition"] == "request_changes"
    assert "production WMLES integration" in result["checks_not_run"]
