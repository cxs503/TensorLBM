from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x258_sp1_budget", ROOT / "tools" / "suboff_accuracy" / "x258_sp1_budget.py"
)
assert SPEC is not None and SPEC.loader is not None
x258 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x258)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x258.build_payload()


def test_all_twelve_numeric_checks_pass(payload: dict) -> None:
    assert payload["numeric_summary"]["n_checks"] == 12
    assert payload["numeric_summary"]["n_pass"] == 12
    assert payload["numeric_summary"]["all_pass"] is True
    assert payload["numeric_summary"]["max_relative_difference"] <= 1.0e-12


def test_primary_anchor_errors_are_recomputed(payload: dict) -> None:
    rows = payload["primary_anchors"]
    assert [row["run_id"] for row in rows] == ["S0-A1", "S0-A3", "S0-A5"]
    assert [row["pass_5pct"] for row in rows] == [False, False, False]
    assert [row["pass_3pct"] for row in rows] == [False, False, False]
    assert rows[0]["rel_err_pct"] == pytest.approx(2700.3842804574915, rel=1.0e-12)
    assert rows[1]["rel_err_pct"] == pytest.approx(2762.0544850628708, rel=1.0e-12)
    assert rows[2]["rel_err_pct"] == pytest.approx(2214.6449031951274, rel=1.0e-12)


def test_all_four_benchmark_runs_are_structurally_nonstationary(payload: dict) -> None:
    rows = payload["stationarity"]
    assert len(rows) == 4
    assert all(row["stationary"] is False for row in rows)
    assert all(row["warmup_ftt"] < 2.0 for row in rows)
    assert all(row["n_complete_ftt_blocks"] == 0 for row in rows)
    assert all(row["ci95_pct_ftt_blocks"] is None for row in rows)
    assert all("warmup_lt_2_ftt" in row["reasons"] for row in rows)


def test_error_budget_has_no_additive_terms(payload: dict) -> None:
    assert len(payload["error_budget"]) == 9
    assert all(row["additive_eligible"] is False for row in payload["error_budget"])
    assert payload["budget_summary"]["additive_eligible"] == 0
    assert payload["budget_summary"]["rss_inputs_pct"] == []
    assert payload["budget_summary"]["physical_total_error_bound_pct"] is None
    assert payload["budget_summary"]["naive_sum_or_rss_permitted"] is False


def test_error_budget_classification_counts(payload: dict) -> None:
    assert payload["budget_summary"]["classification_counts"] == {
        "unknown": 3,
        "diagnostic_only": 5,
        "excluded": 1,
    }


def test_unknown_terms_have_no_fabricated_bound(payload: dict) -> None:
    unknown = [row for row in payload["error_budget"] if row["classification"] == "unknown"]
    assert len(unknown) == 3
    assert all(row["quantified_effect_pct"] is None for row in unknown)


def test_pi_dl_normalization_is_recomputed(payload: dict) -> None:
    row = next(row for row in payload["numeric_checks"] if row["id"] == "C08")
    assert row["recomputed"]["piDL_area_excess_pct"] == pytest.approx(16.09279455838031, rel=1.0e-12)
    assert row["recomputed"]["piDL_ct_drop_pct"] == pytest.approx(13.862009799658692, rel=1.0e-12)


def test_reference_basis_shift_is_small_but_nonzero(payload: dict) -> None:
    row = next(row for row in payload["numeric_checks"] if row["id"] == "C09")
    assert row["recomputed"]["reference_basis_shift_pct"] == pytest.approx(0.10757335482185493, rel=1.0e-12)
    assert row["recomputed"]["C_T_ref_analytic"] == pytest.approx(0.0031454462966292417, rel=1.0e-12)


def test_v9_extension_reverses_apparent_agreement(payload: dict) -> None:
    row = next(row for row in payload["numeric_checks"] if row["id"] == "C10")
    assert row["recomputed"]["err_16k_pct"] == pytest.approx(-0.8319787273990298, rel=1.0e-12)
    assert row["recomputed"]["err_32k_pct"] == pytest.approx(-13.453782403175406, rel=1.0e-12)
    assert row["recomputed"]["mean_shift_pct"] == pytest.approx(-12.72769539394213, rel=1.0e-12)


def test_wall_exchange_components_have_opposite_signs(payload: dict) -> None:
    row = next(row for row in payload["numeric_checks"] if row["id"] == "C11")
    effects = row["recomputed"]
    assert effects["total_resistance_pct"] < 0.0
    assert effects["pressure_resistance_pct"] > 0.0
    assert effects["wall_shear_resistance_pct"] < 0.0


def test_domain_changes_are_negative_diagnostics(payload: dict) -> None:
    source = next(row for row in payload["error_budget"] if row["lane"] == "H4")
    assert source["supplemental"]["signed_changes_pct"][0] < 0.0
    assert source["supplemental"]["signed_changes_pct"][1] < 0.0
    assert source["classification"] == "diagnostic_only"


def test_reference_is_explicitly_grade_c(payload: dict) -> None:
    reference = payload["reference_qualification"]
    assert reference["grade"] == "C"
    assert reference["primary_experiment_verified"] is False
    assert reference["frozen_gate_reference"] == 0.003142


def test_source_hashes_match_files(payload: dict) -> None:
    for rel, expected in payload["source_hashes"].items():
        assert x258.sha256_file(ROOT / rel) == expected


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x258.load_json(path)


def test_strict_json_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x258.load_json(path)


def test_strict_json_rejects_overflow_to_infinity(tmp_path: Path) -> None:
    path = tmp_path / "overflow.json"
    path.write_text('{"a": 1e999}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON number"):
        x258.load_json(path)


def test_missing_source_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(x258, "SOURCE_PATHS", x258.SOURCE_PATHS + ("docs/suboff_accuracy/does-not-exist.json",))
    with pytest.raises(FileNotFoundError, match="missing required evidence"):
        x258.build_payload()


def test_relative_difference_handles_zero_and_sign() -> None:
    assert x258.relative_difference(0.0, -0.0) == 0.0
    assert x258.relative_difference(1.0, -1.0) == 2.0
    assert x258.relative_difference(2.0, 1.0) == pytest.approx(0.5)


def test_source_entry_requires_all_four_admissibility_conditions() -> None:
    base = dict(
        source="synthetic",
        lane="test",
        classification="diagnostic_only",
        effect_pct=1.0,
        evidence=[],
        reasons=[],
        same_configuration=True,
        same_reference=True,
        stationary=True,
        separable=True,
    )
    assert x258._source_entry(**base)["additive_eligible"] is True
    for key in ("same_configuration", "same_reference", "stationary", "separable"):
        changed = dict(base)
        changed[key] = False
        assert x258._source_entry(**changed)["additive_eligible"] is False


def test_check_rejects_tampered_payload(payload: dict, tmp_path: Path) -> None:
    tampered = copy.deepcopy(payload)
    tampered["numeric_checks"][0]["recomputed"]["C_T_ref"] += 1.0e-6
    out = tmp_path / "X258.json"
    md = tmp_path / "X258.md"
    out.write_text(json.dumps(tampered), encoding="utf-8")
    md.write_text(x258.render_markdown(payload), encoding="utf-8")
    with pytest.raises(AssertionError, match="does not match recomputation"):
        x258.check_outputs(payload, out, md)


def test_markdown_does_not_self_approve(payload: dict) -> None:
    text = x258.render_markdown(payload)
    assert "验证通过" not in text
    assert "待独立复核" in text
    assert "物理总误差界保持 `null`" in text
    assert "12/12" in text


def test_largest_diagnostic_is_not_reported_as_total_bound(payload: dict) -> None:
    summary = payload["budget_summary"]
    assert summary["largest_documented_diagnostic_component_pct"] == pytest.approx(35.66860694738973, rel=1.0e-12)
    assert summary["physical_total_error_bound_pct"] is None
    assert summary["diagnostic_values_are_additive"] is False


def test_blocking_summary_is_fail_closed(payload: dict) -> None:
    summary = payload["blocking_summary"]
    assert summary["primary_anchors"] == 3
    assert summary["primary_pass_5pct"] == 0
    assert summary["primary_pass_3pct"] == 0
    assert summary["benchmark_runs"] == 4
    assert summary["benchmark_stationary"] == 0
    assert summary["engineering_ready"] is False
