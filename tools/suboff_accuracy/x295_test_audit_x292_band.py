#!/usr/bin/env python3
"""Tests for the X295 audit of the X292 SP1 RANS reference band.

The tests assert invariants of the recomputation and of the audit verdicts; they
do not merely execute the audited tool.  Nothing is written into the repository.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x295_audit_x292_band as audit_mod  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = json.loads((ROOT / audit_mod.TARGET_JSON).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def mine() -> dict:
    return audit_mod.build_mine(ROOT)


@pytest.fixture(scope="module")
def full_audit() -> dict:
    return audit_mod.build_audit(ROOT, with_mutations=True)


def test_ittc1957_matches_repo_helper() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from tensorlbm.suboff_reference_data import compute_ittc1957_cf

    for re_value in (1.0e5, 1.1647265e7, 1.3218057e7, 1.0e9):
        assert audit_mod.ittc1957_cf(re_value) == pytest.approx(
            float(compute_ittc1957_cf(re_value)), rel=1e-12)


def test_anchor_matches_committed(mine: dict) -> None:
    a = mine["experimental_anchor"]
    c = COMMITTED["experimental_anchor"]
    for key in ("speed_m_s", "rho_kg_m3", "nu_m2_s", "length_m", "S_case_m2",
                "S_analytic_m2", "resistance_n", "dynamic_pressure_pa",
                "C_T_ref_case", "C_T_ref_analytic", "Re_anchor", "Re_from_conventions",
                "C_F_ittc1957_at_anchor", "one_plus_k_case_basis",
                "one_plus_k_analytic_basis", "reference_basis_shift_pct"):
        assert audit_mod.rel_diff(a[key], c[key]) <= 1e-12, key


def test_all_records_match_committed(mine: dict) -> None:
    assert len(mine["rans_records"]) == len(COMMITTED["rans_records"]) == 8
    for rec, com in zip(mine["rans_records"], COMMITTED["rans_records"]):
        assert rec["record_id"] == com["record_id"]
        for key in ("Cd_frontal", "pressure_Cd_frontal", "viscous_Cd_frontal",
                    "dynamic_pressure_pa", "frontal_area_m2", "F_N",
                    "C_T_wetted_SP0", "C_T_case_basis", "C_T_pressure_wetted_SP0",
                    "C_T_viscous_wetted_SP0", "viscous_share",
                    "relative_deviation_from_F_ref_pct"):
            assert audit_mod.rel_diff(rec[key], com[key]) <= 1e-12, (rec["record_id"], key)


def test_ct_definition_is_force_over_dynamic_pressure_times_area(mine: dict) -> None:
    anchor = mine["experimental_anchor"]
    for rec in mine["rans_records"]:
        expected = rec["F_N"] / (rec["dynamic_pressure_pa"] * anchor["S_analytic_m2"])
        assert audit_mod.rel_diff(expected, rec["C_T_wetted_SP0"]) <= 1e-14
        # the source prints the coefficients with nine decimals, so the closure
        # is only required within the printed-digit budget of the source table
        closure_cd = abs((rec["pressure_Cd_frontal"] + rec["viscous_Cd_frontal"])
                         - rec["Cd_frontal"])
        assert closure_cd <= 3e-9
        assert rec["decomposition_residual_abs"] == pytest.approx(closure_cd, abs=1e-18)


def test_spread_convention_is_over_minimum(mine: dict) -> None:
    band = mine["rans_band"]["all"]
    assert band["spread_pct"] == pytest.approx(100.0 * (band["C_T_max"] / band["C_T_min"] - 1.0),
                                               rel=1e-14)
    assert audit_mod.rel_diff(
        band["spread_pct"], COMMITTED["rans_band"]["all"]["spread_pct"]) <= 1e-12
    # the alternative conventions give a different number, which is why the
    # convention has to be stated in the artifact
    assert band["spread_pct_over_mean"] < band["spread_pct"]


def test_transfer_factor_is_ittc_ratio(mine: dict) -> None:
    tr = mine["re_transfer"]
    for row in tr["records"]:
        expected = (audit_mod.ittc1957_cf(tr["Re_anchor"])
                    / audit_mod.ittc1957_cf(row["Re_L"]))
        assert audit_mod.rel_diff(expected, row["transfer_factor"]) <= 1e-14
        assert row["transfer_factor"] > 1.0  # record Re is above the anchor Re
        model_a = row["C_T_model_A_viscous_scaled"]
        model_b = row["C_T_model_B_total_scaled"]
        assert model_a > row["C_T_raw"] and model_b > model_a


def test_classification_rule_replication(mine: dict) -> None:
    assert mine["sp1_classification"] == COMMITTED["sp1_classification"]
    assert mine["sp1_classification"]["class"] == "diagnostic_only"
    assert mine["sp1_classification"]["acceptance_use"] == "prohibited"


def test_acceptance_windows_match_committed(mine: dict) -> None:
    for basis in ("case_WSA", "analytic_wetted_area"):
        for label in ("strict_3pct", "gate_5pct", "hard_gate_15pct"):
            mine_w = mine["acceptance_windows"][basis][label]
            com_w = COMMITTED["acceptance_windows"][basis][label]
            for key in ("lower", "upper", "n_raw_records_inside", "n_records"):
                assert mine_w[key] == com_w[key], (basis, label, key)
    tr = mine["acceptance_windows"]["transferred_analytic_basis"]
    com_tr = COMMITTED["acceptance_windows"]["transferred_analytic_basis"]
    assert tr["n_model_A_inside"] == com_tr["n_model_A_inside"]
    assert tr["n_model_B_inside"] == com_tr["n_model_B_inside"]


def test_recomputation_has_no_material_difference(full_audit: dict) -> None:
    rec = full_audit["recomputation"]
    assert rec["n_over_tolerance"] == 0
    assert rec["n_compared"] > 400
    assert rec["max_rel_diff"] <= 1e-12


def test_inputs_are_bound_by_hash(full_audit: dict) -> None:
    ib = full_audit["input_binding"]
    assert ib["n_match"] == ib["n_inputs"] == 6


def test_artifact_regenerates_byte_identically(full_audit: dict) -> None:
    rep = full_audit["reproducibility"]
    assert rep["check_mode"]["rc"] == 0
    assert rep["isolated_write"]["rc"] == 0
    assert rep["json_byte_identical"] is True
    assert rep["md_byte_identical"] is True


def test_excerpt_transcription_is_faithful(full_audit: dict) -> None:
    ef = full_audit["excerpt_faithfulness"]
    assert ef["n_records"] == 8
    assert ef["n_rows_found"] == 8


def test_predeclared_mutations_are_caught(full_audit: dict) -> None:
    mut = full_audit["mutations"]
    assert mut["n_predeclared"] == 6
    assert mut["n_predeclared_caught"] == 6
    for row in mut["rows"]:
        if row["predeclared"]:
            assert row["caught_fail_closed"] is True, row["mutation"]
            assert row["output_changed_vs_committed"] is False


def test_consistent_retranscription_is_silent(full_audit: dict) -> None:
    rows = [r for r in full_audit["mutations"]["rows"]
            if r["mutation"] == "M7_consistent_retranscription"]
    assert len(rows) == 1
    row = rows[0]
    assert row["caught_fail_closed"] is False
    assert row["output_changed_vs_committed"] is True
    # the injected one-digit error is visible in the regenerated artifact but is
    # not rejected, and it does not change the classification
    probe = row["output_probe"]
    assert probe["rans_records[0].C_T_wetted_SP0"]["mutated"] != \
        probe["rans_records[0].C_T_wetted_SP0"]["committed"]
    assert probe["sp1_classification.class"]["mutated"] == \
        probe["sp1_classification.class"]["committed"]


def test_classification_is_robust_to_variants(full_audit: dict) -> None:
    sens = full_audit["sensitivity"]
    assert sens["class_flips"] == []
    assert len(sens["variants"]) >= 6
    for v in sens["variants"]:
        assert v["class"] == "diagnostic_only"
        assert v["acceptance_use"] == "prohibited"


def test_definition_findings_are_derived_from_evidence(full_audit: dict) -> None:
    d = full_audit["definitions"]
    assert d["spread_definition"]["documented_in_json"] is False
    assert d["spread_definition"]["documented_in_md"] is False
    assert d["spread_definition"]["matching_definition"] == "over_min"
    assert d["reason3_threshold"]["documented"] is False
    assert d["alternative_class_documented"] is False
    assert d["sp1_components"]["n_with_basis_field"] == 0
    assert d["upstream_re_statement_recorded"] is False
    assert d["re_self_verification"]["n_unverified"] == 4


def test_findings_are_complete_and_ordered(full_audit: dict) -> None:
    ids = [f["id"] for f in full_audit["findings"]]
    assert ids == sorted(ids, key=lambda x: int(x[1:]))
    assert {"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11"} == set(ids)
    severities = {f["severity"] for f in full_audit["findings"]}
    assert severities <= {"high", "medium", "low", "info"}
    for f in full_audit["findings"]:
        assert f["statement"] and f["impact"] and f["evidence"]


def test_audit_json_matches_the_committed_artifact() -> None:
    path = ROOT / "docs/suboff_accuracy/X295_x292_band_audit.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["schema"] == audit_mod.SCHEMA
    assert stored["recomputation"]["n_over_tolerance"] == 0
    assert stored["mutations"]["n_predeclared_caught"] == 6
