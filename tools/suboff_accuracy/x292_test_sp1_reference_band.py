#!/usr/bin/env python3
"""Contract and invariant tests for the X292 SP1 reference-band entry.

The tests assert invariants and fail-closed behaviour, not mere execution:

* the committed entry is reproduced bit-for-bit by a fresh build;
* the independent recomputation of all eight RANS records agrees with the
  audited band within 1e-12 (the acceptance criterion of this lane);
* the anchor, the ITTC-1957 friction coefficient and both Re-transfer models
  are re-derived here from the in-repo sources;
* the classification rule is fail-closed on synthetic inputs;
* pre-declared source mutations are rejected by the contracts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))

import x292_sp1_reference_band as x292  # noqa: E402

ENTRY_PATH = ROOT / "docs" / "suboff_accuracy" / "X292_sp1_reference_band.json"
SOURCE_PATH = ROOT / "docs" / "suboff_accuracy" / "X181_of12_band_source.json"


@pytest.fixture(scope="module")
def entry():
    return x292.build(ROOT)


@pytest.fixture(scope="module")
def committed():
    return json.loads(ENTRY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def source():
    return json.loads(SOURCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def anchor(entry):
    return entry["experimental_anchor"]


def test_committed_entry_is_reproduced(entry, committed):
    worst, problems = x292.compare_entries(entry, committed)
    assert problems == []
    assert worst <= x292.REL_TOL


def test_build_is_deterministic():
    a = x292.build(ROOT)
    b = x292.build(ROOT)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_check_mode_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "suboff_accuracy" / "x292_sp1_reference_band.py"),
         "--root", str(ROOT), "--check"],
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["n_problems"] == 0


def test_eight_records_in_two_groups(entry, source):
    records = entry["rans_records"]
    assert len(records) == 8
    assert sum(1 for r in records if r["group"] == "openfoam12") == 4
    assert sum(1 for r in records if r["group"] == "standalone") == 4
    assert {r["record_id"] for r in records} == {r["record_id"] for r in source["records"]}


def test_independent_recomputation_matches_audited_band(entry):
    cross = entry["x181_crosscheck"]
    assert cross["max_rel_diff_C_T"] <= 1e-12
    assert cross["max_rel_diff_deviation_pct"] <= 1e-12
    for rid, diff in cross["per_record_rel_diff_C_T"].items():
        assert diff <= 1e-12, rid


def test_source_excerpt_hashes_recomputed(source):
    for rec in source["records"]:
        digest = hashlib.sha256(rec["source_excerpt"].encode("utf-8")).hexdigest()
        assert digest == rec["source_excerpt_sha256"], rec["record_id"]


def test_raw_cells_reparse_to_typed_values(source):
    for rec in source["records"]:
        for key, expected in rec["values"].items():
            got = x292.parse_cell(rec["raw"][key], key)
            if key in x292._INT_KEYS:
                assert int(got) == int(expected)
            else:
                assert x292.rel_diff(float(got), float(expected)) <= 1e-12


def test_decomposition_residual_within_printed_digit_budget(entry):
    for rec in entry["rans_records"]:
        assert rec["decomposition_residual_abs"] <= rec["decomposition_allowed_abs"]
        assert rec["decomposition_printed_digit_budget_abs"] > 0.0
        assert rec["decomposition_allowed_abs"] >= rec["decomposition_printed_digit_budget_abs"]


def test_anchor_recomputed_from_table14(entry, anchor):
    case = json.loads((ROOT / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text(encoding="utf-8"))
    conv = case["reference_recomputation_paths"]["conventions"]
    point = x292.table14_bare_hull_point(ROOT, case["anchors"][0]["speed_kn"])
    speed = float(point.speed_knots) * float(conv["kn_to_ms"])
    q = 0.5 * float(conv["rho_kg_m3"]) * speed ** 2
    ct_case = float(point.resistance_n) / (q * float(conv["WSA_m2"]))
    ct_analytic = float(point.resistance_n) / (q * anchor["S_analytic_m2"])
    assert x292.rel_diff(ct_case, anchor["C_T_ref_case"]) <= 1e-12
    assert x292.rel_diff(ct_analytic, anchor["C_T_ref_analytic"]) <= 1e-12
    assert anchor["C_T_ref_analytic"] > anchor["C_T_ref_case"] > 0.0


def test_anchor_matches_recorded_references(entry, anchor):
    results = json.loads((ROOT / "benchmarks/LBM-SUBOFF-BENCH/results.json").read_text(encoding="utf-8"))
    row = results["solver_runs"][0]
    assert x292.rel_diff(anchor["C_T_ref_case"], row["CT_ref_S0"]) <= 1e-12
    assert x292.rel_diff(anchor["resistance_n"], row["RT_ref_N"]) <= 1e-12
    for name, value in anchor["cross_checks"].items():
        assert value <= 1e-12, name


def test_ittc_cf_matches_recorded_value(entry, anchor):
    results = json.loads((ROOT / "benchmarks/LBM-SUBOFF-BENCH/results.json").read_text(encoding="utf-8"))
    row = results["solver_runs"][0]
    cf = x292.ittc_cf(ROOT, row["Re_anchor"])
    assert x292.rel_diff(cf, row["CF_ITTC57_at_anchor"]) <= 1e-12
    assert x292.rel_diff(cf, anchor["C_F_ittc1957_at_anchor"]) <= 1e-12


def test_transfer_factor_is_the_cf_ratio(entry, anchor):
    tr = entry["re_transfer"]
    ratio = x292.ittc_cf(ROOT, anchor["Re_anchor"]) / x292.ittc_cf(ROOT, tr["records"][0]["Re_L"])
    assert x292.rel_diff(ratio, tr["transfer_factor"]) <= 1e-12
    assert tr["transfer_factor"] > 1.0
    assert x292.rel_diff(100.0 * (ratio - 1.0), tr["transfer_pct"]) <= 1e-12


def test_transfer_models_are_recomputed(entry):
    tr = entry["re_transfer"]
    by_id = {r["record_id"]: r for r in entry["rans_records"]}
    for item in tr["records"]:
        rec = by_id[item["record_id"]]
        factor = item["transfer_factor"]
        model_a = rec["C_T_pressure_wetted_SP0"] + rec["C_T_viscous_wetted_SP0"] * factor
        model_b = rec["C_T_wetted_SP0"] * factor
        assert x292.rel_diff(model_a, item["C_T_model_A_viscous_scaled"]) <= 1e-12
        assert x292.rel_diff(model_b, item["C_T_model_B_total_scaled"]) <= 1e-12
        assert item["model_spread_pct"] > 0.0


def test_transfer_factor_is_uniform_across_records(entry):
    factors = [r["transfer_factor"] for r in entry["re_transfer"]["records"]]
    assert max(factors) - min(factors) <= 1e-9


def test_band_statistics_are_consistent(entry):
    for name in ("openfoam12", "standalone", "all"):
        band = entry["rans_band"][name]
        vals = [r["C_T_wetted_SP0"] for r in entry["rans_records"]
                if name == "all" or r["group"] == name]
        assert band["n_records"] == len(vals)
        assert x292.rel_diff(band["C_T_min"], min(vals)) <= 1e-12
        assert x292.rel_diff(band["C_T_max"], max(vals)) <= 1e-12
        assert x292.rel_diff(band["spread_pct"], 100.0 * (max(vals) / min(vals) - 1.0)) <= 1e-12


def test_windows_are_symmetric_around_the_reference(entry):
    for basis, block in entry["acceptance_windows"].items():
        if basis == "transferred_analytic_basis":
            continue
        ref = block["C_T_ref"]
        for label, pct in (("strict_3pct", 3.0), ("gate_5pct", 5.0), ("hard_gate_15pct", 15.0)):
            w = block[label]
            assert x292.rel_diff(w["lower"], ref * (1.0 - pct / 100.0)) <= 1e-12
            assert x292.rel_diff(w["upper"], ref * (1.0 + pct / 100.0)) <= 1e-12
            assert 0 <= w["n_raw_records_inside"] <= w["n_records"]


def test_classification_rule_is_fail_closed(entry):
    cls = x292.classify_reference(re_matches=True, spread_pct=0.5, transfer_pct=0.1,
                                  g2_threshold_pct=1.0, strict_pct=3.0)
    assert cls["class"] == "reference_path_candidate"
    assert cls["acceptance_use"] == "requires_independent_review"
    for kwargs in (
        {"re_matches": False, "spread_pct": 0.5, "transfer_pct": 0.1},
        {"re_matches": True, "spread_pct": 1.5, "transfer_pct": 0.1},
        {"re_matches": True, "spread_pct": 0.5, "transfer_pct": 2.0},
    ):
        out = x292.classify_reference(g2_threshold_pct=1.0, strict_pct=3.0, **kwargs)
        assert out["class"] == "diagnostic_only"
        assert out["acceptance_use"] == "prohibited"
        assert out["reasons"]
    assert entry["sp1_classification"]["class"] == "diagnostic_only"
    assert entry["sp1_classification"]["acceptance_use"] == "prohibited"
    assert len(entry["sp1_classification"]["reasons"]) == 3


def test_no_verdict_and_no_banned_claim(entry):
    assert entry["scope"]["verdict"] is None
    assert entry["scope"]["solver_steps"] == 0
    assert entry["scope"]["remote_jobs"] == 0
    text = json.dumps(entry, ensure_ascii=False)
    for banned in ("验证通过", "validated", "PASS"):
        assert banned not in text


def test_prereg_flags_are_data_derived(entry):
    checks = {c["id"]: c for c in entry["prereg_check"]}
    assert set(checks) == {
        "P1_total_scaling_factor", "P2_viscous_scaling_factor", "P3_model_spread_pct",
        "P4_transferred_of12_vs_anchor_pct", "P5_sign_flip", "P6_band_spreads_pct",
        "P7_recomputation_rel_diff",
    }
    assert checks["P1_total_scaling_factor"]["holds"] == (
        1.019 <= checks["P1_total_scaling_factor"]["observed"] <= 1.024)
    assert checks["P6_band_spreads_pct"]["holds"] == (
        0.4 <= checks["P6_band_spreads_pct"]["observed"]["openfoam12"] <= 1.0
        and 2.4 <= checks["P6_band_spreads_pct"]["observed"]["all"] <= 3.4)
    assert checks["P7_recomputation_rel_diff"]["holds"] == (
        checks["P7_recomputation_rel_diff"]["observed"] <= 1e-12)
    assert checks["P4_transferred_of12_vs_anchor_pct"]["holds"] is False
    assert checks["P5_sign_flip"]["holds"] is False


def test_disagreement_components_are_not_summed(entry):
    block = entry["reference_disagreement"]
    for key in block:
        assert "total" not in key.lower()
        assert "rss" not in key.lower()
    assert x292.rel_diff(block["spread_all_over_strict_gate"],
                         block["spread_all_records_pct"] / block["strict_gate_pct"]) <= 1e-12


def _mutated(source):
    return copy.deepcopy(source)


def test_mutation_raw_cell_vs_typed_value(source, anchor):
    bad = _mutated(source)
    bad["records"][0]["raw"]["Cd"] = "0.091811497"
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_excerpt_hash(source, anchor):
    bad = _mutated(source)
    bad["records"][0]["source_excerpt"] += " "
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_missing_reynolds(source, anchor):
    bad = _mutated(source)
    del bad["records"][0]["operating_conditions"]["Re_L"]
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_broken_decomposition(source, anchor):
    bad = _mutated(source)
    rec = bad["records"][0]
    rec["raw"]["viscous_Cd"] = "0.077931983"
    rec["values"]["viscous_Cd"] = 0.077931983
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_printed_digit_perturbation_is_tolerated(source, anchor):
    """A one-last-digit perturbation stays inside the printed-digit budget."""
    bad = _mutated(source)
    rec = bad["records"][0]
    rec["raw"]["viscous_Cd"] = "0.077921984"
    rec["values"]["viscous_Cd"] = 0.077921984
    out = x292.build_records(ROOT, bad, anchor)
    assert out[0]["decomposition_residual_abs"] <= out[0]["decomposition_allowed_abs"]
    assert out[0]["decomposition_residual_abs"] > 0.0


def test_mutation_area_definition(source, anchor):
    bad = _mutated(source)
    bad["records"][0]["operating_conditions"]["Cd_area_definition"] = "pi*D^2/2"
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_deviation_column(source, anchor):
    bad = _mutated(source)
    rec = bad["records"][0]
    rec["raw"]["reported_reference_deviation_pct"] = "1.426%"
    rec["values"]["reported_reference_deviation_pct"] = 1.426
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_force_roundtrip(source, anchor):
    bad = _mutated(source)
    rec = bad["records"][0]
    rec["raw"]["F_N"] = "86.9"
    rec["values"]["F_N"] = 86.9
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_non_finite_cell(source, anchor):
    bad = _mutated(source)
    rec = bad["records"][0]
    rec["raw"]["Cd"] = "nan"
    rec["values"]["Cd"] = float("nan")
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_empty_records(source, anchor):
    bad = _mutated(source)
    bad["records"] = []
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_mutation_missing_provenance_field(source, anchor):
    bad = _mutated(source)
    del bad["records"][0]["source_commit"]
    with pytest.raises(x292.ContractError):
        x292.build_records(ROOT, bad, anchor)


def test_entry_validation_rejects_a_verdict(entry):
    bad = copy.deepcopy(entry)
    bad["scope"]["verdict"] = "pass"
    with pytest.raises(x292.ContractError):
        x292.validate_entry(bad)
    bad2 = copy.deepcopy(entry)
    bad2["sp1_classification"]["acceptance_use"] = "approved"
    with pytest.raises(x292.ContractError):
        x292.validate_entry(bad2)
