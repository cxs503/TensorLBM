"""X144 counterexample tests for the X52 reference-defect repair proposal.

Run:  PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x144_test_x52_reference_fix.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools" / "suboff_accuracy"))

from x144_x52_reference_fix import (  # noqa: E402
    AFF8_DEFAULT_CT_REFERENCE,
    apply_minimal_diff_to_source,
    build_evidence,
    detect_artifact_defects,
    load_refs,
    minimal_diff_text,
    repaired_ct_reference,
)

CASE = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text())
RESULTS = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/results.json").read_text())
REFS = load_refs()
HULL = CASE["hull_configuration"]["solver_hull_type"]
ANCHOR_SPEED = {a["id"]: float(a["speed_kn"]) for a in CASE["anchors"]}


@pytest.fixture(scope="module")
def artifacts():
    return detect_artifact_defects()


@pytest.fixture(scope="module")
def evidence():
    return build_evidence()


# ── defect reproduction (counterexample: current main is defective) ──────


def test_all_four_bare_hull_artifacts_defective(artifacts):
    assert len(artifacts) == 4
    assert all(r["defective"] for r in artifacts)
    assert all(r["defect_kind"] == "aff8_default_inherited" for r in artifacts)


def test_artifacts_carry_aff8_default(artifacts):
    for r in artifacts:
        assert r["artifact_ct_reference"] == pytest.approx(AFF8_DEFAULT_CT_REFERENCE, abs=1e-15)


def test_source_level_defect_present(evidence):
    # solver_run.py's SuboffWallModelLesConfig call currently omits ct_reference.
    assert evidence["source_level_defect_present"] is True


# ── repair correctness (zero hand-copy, matches the benchmark itself) ────


def test_repair_matches_benchmark_own_reference_per_anchor(evidence):
    for c in evidence["cross_check_vs_benchmark_own_reference"]:
        assert c["benchmark_own_CT_ref_S0"] is not None
        assert c["rel_diff"] is not None
        assert c["rel_diff"] <= 1e-12, c


def test_repair_values_decrease_with_speed():
    # C_T must decrease with Re (speed): A1 (5.92 kn) > A3 (11.84) > A5 (16.0).
    v1 = repaired_ct_reference(HULL, ANCHOR_SPEED["A1"], REFS)
    v3 = repaired_ct_reference(HULL, ANCHOR_SPEED["A3"], REFS)
    v5 = repaired_ct_reference(HULL, ANCHOR_SPEED["A5"], REFS)
    assert v1 > v3 > v5 > 0.0
    # Frozen main anchor: 0.003142 at 5.92 kn (Table 14, configuration 1).
    assert v1 == pytest.approx(0.003142, rel=1e-3)


def test_repair_full_configuration_path():
    # AFF-8 (full) rows exist in Table 14; cross-check against the registry row.
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    rho = float(REFS["assumptions"]["rho"])
    wsa = float(REFS["S1_Table1_verbatim"]["WSA_m2"])
    pt = next(p for p in get_tow_tank_resistance_points("full") if p.speed_knots == 5.93)
    v_full = repaired_ct_reference("FULL", 5.93, REFS)
    v_bare = repaired_ct_reference("BARE_HULL", 5.92, REFS)
    assert v_full > v_bare  # full configuration has higher total resistance
    expected = float(pt.resistance_n) / (0.5 * rho * float(pt.speed_mps) ** 2 * wsa)
    assert v_full == pytest.approx(expected, rel=1e-12)


def test_main_anchor_error_metric_computed_against_aff8_reference(evidence):
    # For the main anchor S0-A1 the runner's recorded reference_error_pct must
    # equal |Ct_cv - 0.003667|/0.003667*100: proof the error metric was
    # computed against the wrong (AFF-8) reference. The repaired error (same
    # simulated force, correct per-anchor reference) differs materially.
    row = next(r for r in evidence["artifacts"] if r["run_id"] == "S0-A1")
    ct_cv = row["artifact_Ct_cv"]
    expected = abs(ct_cv - AFF8_DEFAULT_CT_REFERENCE) / AFF8_DEFAULT_CT_REFERENCE * 100.0
    assert row["artifact_reference_error_pct"] == pytest.approx(expected, rel=1e-9)
    assert row["repaired_reference_error_pct"] is not None
    assert abs(row["repaired_reference_error_pct"] - row["artifact_reference_error_pct"]) > 5.0


def test_s0a5_stored_ctcv_inconsistent_with_recorded_error(evidence):
    # Recorded observation (separate provenance issue, NOT repaired here):
    # for the chunked S0-A5 run the stored result.Ct_cv does not reproduce the
    # recorded reference_error_pct under either reference, i.e. the stored
    # Ct_cv and the runner's in-memory summary series disagree.
    row = next(r for r in evidence["artifacts"] if r["run_id"] == "S0-A5")
    ct_cv = row["artifact_Ct_cv"]
    implied = abs(ct_cv - AFF8_DEFAULT_CT_REFERENCE) / AFF8_DEFAULT_CT_REFERENCE * 100.0
    assert abs(implied - row["artifact_reference_error_pct"]) > 1.0


# ── fail-closed input contract (>= 10 invalid categories) ────────────────


@pytest.mark.parametrize(
    "hull, speed, refs, why",
    [
        ("BOAT", 5.92, REFS, "unknown hull_type"),
        ("", 5.92, REFS, "empty hull_type"),
        (None, 5.92, REFS, "None hull_type"),
        (123, 5.92, REFS, "non-string hull_type"),
        ("BARE_HULL", -5.92, REFS, "negative speed"),
        ("BARE_HULL", 0.0, REFS, "zero speed"),
        ("BARE_HULL", float("nan"), REFS, "NaN speed"),
        ("BARE_HULL", float("inf"), REFS, "inf speed"),
        ("BARE_HULL", "5.92", REFS, "string speed"),
        ("BARE_HULL", 7.77, REFS, "speed absent from Table 14"),
        ("BARE_HULL", 5.92, {}, "empty refs"),
        ("BARE_HULL", 5.92, None, "None refs"),
        ("BARE_HULL", 5.92, {"assumptions": {"rho": -1000.0}, "S1_Table1_verbatim": {"WSA_m2": 5.998}}, "negative rho"),
        ("BARE_HULL", 5.92, {"assumptions": {"rho": 1000.0}, "S1_Table1_verbatim": {"WSA_m2": 0.0}}, "zero WSA"),
    ],
)
def test_invalid_inputs_rejected(hull, speed, refs, why):
    with pytest.raises(ValueError):
        repaired_ct_reference(hull, speed, refs)


# ── minimal diff mechanics ───────────────────────────────────────────────


def test_minimal_diff_applies_and_is_idempotent():
    src = (REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_run.py").read_text()
    assert "ct_reference=repaired_ct_reference(" not in src
    patched = apply_minimal_diff_to_source(src)
    assert "ct_reference=repaired_ct_reference(" in patched
    with pytest.raises(ValueError):
        apply_minimal_diff_to_source(patched)


def test_minimal_diff_text_is_a_unified_patch():
    text = minimal_diff_text()
    assert text.startswith("--- a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py")
    assert "+        ct_reference=repaired_ct_reference(" in text


def test_evidence_checks_all_pass(evidence):
    assert all(evidence["checks"].values())
    assert evidence["n_defective"] == 4
    assert evidence["max_rel_diff_vs_benchmark_own_reference"] <= 1e-12
