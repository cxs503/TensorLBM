"""X305 regression tests for the independent audit of the merged X52 reference fixes.

The tests bind the committed evidence to a fresh recomputation (the audit is
deterministic: 0 solver steps, no clock-dependent fields), and they exercise the
audit detectors on synthetic inputs so that a silently broken detector fails
here instead of passing the audit.

Run:
    PYTHONPATH=$PWD/src python3 -m pytest tools/suboff_accuracy/x305_test_x52_fix_audit.py -v
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import sys

try:
    import pytest
except ImportError:  # pragma: no cover - fallback runner
    pytest = None

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "x305_x52_fix_audit", _HERE / "x305_x52_fix_audit.py"
)
x305 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(x305)

EVIDENCE = _REPO / "docs/suboff_accuracy/X305_x52_fix_audit.json"


def _fresh() -> dict:
    return x305.build_audit(_REPO)


def _committed() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_evidence_file_exists_and_declares_zero_compute():
    audit = _committed()
    assert audit["solver_steps"] == 0
    assert audit["remote_jobs"] == 0
    assert audit["gpu_jobs"] == 0
    assert audit["node_hours"] == 0.0


def test_fresh_recomputation_matches_committed_evidence():
    assert _fresh() == _committed()


def test_stale_detector_separates_old_and_new_reference():
    base = {
        "result": {
            "Ct_cv": 0.07815020425913304,
            "ct_reference": x305.AFF1_LITERAL,
            "reference_error_pct": 0.0,
        }
    }
    old = abs(0.07815020425913304 - x305.AFF8_REF) / x305.AFF8_REF * 100.0
    new = abs(0.07815020425913304 - x305.AFF1_LITERAL) / x305.AFF1_LITERAL * 100.0
    stale_case = copy.deepcopy(base)
    stale_case["result"]["reference_error_pct"] = old
    fresh_case = copy.deepcopy(base)
    fresh_case["result"]["reference_error_pct"] = new
    assert x305.detect_reference_error(stale_case, x305.AFF1_LITERAL, x305.AFF8_REF)["stale"] is True
    assert x305.detect_reference_error(fresh_case, x305.AFF1_LITERAL, x305.AFF8_REF)["stale"] is False
    assert x305.detect_reference_error(base, x305.AFF1_LITERAL, x305.AFF8_REF)["stale"] is False


def test_stale_detector_uses_block_means_when_summary_fields_do_not_reproduce():
    data = {
        "result": {
            "Ct_cv": 0.035875263147258175,
            "ct_reference": x305.AFF1_LITERAL,
            "drag_stationarity": {"block_means": [0.086, 0.090, 0.093, 0.095]},
            "reference_error_pct": abs(0.091 - x305.AFF8_REF) / x305.AFF8_REF * 100.0,
        }
    }
    out = x305.detect_reference_error(data, x305.AFF1_LITERAL, x305.AFF8_REF)
    assert out["numerator"] == "result.drag_stationarity.block_means.mean"
    assert out["stale"] is True


def test_strict_loader_flags_duplicate_keys_and_non_finite(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text('{"a": 1, "a": 2, "b": NaN}', encoding="utf-8")
    _, issues = x305.load_json_strict(path)
    assert any(i.startswith("duplicate_key") for i in issues)
    assert any(i.startswith("non_finite_constant") for i in issues)


def test_path_predicate_battery_is_misclassified_in_both_directions():
    out = x305.classify_paths(x305.SYNTHETIC_PATHS, x305.DELIVERED_PATH_REGEX)
    assert out["false_positives"] == [
        "runs/s0_full_hull_aff8.json",
        "runs/res0lution_study.json",
        "runs/case_S08_appendages.json",
        "runs/aff10_sail.json",
    ]
    assert out["false_negatives"] == ["runs/naked_hull_run.json"]


def test_mutation_battery_all_expected():
    audit = _committed()
    assert audit["mutation_battery_all_expected"] is True
    assert len(audit["mutation_battery"]) >= 10
    for row in audit["mutation_battery"]:
        assert row["detector_fired_as_expected"] is True, row["mutation"]


def test_findings_and_severities():
    audit = _committed()
    severities = {f["id"]: f["severity"] for f in audit["findings"]}
    assert severities == {
        "F1": "high", "F2": "medium", "F3": "medium",
        "F4": "medium", "F5": "medium", "F6": "high",
    }


def test_all_four_fixed_artifacts_are_stale():
    audit = _committed()
    records = audit["artifacts"]["records"]
    assert len(records) == 4
    for rec in records:
        err = rec["reference_error"]
        assert err["stale"] is True
        assert err["reproduces_under"] == "old_ref"
        assert err["delta_percentage_points"] > 300.0
        assert rec["structure"]["identical_except_reference_and_tag"] is True


def test_inventory_counts_contaminated_run_artifacts():
    audit = _committed()
    inv = audit["inventory"]
    assert inv["n_run_artifacts_with_aff8_in_result"] == 8
    assert len(inv["covered_by_delivered_fix"]) == 4
    assert len(inv["uncovered_by_delivered_fix"]) == 4
    assert inv["misclassified"] == []


def test_guard_divergence_and_liveness():
    audit = _committed()
    guards = audit["guards"]
    assert guards["defect_live_default_reference"] is True
    assert guards["defect_live_explicit_aff8"] is True
    assert guards["amr_validate_mentions_ct_reference"] is False
    assert guards["proposal_applies_and_compiles"] is True
    diverging = [row["ct_reference"] for row in guards["divergences"]]
    assert diverging == [0.0036670000001, 0.003668]


def test_audit_excludes_its_own_artifacts():
    audit = _committed()
    for row in audit["inventory"]["rows"]:
        assert "x305" not in row["path"].lower()
    for path in audit["consumers"]["files_referencing_fixed_output"]:
        assert "x305" not in path.lower()


def test_prediction_verdicts_are_recorded_honestly():
    audit = _committed()
    verdicts = {k: v["verdict"] for k, v in audit["predictions"].items()}
    assert verdicts["P1_stale_derived_field"] == "confirmed"
    assert verdicts["P2_inert_for_consumers"] == "confirmed"
    assert verdicts["P3_provenance_rounding"] == "confirmed_sign_only"
    assert verdicts["P4_path_regex_misclassification"] == "partially_confirmed"
    assert verdicts["P5_guard_semantics_divergence"] == "confirmed"
    assert verdicts["P6_amr_defect_live"] == "confirmed"


def test_provenance_anchor_is_not_bitwise_equal_to_the_literal():
    audit = _committed()
    verdict = audit["provenance"]["verdict"]
    assert verdict["bitwise_equal"] is False
    assert verdict["mismatch"] is True
    assert 0.0 < verdict["relative_difference"] < 1e-4


if __name__ == "__main__":  # pragma: no cover
    if pytest is None:
        raise SystemExit("pytest is required to run this file")
    raise SystemExit(pytest.main([__file__, "-v"]))
