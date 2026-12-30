from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (str(_ROOT / "src"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import x182_x169_audit as x182


@pytest.fixture(scope="module")
def baseline() -> dict:
    return x182.load_target()


@pytest.fixture(scope="module")
def audit_payload() -> dict:
    return json.loads(x182.AUDIT_JSON.read_text(encoding="utf-8"))


def test_original_target_gate_accepts(baseline):
    ok, error = x182.target_accepts(baseline)
    assert ok, error


def test_original_strict_gate_accepts(baseline):
    warnings = x182.validate_payload(baseline, baseline=baseline)
    assert warnings == ["archived tool_sha256 does not match the current target-tool bytes"]


def test_target_tool_hash_drift_is_recorded(audit_payload):
    assert audit_payload["target"]["tool_hash_matches_current"] is False
    assert audit_payload["target"]["original_target_check_accepted"] is True


def test_prereg_snapshot_detects_lane_collision(audit_payload):
    binding = audit_payload["prereg_binding"]
    assert binding["prereg_file_matches_registered_hypothesis"] is False
    assert binding["registered_hypothesis_sha256"] != binding["prereg_file_sha256"]
    assert binding["verdict"] == "TIMESTAMP_ONLY_MISMATCH"


def test_recomputation_arm_count_and_zero_difference(audit_payload):
    rec = audit_payload["recomputation"]
    assert rec["arms"] == 4
    assert rec["arms_max_relative_difference"] <= 1.0e-12


def test_recomputation_geometry_count_and_zero_difference(audit_payload):
    rec = audit_payload["recomputation"]
    assert rec["geometry_points"] == 6
    assert rec["geometry_max_relative_difference"] <= 1.0e-12


def test_independent_geometry_small_point(baseline):
    rec = x182.independent_geometry_metrics(20.0, 0.5)
    ref = baseline["geometry"]["L=20"]["eps=0.5"]
    for name in ("V_eff", "A_front_eff", "S_eff"):
        assert abs(rec[name] - ref[name]) / abs(ref[name]) <= 1.0e-12
    assert rec["V_hard"] == ref["V_hard"]
    assert rec["A_front_hard"] == ref["A_front_hard"]


def test_analysis_is_independently_reproduced(baseline):
    x182.compare_structures(baseline["analysis"], x182.recompute_analysis(baseline))


def test_mutation_battery_has_sixteen_cases(baseline):
    assert len(x182.mutation_payloads(baseline)) == 16


@pytest.mark.parametrize("name,payload", x182.mutation_payloads(x182.load_target()), ids=lambda v: v if isinstance(v, str) else None)
def test_target_false_accepts_each_predeclared_mutation(name, payload):
    ok, error = x182.target_accepts(payload)
    assert ok, f"{name}: {error}"


@pytest.mark.parametrize("name,payload", x182.mutation_payloads(x182.load_target()), ids=lambda v: v if isinstance(v, str) else None)
def test_strict_gate_rejects_each_predeclared_mutation(name, payload):
    with pytest.raises(ValueError):
        x182.validate_payload(payload, baseline=x182.load_target())


@pytest.mark.parametrize("name,payload", x182.legal_control_payloads(x182.load_target()), ids=lambda v: v if isinstance(v, str) else None)
def test_strict_gate_accepts_legal_controls(name, payload):
    x182.validate_payload(payload, baseline=x182.load_target())


def test_summary_counts_reproduce(audit_payload):
    assert audit_payload["summary"] == {
        "n_mutations": 16,
        "target_false_accepts": 16,
        "strict_rejections": 16,
        "n_legal_controls": 4,
        "strict_legal_accepts": 4,
    }


def test_duplicate_json_key_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        x182.parse_strict_json('{"a": 1, "a": 2}')


def test_nonfinite_json_constant_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        x182.parse_strict_json('{"a": NaN}')


def test_boolean_is_not_accepted_as_real_config(baseline):
    payload = copy.deepcopy(baseline)
    payload["config"]["re"] = True
    with pytest.raises(ValueError, match="real"):
        x182.validate_payload(payload, baseline=baseline)


def test_unknown_top_level_key_is_rejected(baseline):
    payload = copy.deepcopy(baseline)
    payload["extra"] = 1
    with pytest.raises(ValueError, match="top-level"):
        x182.validate_payload(payload, baseline=baseline)


def test_wrong_schema_is_rejected(baseline):
    payload = copy.deepcopy(baseline)
    payload["schema"] = "wrong"
    with pytest.raises(ValueError, match="schema"):
        x182.validate_payload(payload, baseline=baseline)


def test_arm_hash_tamper_is_rejected(baseline):
    payload = copy.deepcopy(baseline)
    payload["arms"][0]["wall_s"] += 1.0
    with pytest.raises(ValueError, match="arms provenance"):
        x182.validate_payload(payload, baseline=baseline)


def test_geometry_hash_tamper_is_rejected(baseline):
    payload = copy.deepcopy(baseline)
    payload["geometry"]["L=20"]["eps=0.5"]["wall_s"] += 1.0
    with pytest.raises(ValueError, match="geometry provenance"):
        x182.validate_payload(payload, baseline=baseline)


def test_saved_evidence_round_trip(audit_payload, monkeypatch, tmp_path: Path):
    json_out = tmp_path / "audit.json"
    md_out = tmp_path / "audit.md"
    monkeypatch.setattr(x182, "AUDIT_JSON", json_out)
    monkeypatch.setattr(x182, "AUDIT_MD", md_out)
    x182.write_evidence(audit_payload)
    ok, errors = x182.check_evidence()
    assert ok, errors


def test_tampered_audit_summary_is_rejected(audit_payload, monkeypatch, tmp_path: Path):
    json_out = tmp_path / "audit.json"
    md_out = tmp_path / "audit.md"
    monkeypatch.setattr(x182, "AUDIT_JSON", json_out)
    monkeypatch.setattr(x182, "AUDIT_MD", md_out)
    tampered = copy.deepcopy(audit_payload)
    tampered["summary"]["target_false_accepts"] = 0
    x182.write_evidence(tampered)
    ok, errors = x182.check_evidence()
    assert not ok
    assert any("summary" in e for e in errors)


def test_markdown_contains_key_numbers(audit_payload):
    text = x182.render_markdown(audit_payload)
    assert "16/16" in text
    assert "4/4" in text
    assert "0.000e+00" in text


def test_scope_records_no_remote_work(audit_payload):
    scope = audit_payload["scope"]
    assert scope["solver_steps"] == 400
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["node_hours"] == 0.0


def test_no_physical_accuracy_claim(audit_payload):
    text = x182.render_markdown(audit_payload)
    assert "experimental C_T error is **not evaluated**" in text
    assert "engineering-acceptance statement is made" in text
