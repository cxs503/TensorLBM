"""Focused tests for the X245 X207 fast-path evidence audit."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools" / "suboff_accuracy" / "x245_x207_fastpath_evidence_audit.py"
EVIDENCE_PATH = ROOT / "docs" / "suboff_accuracy" / "X245_x207_fastpath_evidence_audit.json"
MARKDOWN_PATH = ROOT / "docs" / "suboff_accuracy" / "X245_x207_fastpath_evidence_audit.md"

spec = importlib.util.spec_from_file_location("x245_audit_under_test", TOOL_PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture(scope="module")
def bundle():
    return json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def x207():
    return audit._load_module("x245_x207_test_target", audit.X207_PATH)


def _canonical_records():
    steps = audit._expected_force_steps(audit.CASE["steps"], audit.CASE["log_every"])
    history = [(step, 1.0 / step, 0.0, 0.0) for step in steps]
    common = {
        "L": audit.CASE["L"],
        "steps": audit.CASE["steps"],
        "re": audit.CASE["re"],
        "u_in": audit.CASE["u_in"],
        "eps": audit.CASE["eps"],
        "P": audit.CASE["P"],
        "threads": [audit.CASE["threads"]],
        "warm": audit.CASE["warm"],
        "log_every": audit.CASE["log_every"],
        "pin": "none",
        "stream": "slice",
        "init": "uniform",
        "r_over_l": 0.06,
        "finite": True,
        "ms_per_step": 10.0,
        "driver_wall_s": 1.0,
        "force_history": history,
        "final_populations": np.ones((19, 1, 1, 1), dtype=np.float32),
    }
    left = dict(common, backend="torch", gemm_backend="torch")
    right = dict(common, backend="smallk", gemm_backend="smallk")
    return left, right


def test_committed_bundle_validates(bundle):
    assert audit.validate_bundle(bundle) == []
    assert bundle["pass"] is True


def test_case_is_frozen(bundle):
    assert bundle["case"] == audit.CASE
    assert bundle["case"]["steps"] == 50
    assert bundle["case"]["eps"] == 0.5


def test_numerical_equivalence_is_zero(bundle):
    metrics = bundle["numerical_equivalence"]
    assert metrics["fx_max_rel_diff"] == 0.0
    assert metrics["final_pop_max_rel_diff"] == 0.0
    assert metrics["ct_last_rel_diff"] == 0.0
    assert metrics["n_force_samples"] == 11


def test_no_physical_accuracy_or_stationarity_claim(bundle):
    assert bundle["physical_C_T_claim"] is False
    assert bundle["stationary"] is False
    assert "未定常" in audit._markdown(bundle)


def test_smallk_route_is_mixed(bundle):
    arm = bundle["routing"]["smallk"]
    assert arm["requested_backend"] == "smallk"
    assert arm["actual_backend"] == "smallk+torch"
    assert arm["dispatch_attempts"] == 100
    assert arm["native_launch_calls"] == 50
    assert arm["fallback_dispatches"] == 50
    assert arm["native_successes"] == 50
    assert arm["native_failures"] == 0


def test_torch_route_has_no_dispatch(bundle):
    arm = bundle["routing"]["torch"]
    assert arm["actual_backend"] == "torch"
    assert arm["dispatch_attempts"] == 0
    assert arm["native_launch_calls"] == 0
    assert arm["fallback_dispatches"] == 0


def test_routing_counts_recompute_from_raw_events(bundle):
    for label in ("torch", "smallk"):
        arm = bundle["routing"][label]
        assert audit._routing_summary(arm) == {
            "dispatch_attempts": arm["dispatch_attempts"],
            "native_launch_calls": arm["native_launch_calls"],
            "fallback_dispatches": arm["fallback_dispatches"],
            "native_successes": arm["native_successes"],
            "native_failures": arm["native_failures"],
            "worker_starts": arm["expected_workers"],
        }


def test_routing_numerics_are_bitwise(bundle):
    comparisons = bundle["routing"]["comparisons"]
    assert comparisons["final_state_max_rel"] == 0.0
    assert comparisons["force_history_max_rel"] == 0.0
    assert comparisons["final_state_bitwise"] is True
    assert comparisons["force_history_bitwise"] is True


def test_mutation_summary_matches_preregistration(bundle):
    assert bundle["mutation_campaign"]["summary"] == {
        "n_mutations": 12,
        "old_false_accepts": 12,
        "strict_rejections": 12,
        "n_legal_controls": 6,
        "old_legal_accepts": 6,
        "strict_legal_accepts": 6,
    }


@pytest.mark.parametrize("mutation_id", audit.MUTATIONS)
def test_each_committed_mutation_was_false_accepted_then_rejected(bundle, mutation_id):
    row = next(item for item in bundle["mutation_campaign"]["mutations"] if item["id"] == mutation_id)
    assert row["old_accepted"] is True
    assert row["strict_accepted"] is False
    assert row["strict_errors"]


@pytest.mark.parametrize("control_id", audit.LEGAL_CONTROLS)
def test_each_committed_legal_control_is_accepted(bundle, control_id):
    row = next(item for item in bundle["mutation_campaign"]["legal_controls"] if item["id"] == control_id)
    assert row["old_accepted"] is True
    assert row["strict_accepted"] is True
    assert row["strict_errors"] == []


def test_x207_artifact_has_no_routing_witness(bundle):
    target = bundle["x207_artifact"]
    assert target["pass"] is True
    assert target["has_routing_witness"] is False
    assert target["counter_install_call_count"] == 0
    assert target["counter_install_call_lines"] == []
    assert target["artifact_has_counter"] is False
    assert "never called" in target["dead_counter_reference"]


def test_provenance_hashes_are_bound(bundle):
    provenance = bundle["provenance"]
    assert provenance["x207_tool_sha256"] == audit._sha256_file(audit.X207_PATH)
    assert provenance["provenance_tool_sha256"] == audit._sha256_file(audit.PROVENANCE_PATH)
    assert provenance["x207_artifact_sha256"] == audit._sha256_file(audit.X207_ARTIFACT)
    assert set(provenance["subject_sha256"]) >= {
        "suboff_fast_cpu.py",
        "gemm_step.py",
        "kernels/small_k_gemm.py",
    }


def test_resource_accounting_is_local_only(bundle):
    assert bundle["resources"] == {
        "solver_steps": 200,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_validate_bundle_rejects_tampered_summary(bundle):
    changed = copy.deepcopy(bundle)
    changed["mutation_campaign"]["summary"]["old_false_accepts"] = 0
    assert "mutation_summary" in audit.validate_bundle(changed)


def test_validate_bundle_rejects_tampered_routing_count(bundle):
    changed = copy.deepcopy(bundle)
    changed["routing"]["smallk"]["fallback_dispatches"] = 0
    errors = audit.validate_bundle(changed)
    assert "routing:smallk:count:fallback_dispatches" in errors


def test_validate_bundle_rejects_pure_smallk_overclaim(bundle):
    changed = copy.deepcopy(bundle)
    changed["routing"]["smallk"]["actual_backend"] = "smallk"
    assert "routing:smallk:actual_backend" in audit.validate_bundle(changed)
    assert "routing:smallk:pure_smallk_overclaim" in audit.validate_bundle(changed)


def test_validate_bundle_rejects_tampered_numerical_metric(bundle):
    changed = copy.deepcopy(bundle)
    changed["numerical_equivalence"]["fx_max_rel_diff"] = 1.0
    assert "numerical:fx_max_rel_diff" in audit.validate_bundle(changed)


def test_validate_bundle_rejects_tampered_source_hash(bundle):
    changed = copy.deepcopy(bundle)
    changed["provenance"]["x207_tool_sha256"] = "0" * 64
    assert "provenance:x207_tool_sha256" in audit.validate_bundle(changed)


def test_validate_bundle_rejects_physical_claim(bundle):
    changed = copy.deepcopy(bundle)
    changed["physical_C_T_claim"] = True
    assert "physical_C_T_claim" in audit.validate_bundle(changed)


def test_validate_bundle_rejects_stationary_claim(bundle):
    changed = copy.deepcopy(bundle)
    changed["stationary"] = True
    assert "stationary" in audit.validate_bundle(changed)


def test_strict_raw_gate_accepts_canonical_fixture():
    left, right = _canonical_records()
    assert audit.strict_validate_raw_records(left, right) == []


@pytest.mark.parametrize("mutation_id", audit.MUTATIONS)
def test_strict_raw_gate_rejects_each_mutation(x207, mutation_id):
    left, right = _canonical_records()
    left, right = audit._mutate_records(left, right, mutation_id)
    assert x207._production_faithfulness_gate(left, right)["pass"] is True
    assert audit.strict_validate_raw_records(left, right)


@pytest.mark.parametrize("control_id", audit.LEGAL_CONTROLS)
def test_strict_raw_gate_accepts_each_legal_control(x207, control_id):
    left, right = _canonical_records()
    left, right = audit._legal_control(left, right, control_id)
    assert x207._production_faithfulness_gate(left, right)["pass"] is True
    assert audit.strict_validate_raw_records(left, right) == []


def test_strict_raw_gate_rejects_nonfinite_final_population():
    left, right = _canonical_records()
    right["final_populations"][0, 0, 0, 0] = math.nan
    assert "smallk:final_nonfinite" in audit.strict_validate_raw_records(left, right)


def test_strict_raw_gate_rejects_shape_mismatch():
    left, right = _canonical_records()
    right["final_populations"] = np.ones((19, 1, 1, 2), dtype=np.float32)
    assert "final_shape_mismatch" in audit.strict_validate_raw_records(left, right)


def test_cli_check_returns_zero(bundle, tmp_path, capsys):
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    assert audit.main(["--check", "--out", str(path)]) == 0
    assert '"pass": true' in capsys.readouterr().out


def test_markdown_contains_findings_and_key_numbers(bundle):
    text = audit._markdown(bundle)
    assert "12/12" in text
    assert "6/6" in text
    assert "smallk+torch" in text
    assert "REQUEST_CHANGES_TO_X207_ROUTING_CLAIM" in text
    assert "未定常" in text
    assert "No field cloud is included" in text


def test_smallk_dispatch_shapes_are_bound(bundle):
    arm = bundle["routing"]["smallk"]
    dispatch = [event for event in arm["events"] if event["event"] == "dispatch"]
    native = [event for event in arm["events"] if event["event"] == "native_call"]
    assert {tuple(event["a_shape"]) for event in dispatch} == {(4, 19), (19, 29)}
    assert {(event["R"], event["K"]) for event in native} == {(19, 29)}
    assert {
        tuple(event["a_shape"]) for event in dispatch if event["ok"] is False
    } == {(4, 19)}


def test_validate_bundle_rejects_tampered_native_shape(bundle):
    changed = copy.deepcopy(bundle)
    event = next(
        event for event in changed["routing"]["smallk"]["events"]
        if event["event"] == "native_call"
    )
    event["K"] = 19
    assert "routing:smallk:native_shapes" in audit.validate_bundle(changed)
