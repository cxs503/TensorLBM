"""Tests for the X109 independent X91 long-horizon evidence audit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x109_x91_long_horizon_audit as x109

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "docs/suboff_accuracy/X109_x91_source_snapshot.json"
EVIDENCE = ROOT / "docs/suboff_accuracy/X109_x91_long_horizon_audit.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X109_x91_long_horizon_audit.md"


@pytest.fixture(scope="module")
def snapshot() -> dict:
    return x109.load_json(SNAPSHOT)


@pytest.fixture(scope="module")
def evidence() -> dict:
    return x109.load_json(EVIDENCE)


@pytest.fixture(scope="module")
def expected(snapshot: dict) -> dict:
    return x109.audit_snapshot(snapshot)


def test_source_identity_is_pinned(evidence: dict) -> None:
    assert evidence["source_commits"] == x109.SOURCE_COMMITS
    assert evidence["source_sha256"] == x109.SOURCE_SHA256
    assert evidence["source_snapshot_canonical_sha256"] == x109.canonical_sha256(x109.load_json(SNAPSHOT))


def test_untouched_snapshot_is_valid(snapshot: dict) -> None:
    validated = x109.validate_snapshot(snapshot)
    assert len(validated["case_replays"]) == 8
    assert validated["tool_review"]["seed_affects_field"] is False


def test_untouched_evidence_is_valid(evidence: dict, snapshot: dict, expected: dict) -> None:
    x109.validate_audit_evidence(evidence, snapshot, expected)


def test_case_order_is_exact(evidence: dict) -> None:
    assert [(row["levels"], row["dtype"]) for row in evidence["case_replay"]] == x109.CASE_ORDER


def test_all_derivable_summaries_replay_exactly(evidence: dict) -> None:
    assert evidence["summary"]["max_relative_replay_difference"] == 0.0
    for row in evidence["case_replay"]:
        assert all(value == 0.0 for value in row["relative_differences"].values())


def test_final_mass_drift_matches_stored_moments(evidence: dict, snapshot: dict) -> None:
    for replay, case in zip(evidence["case_replay"], snapshot["artifact"]["cases"], strict=True):
        expected_value = abs(case["final_moments"]["mass"] - case["initial_moments"]["mass"]) / abs(case["initial_moments"]["mass"])
        assert replay["final_mass_drift_rel"] == pytest.approx(expected_value, rel=0.0, abs=0.0)


def test_global_momentum_values_are_recomputed(evidence: dict) -> None:
    assert evidence["summary"]["float32_global_momentum_max"] == pytest.approx(
        [9.472962743291774e-09, 3.907934487830908e-08, 2.7035277907065943e-08, 1.8004926528418e-08],
        rel=1.0e-15,
        abs=0.0,
    )


def test_three_float32_cases_exceed_global_momentum_gate(evidence: dict) -> None:
    assert evidence["summary"]["float32_global_momentum_failures"] == 3


def test_l2_float32_is_a_momentum_gate_false_accept(evidence: dict) -> None:
    row = next(item for item in evidence["case_replay"] if item["levels"] == 2 and item["dtype"] == "float32")
    assert row["momentum_ok"] is True
    assert row["global_momentum_drift_max"] > x109.GATES["momentum_resid_rel_limit"]
    assert row["momentum_gate_global_false_accept"] is True
    assert evidence["summary"]["momentum_gate_global_false_accepts"] == 1


def test_two_float32_cases_fail_ledger_momentum_gate(evidence: dict) -> None:
    assert evidence["summary"]["float32_ledger_momentum_failures"] == 2
    failed = [row["levels"] for row in evidence["case_replay"] if row["dtype"] == "float32" and not row["momentum_ok"]]
    assert failed == [3, 4]


def test_all_float32_histories_are_nonmonotone(evidence: dict) -> None:
    assert evidence["summary"]["float32_nonmonotone_histories"] == 4
    assert evidence["summary"]["float32_drift_decrease_counts"] == [25, 24, 22, 24]


def test_float32_maxima_occur_at_step_200(evidence: dict, snapshot: dict) -> None:
    for case in snapshot["artifact"]["cases"]:
        if case["dtype"] == "float32":
            assert max(range(len(case["drift_history"])), key=case["drift_history"].__getitem__) + 1 == 200


def test_preregistration_root_shape_mismatch_is_recorded(evidence: dict, snapshot: dict) -> None:
    fidelity = evidence["preregistration_fidelity"]
    assert fidelity["preregistered_root_shape"] == [12, 12, 14]
    assert fidelity["artifact_root_shape"] == [8, 8, 8]
    assert fidelity["root_shape_matches"] is False
    assert "updates" not in snapshot["prereg"]


def test_preregistration_is_classified_exploratory(evidence: dict) -> None:
    assert "exploratory" in evidence["preregistration_fidelity"]["classification"]


def test_speed_probe_distinguishes_component_and_euclidean(evidence: dict) -> None:
    probe = evidence["initial_field_probe"]
    assert probe["component_max_initial"] == pytest.approx(0.0265, rel=0.0, abs=1.0e-15)
    assert probe["euclidean_max_initial"] == pytest.approx(0.028123587302044107, rel=1.0e-15)
    assert probe["euclidean_over_component_minus_one"] == pytest.approx(0.06126744536015405, rel=1.0e-15)


def test_seed_does_not_change_initial_field(evidence: dict) -> None:
    assert evidence["initial_field_probe"]["seed_23_equals_seed_24"] is True


def test_tool_ast_confirms_component_metric(snapshot: dict) -> None:
    review = x109.validate_snapshot(snapshot)["tool_review"]
    assert review["speed_metric"] == "maximum absolute Cartesian component, not Euclidean |u|"
    assert review["random_draw_calls"] == []


def test_existing_test_count_and_scope_are_reviewed(evidence: dict) -> None:
    review = evidence["existing_tests_review"]
    assert review["test_count"] == 9
    assert review["short_real_run_is_L1_float64_20_steps"] is True
    assert review["injected_mass_test_recomputes_flags_manually"] is True
    assert "float32 long-horizon gate" in review["missing_checks"]


def test_findings_are_severity_ranked(evidence: dict) -> None:
    assert [item["id"] for item in evidence["findings"]] == [f"F{index}" for index in range(1, 9)]
    assert [item["severity"] for item in evidence["findings"]] == [
        "high", "high", "high", "medium", "medium", "medium", "low", "medium"
    ]


def test_disposition_requests_changes(evidence: dict) -> None:
    assert evidence["disposition"] == "request changes before merging X91 long-horizon evidence"


def test_checks_not_run_are_explicit(evidence: dict) -> None:
    assert "200-root-step solver rerun" in evidence["checks_not_run"]
    assert "per-step reflux-ledger residual reproduction" in evidence["checks_not_run"]
    assert "SUBOFF C_T or experimental accuracy assessment" in evidence["checks_not_run"]


def test_markdown_contains_numbers_and_limitations() -> None:
    text = MARKDOWN.read_text(encoding="utf-8")
    assert "0 solver steps" in text
    assert "[25, 24, 22, 24]" in text
    assert "6.126745%" in text
    assert "待独立复核" in text
    assert "request changes before merging X91 long-horizon evidence" in text


def test_cli_check_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert x109.main(["--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["n_cases"] == 8
    assert payload["n_findings"] == 8


def test_nonfinite_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        x109.load_json(path)


def _mutate_snapshot(snapshot: dict, kind: str) -> dict:
    value = copy.deepcopy(snapshot)
    artifact = value["artifact"]
    case = artifact["cases"][0]
    if kind == "root_size":
        artifact["root_size"] = 12
    elif kind == "steps":
        artifact["steps"] = 201
    elif kind == "case_order":
        artifact["cases"][0], artifact["cases"][1] = artifact["cases"][1], artifact["cases"][0]
    elif kind == "drift_value":
        case["drift_history"][0] += 1.0e-6
    elif kind == "drift_length":
        case["drift_history"].pop()
    elif kind == "speed_value":
        case["speed_history"][0] += 1.0e-3
    elif kind == "speed_nonfinite":
        case["speed_history"][0] = math.inf
    elif kind == "initial_mass":
        case["initial_moments"]["mass"] += 1.0
    elif kind == "final_momentum":
        case["final_moments"]["pz"] += 1.0e-3
    elif kind == "gate_threshold":
        case["gates"]["mass_drift_rel_limit"] = 1.0e-6
    elif kind == "pass_flag":
        case["pass"] = not case["pass"]
    elif kind == "n_pass":
        artifact["n_pass"] += 1
    elif kind == "all_pass":
        artifact["all_pass"] = not artifact["all_pass"]
    elif kind == "first_failure_mass":
        artifact["cases"][1]["first_failure"]["mass_drift_rel"] += 1.0e-9
    elif kind == "s_per_step":
        case["s_per_step"] += 1.0
    elif kind == "momentum_abs":
        case["max_momentum_residual_abs"] += 1.0e-12
    elif kind == "finite_flag":
        case["finite"] = False
    elif kind == "min_population":
        case["minimum_population"] = -1.0
    elif kind == "dtype":
        case["dtype"] = "float16"
    elif kind == "missing_case_key":
        case.pop("seed")
    elif kind == "extra_case_key":
        case["extra"] = 1
    elif kind == "negative_control":
        artifact["negative_control"]["momentum"] = [0.0, 0.0, 0.0]
    elif kind == "prereg_updates":
        value["prereg"]["updates"] = []
    elif kind == "prereg_root_shape":
        value["prereg"]["hypothesis"] = value["prereg"]["hypothesis"].replace("12x12x14", "8x8x8")
    elif kind == "tool_source":
        value["tool_source"] = value["tool_source"].replace("return float(speed.max().item())", "return float(speed.sum().item())")
    elif kind == "tests_source":
        value["tests_source"] += "\n# mutated\n"
    elif kind == "markdown_claim":
        value["markdown_excerpt"] = [line for line in value["markdown_excerpt"] if "单调增长" not in line]
    elif kind == "source_hash":
        value["source_sha256"]["artifact"] = "0" * 64
    elif kind == "source_commit":
        value["source_commits"]["artifact"] = "000000000000"
    else:
        raise AssertionError(kind)
    return value


@pytest.mark.parametrize(
    "kind",
    x109.SOURCE_MUTATION_KINDS,
)
def test_source_mutations_are_rejected(snapshot: dict, kind: str) -> None:
    with pytest.raises(ValueError):
        x109.validate_snapshot(_mutate_snapshot(snapshot, kind))


def _mutate_evidence(evidence: dict, kind: str) -> dict:
    value = copy.deepcopy(evidence)
    if kind == "summary":
        value["summary"]["n_pass"] += 1
    elif kind == "case_replay":
        value["case_replay"][0]["max_mass_drift_rel"] += 1.0e-15
    elif kind == "finding_severity":
        value["findings"][0]["severity"] = "low"
    elif kind == "disposition":
        value["disposition"] = "approve"
    elif kind == "snapshot_hash":
        value["source_snapshot_canonical_sha256"] = "0" * 64
    elif kind == "timestamp":
        value["generated_at"] = ""
    elif kind == "schema":
        value["schema"] = "bad"
    elif kind == "extra_key":
        value["extra"] = 1
    elif kind == "missing_key":
        value.pop("scope")
    elif kind == "source_hash":
        value["source_sha256"]["tool"] = "0" * 64
    else:
        raise AssertionError(kind)
    return value


@pytest.mark.parametrize(
    "kind",
    x109.EVIDENCE_MUTATION_KINDS,
)
def test_evidence_mutations_are_rejected(evidence: dict, snapshot: dict, expected: dict, kind: str) -> None:
    with pytest.raises(ValueError):
        x109.validate_audit_evidence(_mutate_evidence(evidence, kind), snapshot, expected)
