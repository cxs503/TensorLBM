#!/usr/bin/env python3
"""Tests for the X126 adversarial audit of X115."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = Path(__file__).with_name("x126_x115_adversarial_audit.py")
SPEC = importlib.util.spec_from_file_location("x126_under_test", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError("cannot load X126 module")
x126 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x126)


@pytest.fixture(scope="module")
def source():
    return x126.load_source()


@pytest.fixture(scope="module")
def strict(source):
    return x126.strict_assess(source)


@pytest.fixture(scope="module")
def evidence():
    return json.loads(x126.DEFAULT_OUT.read_text(encoding="utf-8"))


def test_real_source_passes_strict_reference(strict):
    assert len(strict["runs"]) == 100
    assert len(strict["elasticities"]) == 126
    assert len(strict["rankings"]) == 18


def test_all_real_runs_are_nonstationary(strict):
    assert all(not row["stationarity"]["stationary"] for row in strict["runs"].values())


def test_all_real_elasticities_are_withheld(strict):
    assert all(row["status"] == "WITHHELD" for row in strict["elasticities"])


def test_all_real_rankings_are_withheld(strict):
    assert all(row["status"] == "WITHHELD" for row in strict["rankings"])


def test_physical_ftt_is_derived_for_every_run(strict):
    for row in strict["runs"].values():
        expected = x126.DOMAIN_LF * row["length_lu"] / x126._expected_parameter_values(
            row["length_lu"], row["param"], row["h_rel"], row["sign"]
        )[0]
        assert row["physical_ftt"] == pytest.approx(expected, rel=0.0, abs=0.0)


def test_real_replay_matches_x115(evidence):
    assert evidence["summary"]["max_run_relative_difference"] <= 1.0e-12
    assert evidence["summary"]["max_elasticity_relative_difference"] <= 1.0e-12
    assert evidence["summary"]["max_run_relative_difference"] == 0.0
    assert evidence["summary"]["max_elasticity_relative_difference"] == 0.0


def test_summary_counts_are_exact(evidence):
    assert evidence["summary"] == {
        "run_count": 100,
        "nonstationary_run_count": 100,
        "elasticity_count": 126,
        "withheld_elasticity_count": 126,
        "ranking_count": 18,
        "withheld_ranking_count": 18,
        "max_run_relative_difference": 0.0,
        "max_elasticity_relative_difference": 0.0,
        "mutation_count": 14,
        "target_false_accept_count": 14,
        "strict_reject_count": 14,
        "target_gate_pass": False,
        "claim_acceptance_met": True,
    }


def test_hypothesis_checks_all_pass(evidence):
    assert all(evidence["hypothesis_checks"].values())


def test_all_seven_findings_are_confirmed(evidence):
    assert len(evidence["findings"]) == 7
    assert all(row["confirmed"] for row in evidence["findings"])
    assert [row["severity"] for row in evidence["findings"]] == [
        "high",
        "high",
        "high",
        "high",
        "medium",
        "medium",
        "medium",
    ]


@pytest.mark.parametrize("name", x126.MUTATIONS)
def test_x115_false_accepts_each_predeclared_mutation(source, name):
    mutated = x126.mutate_source(source, name)
    accepted, _, error = x126._run_target(mutated)
    assert accepted is True, error


@pytest.mark.parametrize("name", x126.MUTATIONS)
def test_strict_reference_rejects_each_predeclared_mutation(source, name):
    mutated = x126.mutate_source(source, name)
    accepted, _, error = x126._run_strict(mutated)
    assert accepted is False
    assert error and "GateError" in error


def test_mutation_audit_has_14_false_accepts(source):
    rows = x126.audit_mutations(source)
    assert len(rows) == 14
    assert all(row["target_false_accept"] for row in rows)
    assert all(not row["strict_accepted"] for row in rows)


def test_mutate_source_does_not_mutate_original(source):
    before = copy.deepcopy(source)
    x126.mutate_source(source, "coherent_area_forgery_on_repeat")
    assert source == before


def test_unknown_mutation_is_rejected(source):
    with pytest.raises(x126.GateError, match="unknown mutation"):
        x126.mutate_source(source, "not_predeclared")


def test_expected_run_set_has_exactly_100_unique_tags():
    tags = x126._expected_tags()
    assert len(tags) == 100
    assert "L12_base_end" in tags
    assert "L12_eps_h0.1_s-1_r1" in tags


def test_strict_stationarity_positive_control():
    result = x126.assess_stationarity(
        [1.0] * 60, total_steps=60, warmup_steps=2, flow_through_steps=1.0
    )
    assert result["stationary"] is True
    assert result["ci95_pct_ftt_blocks"] == 0.0
    assert result["reasons"] == []


def test_strict_stationarity_rejects_short_warmup():
    result = x126.assess_stationarity(
        [1.0] * 60, total_steps=60, warmup_steps=0, flow_through_steps=1.0
    )
    assert result["stationary"] is False
    assert "warmup_lt_2_ftt" in result["reasons"]


def test_student_t_quantile_matches_known_value():
    assert x126._student_t_ppf975(7) == pytest.approx(2.3646242515927813, rel=1.0e-12)


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
    with pytest.raises(x126.GateError, match="duplicate JSON key"):
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=x126._no_duplicate_keys)


def test_check_evidence_reproduces_and_reports_target_failure():
    result = x126.check_evidence()
    assert result["reproduction_pass"] is True
    assert result["problems"] == []
    assert result["target_gate_pass"] is False
    assert result["claim_acceptance_met"] is True


def test_check_cli_returns_one_for_real_target_defect(capsys):
    rc = x126.main(["--check"])
    captured = capsys.readouterr()
    assert rc == 1
    assert '"reproduction_pass": true' in captured.out
    assert '"target_gate_pass": false' in captured.out


def test_stable_payload_ignores_only_time_fields(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["generated_at"] = "changed"
    mutated["wall_s"] = -1.0
    assert x126._stable_payload(mutated) == x126._stable_payload(evidence)


def test_markdown_contains_required_numbers(evidence):
    text = x126.render_markdown(evidence)
    assert "100/100" in text
    assert "126/126" in text
    assert "18/18" in text
    assert "14/14" in text
    assert "REQUEST_CHANGES" in text


def test_scope_has_no_solver_or_remote_work(evidence):
    assert evidence["method"]["solver_steps"] == 0
    assert evidence["method"]["remote_jobs"] == 0
    assert evidence["method"]["gpu_jobs"] == 0
    assert evidence["scope"]["physical_C_T_claim"] is False


def test_evidence_is_below_size_limit():
    assert x126.DEFAULT_OUT.stat().st_size < 5_000_000
