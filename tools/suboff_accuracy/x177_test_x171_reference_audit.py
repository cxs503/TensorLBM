#!/usr/bin/env python3
"""Tests for the X177 adversarial audit of the X171 evidence gate."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import x177_x171_reference_audit as x177  # noqa: E402


@pytest.fixture(scope="module")
def evidence():
    return x177.build_evidence()


@pytest.fixture(scope="module")
def recorded():
    return x177.load_json_strict(x177.REPO / x177.X171_EVIDENCE_REL)


@pytest.fixture
def bundle(tmp_path):
    x177._copy_bundle(x177.REPO, tmp_path)
    return tmp_path


def test_original_bundle_is_accepted():
    assert x177.validate_bundle(x177.REPO) == []


def test_target_commit_is_frozen(evidence):
    assert evidence["target_commit"] == "5ac82530a934be10f0bef79fb7ba4ce7056fb2ce"


def test_all_evidence_checks_pass(evidence):
    assert len(evidence["checks"]) == 9
    assert all(evidence["checks"].values())


def test_campaign_summary_is_exact(evidence):
    assert evidence["summary"] == {
        "source_mutations": 4,
        "x171_source_check_evidence_accepts": 4,
        "x177_source_rejections": 4,
        "primary_evidence_mutations": 12,
        "x171_primary_check_accepts": 12,
        "x177_primary_rejections": 12,
        "supplemental_mutations": 2,
        "x171_supplemental_check_accepts": 2,
        "x177_supplemental_rejections": 2,
        "total_mutations": 18,
    }


def test_reference_max_relative_difference(evidence):
    assert evidence["max_reference_rel_diff"] <= 1e-12
    assert evidence["max_reference_rel_diff"] == pytest.approx(3.054867407664118e-16, rel=1e-12)


def test_reference_rows_cover_declared_anchors(evidence):
    assert [row["anchor"] for row in evidence["independent_reference_rows"]] == ["A1", "A3", "A5"]


def test_reference_qualification_is_explicit(evidence):
    q = evidence["reference_qualification"]
    assert q["grade"] == "C"
    assert q["status"] == "TRANSCRIBED"
    assert q["anchor_grade"] == "TRANSCRIBED-SECONDARY"
    assert q["primary_document"] == "WITHHELD"


@pytest.mark.parametrize("name", x177.SOURCE_MUTATIONS)
def test_source_binding_mutation_is_false_accepted_by_x171_and_rejected(evidence, name):
    row = next(item for item in evidence["mutations"] if item["mutation"] == name)
    assert row["x171_check_accept"] is True
    assert row["x171_check_evidence_accept"] is True
    assert row["x177_strict_reject"] is True
    assert row["expected_issue_present"] is True
    assert x177.EXPECTED_ISSUE[name] in row["x177_issue_codes"]
    assert "constructor_execution_failed" in row["x177_issue_codes"]


@pytest.mark.parametrize("name", x177.SOURCE_MUTATIONS)
def test_real_patched_constructor_fails_after_binding_rename(bundle, name):
    x177.apply_mutation(bundle, name)
    source = (bundle / x177.SOLVER_RUN_REL).read_text(encoding="utf-8")
    case = x177.load_json_strict(bundle / x177.CASE_REL)
    refs = x177.load_json_strict(bundle / x177.REFS_REL)
    tau = x177.load_json_strict(bundle / x177.TAU_REL)
    with pytest.raises(NameError):
        x177.execute_patched_constructor_from_source(source, case, refs, tau, "A1")


@pytest.mark.parametrize("name", x177.PRIMARY_EVIDENCE_MUTATIONS)
def test_primary_evidence_mutation_is_false_accepted_by_x171_and_rejected(evidence, name):
    row = next(item for item in evidence["mutations"] if item["mutation"] == name)
    assert row["x171_check_accept"] is True
    assert row["x177_strict_reject"] is True
    assert row["expected_issue_present"] is True
    assert x177.EXPECTED_ISSUE[name] in row["x177_issue_codes"]


@pytest.mark.parametrize("name", x177.SUPPLEMENTAL_MUTATIONS)
def test_parser_mutation_is_false_accepted_by_x171_and_rejected(evidence, name):
    row = next(item for item in evidence["mutations"] if item["mutation"] == name)
    assert row["x171_check_accept"] is True
    assert row["x171_check_evidence_accept"] is True
    assert row["x177_strict_reject"] is True
    assert row["expected_issue_present"] is True
    assert x177.EXPECTED_ISSUE[name] in row["x177_issue_codes"]


def test_strict_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"x": 1, "x": 2}\n', encoding="utf-8")
    with pytest.raises(x177.StrictJSONError, match="duplicate key: x"):
        x177.load_json_strict(path)


def test_strict_json_rejects_nonfinite_constants(tmp_path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(x177.StrictJSONError, match="non-finite JSON constant: NaN"):
        x177.load_json_strict(path)


def test_original_source_bindings_are_complete():
    source = (x177.REPO / x177.SOLVER_RUN_REL).read_text(encoding="utf-8")
    assert x177.source_binding_issues(source) == []


@pytest.mark.parametrize("anchor", x177.ANCHORS)
def test_original_patched_constructor_executes(anchor, recorded):
    source = (x177.REPO / x177.SOLVER_RUN_REL).read_text(encoding="utf-8")
    case = x177.load_json_strict(x177.REPO / x177.CASE_REL)
    refs = x177.load_json_strict(x177.REPO / x177.REFS_REL)
    tau = x177.load_json_strict(x177.REPO / x177.TAU_REL)
    kwargs = x177.execute_patched_constructor_from_source(source, case, refs, tau, anchor)
    expected = next(row for row in recorded["anchors"] if row["anchor"] == anchor)
    assert kwargs["ct_reference"] == pytest.approx(expected["patched_ct_reference"], rel=1e-12)


@pytest.mark.parametrize("anchor", x177.ANCHORS)
def test_independent_reference_matches_x171(evidence, anchor):
    row = next(item for item in evidence["independent_reference_rows"] if item["anchor"] == anchor)
    assert row["max_rel_diff"] <= 1e-12
    assert row["P1_CT"] == pytest.approx(row["x171_CT"], rel=1e-12)
    assert row["P2_CT"] == pytest.approx(row["x171_CT"], rel=1e-12)
    assert row["P3_CT"] == pytest.approx(row["x171_CT"], rel=1e-12)
    assert row["tau_CT"] == pytest.approx(row["x171_CT"], rel=1e-12)


def test_extra_artifact_is_rejected(bundle):
    extra = bundle / f"{x177.SOLVER_RUNS_REL}/EXTRA.json"
    extra.write_text(json.dumps({"benchmark_meta": {"run_id": "WRONG"}, "result": {}}), encoding="utf-8")
    codes = {row["code"] for row in x177.validate_bundle(bundle)}
    assert "artifact_set_mismatch" in codes
    assert "artifact_identity_mismatch" in codes


def test_check_evidence_cli_accepts_recorded_bundle(capsys):
    rc = x177.main(["--check"])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"check": "PASS"' in out


def test_disposition_requests_changes():
    text = (x177.REPO / x177.NOTE_REL).read_text(encoding="utf-8")
    assert "request changes to X171 evidence gate" in text
    assert "pending independent review" in text
