#!/usr/bin/env python3
"""Tests for the X171 adversarial audit of the X144 repair proposal."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x171_x144_repair_audit as x171  # noqa: E402


@pytest.fixture(scope="module")
def case():
    return x171._load_json(x171.CASE_REL)


@pytest.fixture(scope="module")
def refs():
    return x171._load_json(x171.REFS_REL)


@pytest.fixture(scope="module")
def source():
    return x171._source()


@pytest.fixture(scope="module")
def evidence():
    return x171.build_evidence()


def test_x144_patch_compiles(source):
    patched = x171.x144.apply_minimal_diff_to_source(source)
    compile(patched, "<x144-patched>", "exec")


def test_x144_patch_raises_nameerror(source, case, refs):
    patched = x171.x144.apply_minimal_diff_to_source(source)
    with pytest.raises(NameError, match="repaired_ct_reference"):
        x171.execute_constructor(patched, case, refs, "A1")


def test_x144_patch_has_no_symbol_binding(source):
    patched = x171.x144.apply_minimal_diff_to_source(source)
    assert x171.symbol_binding_count(patched, "repaired_ct_reference") == 0


def test_x144_string_only_test_blind_spot(source, case, refs):
    patched = x171.x144.apply_minimal_diff_to_source(source)
    assert "ct_reference=repaired_ct_reference(" in patched
    with pytest.raises(NameError):
        x171.execute_constructor(patched, case, refs, "A1")


def test_x144_patch_is_idempotence_fail_closed(source):
    patched = x171.x144.apply_minimal_diff_to_source(source)
    with pytest.raises(ValueError, match="already carries"):
        x171.x144.apply_minimal_diff_to_source(patched)


def test_all_four_artifacts_carry_aff8_default(evidence):
    assert len(evidence["artifacts"]) == 4
    assert {row["ct_reference"] for row in evidence["artifacts"]} == {0.003667}


def test_one_line_patch_compiles(source):
    compile(x171.apply_one_line_patch(source), "<x171-patched>", "exec")


def test_one_line_patch_has_exactly_one_added_line(source):
    diff = x171._unified_diff(source, x171.apply_one_line_patch(source))
    added = [line for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert added == ["+        ct_reference=rt_n / (0.5 * rho * v_ms * v_ms * wsa),"]


def test_one_line_patch_is_idempotence_fail_closed(source):
    patched = x171.apply_one_line_patch(source)
    with pytest.raises(ValueError, match="already carries"):
        x171.apply_one_line_patch(patched)


def test_one_line_patch_rejects_missing_anchor():
    with pytest.raises(ValueError, match="exactly one"):
        x171.apply_one_line_patch("pass\n")


@pytest.mark.parametrize("anchor", x171.ANCHORS)
def test_one_line_patch_executes_each_anchor(source, case, refs, anchor):
    kwargs = x171.execute_constructor(x171.apply_one_line_patch(source), case, refs, anchor)
    assert kwargs["ct_reference"] == pytest.approx(
        x171.independent_ct_reference(anchor, case, refs), rel=1e-12
    )


@pytest.mark.parametrize("anchor", x171.ANCHORS)
def test_one_line_patch_matches_results_json(evidence, anchor):
    row = next(item for item in evidence["anchors"] if item["anchor"] == anchor)
    assert row["rel_diff_vs_benchmark"] <= 1e-12
    assert row["rel_diff_vs_independent"] <= 1e-12


def test_a1_default_reference_bias(evidence):
    a1 = next(row for row in evidence["anchors"] if row["anchor"] == "A1")
    expected = (0.003667 / a1["patched_ct_reference"] - 1.0) * 100.0
    assert evidence["a1_default_reference_bias_pct"] == pytest.approx(expected, rel=1e-12)


def test_corrected_patch_uses_only_existing_driver_bindings(source):
    patched = x171.apply_one_line_patch(source)
    call = x171._constructor_call(patched)
    keyword = next(item for item in call.keywords if item.arg == "ct_reference")
    names = {node.id for node in ast.walk(keyword.value) if isinstance(node, ast.Name)}
    assert names == {"rt_n", "rho", "v_ms", "wsa"}


def test_independent_reference_rejects_unknown_anchor(case, refs):
    with pytest.raises(StopIteration):
        x171.independent_ct_reference("A9", case, refs)


def test_independent_reference_rejects_nonpositive_constant(case, refs):
    refs = json.loads(json.dumps(refs))
    refs["assumptions"]["rho"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        x171.independent_ct_reference("A1", case, refs)


def test_all_evidence_checks_pass(evidence):
    assert all(evidence["checks"].values())
    assert len(evidence["checks"]) == 10


def test_evidence_is_explicitly_not_a_stationarity_claim(evidence):
    assert evidence["stationarity"] == "not_applicable_no_solver_C_T"
    assert evidence["scope"] == "static AST plus isolated constructor execution; no solver steps"


def test_disposition_is_request_changes():
    note = (x171.REPO / x171.NOTE_REL).read_text(encoding="utf-8")
    assert "Disposition: **request changes to X144**" in note
