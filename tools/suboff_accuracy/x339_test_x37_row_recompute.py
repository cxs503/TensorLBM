#!/usr/bin/env python3
"""X339 tests - zero-shared recompute of the X37 L=240 fast P=16 row.

Run:  PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x339_test_x37_row_recompute.py
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from .x339_x37_row_recompute import (
    ANCHOR_ROW_INDEX,
    CITED_SEG,
    CITED_TOTAL_H,
    EXPECTED_STEPS,
    OVERHEAD_PER_SEG_BAND_S,
    REL_DIFF_BAND,
    REQUIRED_VERDICT_KEYS,
    X119_JSON,
    X289_MD,
    audit,
    parse_cited,
    recompute,
    validate_anchor,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def x119() -> dict:
    return json.loads((ROOT / X119_JSON).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def anchor(x119) -> dict:
    return x119["evidence_rows"][ANCHOR_ROW_INDEX]


@pytest.fixture(scope="module")
def md_text() -> str:
    return (ROOT / X289_MD).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def verdict(anchor, md_text) -> dict:
    return audit(anchor, md_text, ROOT)


# --- anchor binding (raw evidence, zero hand-typed numbers) -----------------


def test_anchor_values_frozen(anchor):
    s = anchor["budget"]
    assert s["s_per_step"] == 0.244847
    assert s["steps"] == EXPECTED_STEPS == 240000
    assert s["wall_s"] == 58763.28
    assert anchor["L"] == 240.0
    assert anchor["budget_grade"] == "C"


def test_wall_h_exact_machine_precision(anchor):
    rec = recompute(anchor)
    # same arithmetic as the committed value -> exact equality
    assert rec["wall_h"] == anchor["budget"]["wall_h"] == 16.323133333333335
    assert rec["wall_s"] == pytest.approx(58763.28, abs=1e-9)


def test_seg_exact_66(anchor):
    rec = recompute(anchor)
    assert rec["seg"] == 66 == CITED_SEG
    # criterion cross-check: ceil(wall_s/900)
    assert rec["seg"] == math.ceil(rec["wall_s"] / 900.0)


# --- cited values bound to the raw X289 markdown ----------------------------


def test_cited_bound_to_md(md_text):
    cited = parse_cited(md_text)
    assert cited == (CITED_TOTAL_H, CITED_SEG) == (16.49, 66)


def test_cited_gap_predeclared_bands(verdict):
    fv = verdict["field_verdicts"]["total_h"]
    assert REL_DIFF_BAND[0] <= fv["rel_diff"] <= REL_DIFF_BAND[1]
    assert fv["rel_diff_in_band"] is True
    assert (
        OVERHEAD_PER_SEG_BAND_S[0]
        <= fv["per_segment_overhead_s"]
        <= OVERHEAD_PER_SEG_BAND_S[1]
    )
    assert fv["per_segment_in_band"] is True
    # sign: cited value is above the in-repo recompute
    assert fv["rel_diff"] > 0


def test_source_script_absent(verdict):
    fv = verdict["field_verdicts"]["source_script"]
    assert fv["exists_in_repo"] is False
    assert fv["consistent_with_x289"] is True


# --- verdict schema ----------------------------------------------------------


def test_verdict_schema(verdict):
    assert verdict["status"] == "PASS"
    assert verdict["row_status"] == "PARTIALLY_REPRODUCIBLE"
    for key in REQUIRED_VERDICT_KEYS:
        assert key in verdict
    assert verdict["field_verdicts"]["seg"]["exact_match"] is True
    assert "wall_h=" in verdict["sp1_citation"]["cite"]
    assert "16.49" in verdict["sp1_citation"]["do_not_cite"]


# --- fail-closed mutations (tampered inputs must FAIL, no verdict numbers) --


def _fail_closed(tampered_anchor, md_text, label):
    v = audit(tampered_anchor, md_text, ROOT)
    assert v["status"] == "FAIL", label
    assert v["row_status"] is None, label
    assert v["recomputed"] is None, label
    assert v["reason"], label


def test_fail_closed_nonpositive_s(anchor, md_text):
    t = copy.deepcopy(anchor)
    t["budget"]["s_per_step"] = -0.244847
    _fail_closed(t, md_text, "negative s_per_step")


def test_fail_closed_steps_mismatch(anchor, md_text):
    t = copy.deepcopy(anchor)
    t["budget"]["steps"] = 120000
    _fail_closed(t, md_text, "steps != 240000")


def test_fail_closed_missing_anchor(md_text):
    _fail_closed(None, md_text, "anchor None")


def test_fail_closed_nonfinite_s(anchor, md_text):
    t = copy.deepcopy(anchor)
    t["budget"]["s_per_step"] = float("nan")
    _fail_closed(t, md_text, "nan s_per_step")


def test_fail_closed_missing_citation(anchor):
    v = audit(anchor, "no citation here, total_h absent", ROOT)
    assert v["status"] == "FAIL"
    assert "not found in X289 md" in v["reason"]


def test_validate_anchor_reports_all_problems(anchor):
    t = copy.deepcopy(anchor)
    t["budget"]["s_per_step"] = None
    t["budget"]["steps"] = 1
    t["L"] = 120.0
    problems = validate_anchor(t)
    assert len(problems) >= 3
