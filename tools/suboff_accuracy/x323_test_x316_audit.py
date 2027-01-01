#!/usr/bin/env python3
"""Tests for the X323 audit of the X316/m37604 GEMM-equivalence evidence.

These tests assert the audit's invariants (what the audited tool does and does not
exercise), not merely that the audit code runs. They are read-only with respect to the
audited file and do not re-run the (slow) solver; the slow re-run is exercised by the
audit tool itself and its evidence JSON.

Run:  PYTHONPATH=$PWD/src python -m pytest tools/suboff_accuracy/x323_test_x316_audit.py -v
"""
from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "suboff_accuracy"))

import x323_x316_audit as A  # noqa: E402


def test_audited_file_exists():
    assert os.path.isfile(A.AUDITED), "audited X316 tool missing"


def test_static_analysis_finds_no_production_fastpath_reference():
    sa = A.static_analysis(A.AUDITED)
    # Core audit finding A1: the X316 tool never references the production fast path.
    assert sa["suboff_fast_cpu_refs"] == 0
    assert sa["suboff_fast_cpu_string_mentions"] == []
    assert not any("suboff_fast_cpu" in i for i in sa["imports"])


def test_static_analysis_finds_no_suboff_geometry_or_boundary():
    sa = A.static_analysis(A.AUDITED)
    # Core audit finding A2: no SUBOFF geometry / boundary operator is exercised.
    assert sa["suboff_geometry_kwarg_total"] == 0
    assert sa["suboff_geometry_kwarg_uses"] == {}
    # Every differentiable_step(_gemm) call site passes only `tau`.
    for site in sa["differentiable_call_sites"]:
        assert site["func"] in ("differentiable_step", "differentiable_step_gemm")
        assert set(site["kwargs"]) <= {"tau"}, site


def test_call_sites_present():
    sa = A.static_analysis(A.AUDITED)
    # The tool does call the two operators (so the audit is about real call sites,
    # not an empty file).
    funcs = {s["func"] for s in sa["differentiable_call_sites"]}
    assert {"differentiable_step", "differentiable_step_gemm"} <= funcs


def test_production_chain_coverage_is_quarter():
    cov = A.coverage()
    # The no-geometry test exercises only collision + periodic streaming.
    assert cov["covered_by_x316_evidence"] == ["bgk_collision", "streaming"]
    assert cov["coverage_fraction"] == pytest.approx(0.25)
    # The six SUBOFF-defining operators are not covered.
    for op in ("soft_nodynamics_mix", "free_slip_walls", "equilibrium_inlet",
               "copy_outlet", "probe", "soft_bounce_back"):
        assert op in cov["not_covered_by_x316_evidence"]


def test_verdict_flags_scope_gap():
    sa = A.static_analysis(A.AUDITED)
    tests_prod = sa["suboff_fast_cpu_refs"] > 0
    uses_geom = sa["suboff_geometry_kwarg_total"] > 0
    # The prereg hypothesis names suboff_fast_cpu, but the implementation matches
    # neither the production fast path nor the production geometry.
    assert tests_prod is False
    assert uses_geom is False
    assert (tests_prod or uses_geom) is False


def test_geom_kw_set_covers_production_operators():
    # The keyword set used to detect SUBOFF geometry must include the operators that
    # define the production configuration (soft geometry + boundaries).
    for kw in ("soft", "mask", "walls", "inlet", "outlet", "weight", "band"):
        assert kw in A.GEOM_KW


def test_plain_chain_is_subset_of_production_chain():
    # Invariant: the plain periodic chain is a strict subset of the production chain.
    assert set(A.PLAIN_CHAIN) < set(A.PROD_CHAIN)
    assert len(A.PROD_CHAIN) == 8
