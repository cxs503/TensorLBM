#!/usr/bin/env python3
"""Tests for X296 (X119 confirmation-budget artifact regeneration on current main).

Counterexample + gate tests.  All tests are static (0 solver steps, 0 remote
jobs).  The module-scoped fixture runs the X296 tool once (writing the
X296-prefixed regenerated artifact, patch, and evidence files) and the tests
assert each gate.

Run from the repo root:
    PYTHONPATH=$PWD/src python3 -m pytest tools/suboff_accuracy/x296_test_x119_evidence_regen.py -v
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "suboff_accuracy"))

import x296_x119_evidence_regen as x296  # noqa: E402


@pytest.fixture(scope="module")
def evidence():
    """Run the X296 tool once; return the evidence dict (writes X296 files)."""
    return x296.build_evidence(REPO)


def test_committed_artifact_is_stale():
    """Counterexample: --check on the committed X119 artifact fails (rc=1)."""
    res = x296.reproduce_staleness(REPO)
    assert res["rc"] == 1, f"expected committed --check rc=1, got {res['rc']}"
    assert res["pass"] is True


def test_regen_tool_all_gates_pass(evidence):
    assert evidence["all_gates_pass"] is True
    assert evidence["n_gates_pass"] == evidence["n_gates_total"] == 5


def test_regenerate_writes_new_files(evidence):
    assert evidence["regenerate"]["rc"] == 0
    assert (REPO / x296.REGEN_JSON).is_file()
    assert (REPO / x296.REGEN_MD).is_file()


def test_regen_artifact_passes_check(evidence):
    assert evidence["verify_regen_check"]["rc"] == 0
    assert evidence["verify_regen_check"]["pass"] is True


def test_fail_closed_preserved(evidence):
    """Rebuild must not launder stale throughput into a selectable row."""
    fc = evidence["verify_fail_closed"]
    assert fc["pass"] is True
    assert fc["validated_cheapest_is_null"] is True
    assert fc["n_selection_eligible_zero"] is True
    assert fc["status_no_validated_cheapest"] is True
    assert fc["row0_source_hash_match_false"] is True
    # measured and current source hashes must actually differ (stale throughput)
    assert fc["row0_measured_sha"] != fc["row0_current_sha"]


def test_patch_applies_cleanly(evidence):
    assert evidence["verify_patch_applies"]["rc"] == 0
    assert evidence["verify_patch_applies"]["pass"] is True
    assert (REPO / x296.PATCH).is_file()
    # the patch must be non-empty (the committed artifact really is stale)
    patch_text = (REPO / x296.PATCH).read_text(encoding="utf-8")
    assert patch_text.count("@@") >= 1


def test_regen_payload_is_valid_planner_output(evidence):
    payload = json.loads((REPO / x296.REGEN_JSON).read_text(encoding="utf-8"))
    assert payload["summary"]["n_evidence_rows"] == 5
    assert payload["summary"]["n_selection_eligible"] == 0
    assert payload["summary"]["validated_cheapest"] is None
    assert payload["status"] == "NO_VALIDATED_CHEAPEST_PATH"


def test_evidence_written(evidence):
    ev_path = REPO / x296.EVIDENCE_JSON
    assert ev_path.is_file()
    on_disk = json.loads(ev_path.read_text(encoding="utf-8"))
    assert on_disk["all_gates_pass"] is True
    assert on_disk["solver_steps"] == 0
    assert on_disk["remote_jobs"] == 0
