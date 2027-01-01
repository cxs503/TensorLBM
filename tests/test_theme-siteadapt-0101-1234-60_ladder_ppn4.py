"""Tests for the T04 ladder-launcher PPN=4 container verification.

Two layers:

* pure-function tests (parser, fx-deviation, z-slab balance) on synthetic
  data — fast, run on every CI pass;
* one end-to-end test that actually runs the in-repo ladder launcher in
  local mode at PPN=1 (reference) and PPN=4 (candidate) on the tiny L=12
  case and asserts the predeclared acceptance criteria (all ranks finite,
  steps complete, fx deviation <= 1e-5).  This is the verification of the
  reworked one-rank-per-node launcher path that the cluster campaign left
  unvalidated beyond PPN<=2.

The end-to-end test is the substance of the ticket; the pure-function tests
guard the helpers it relies on.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "benchmarks" / "theme-siteadapt-0101-1234-60_ladder_ppn4_smoke.py"
SPEC = importlib.util.spec_from_file_location("ladder_ppn4_smoke", MODULE_PATH)
assert SPEC and SPEC.loader
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


# ---------------------------------------------------------------------------
# Pure-function tests
# ---------------------------------------------------------------------------

def test_fx_deviation_matches_within_tolerance() -> None:
    reference = [{"step": 1, "fx": 2.0, "fy": 0.0, "fz": 0.0}]
    candidate = [{"step": 1, "fx": 2.000001, "fy": 1e-9, "fz": -1e-9}]
    # only fx is compared; fy/fz noise must not inflate the deviation
    assert smoke._max_relative_fx_deviation(reference, candidate) == pytest.approx(5e-7)


def test_fx_deviation_rejects_length_and_step_mismatch() -> None:
    reference = [{"step": 1, "fx": 1.0}]
    assert math.isinf(smoke._max_relative_fx_deviation(reference, []))
    assert math.isinf(smoke._max_relative_fx_deviation(reference, [{"step": 2, "fx": 1.0}]))
    assert smoke._max_relative_fx_deviation(
        reference, [{"step": 1, "fx": 1.000001}]
    ) == pytest.approx(1e-6)


def test_fx_deviation_uses_fx_denominator_floor() -> None:
    # a near-zero fx reference must not blow up the relative deviation
    reference = [{"step": 1, "fx": 0.0}]
    candidate = [{"step": 1, "fx": 1e-9}]
    # 1e-9 / max(1e-12, 0) = 1e3
    assert smoke._max_relative_fx_deviation(reference, candidate) == pytest.approx(1e3)


def test_zslab_balanced_requires_distinct_increasing_z0() -> None:
    good = [{"z0": 0}, {"z0": 7}, {"z0": 13}, {"z0": 19}]
    assert smoke._zslab_balanced(good) is True
    assert smoke._zslab_balanced([{"z0": 0}, {"z0": 0}, {"z0": 7}]) is False
    assert smoke._zslab_balanced([{"z0": 7}, {"z0": 0}]) is False
    assert smoke._zslab_balanced([{"z0": 0}, {"z0": None}]) is False
    assert smoke._zslab_balanced([]) is False


def test_fx_parser_reads_step_and_forces(tmp_path: Path) -> None:
    text = "# step fx fy fz\n1 1.5 0.0 0.0\n2 1.25 -1e-7 2e-7\n"
    (tmp_path / "fx_x.txt").write_text(text, encoding="utf-8")
    forces = smoke._load_fx(tmp_path, "x")
    assert [f["step"] for f in forces] == [1, 2]
    assert forces[1]["fx"] == pytest.approx(1.25)
    assert forces[1]["fy"] == pytest.approx(-1e-7)


# ---------------------------------------------------------------------------
# End-to-end verification (the substance of the ticket)
# ---------------------------------------------------------------------------

def test_ladder_ppn4_matches_ppn1_reference(tmp_path: Path) -> None:
    out = tmp_path / "results.json"
    rc = smoke.main([
        "--out", str(out),
        "--L", "12",
        "--steps", "8",
        "--warm", "2",
        "--ppn-candidate", "4",
        "--tolerance", "1e-5",
        "--timeout", "110",
    ])
    assert rc == 0, f"ladder PPN=4 verification failed (rc={rc})"
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["passed"] is True
    assert result["max_relative_fx_deviation"] <= 1e-5
    # every acceptance check must be present and true
    assert all(result["checks"].values())
    # the candidate run must have produced exactly 4 finite, complete ranks
    cand = result["runs"][1]
    assert cand["n_ranks"] == 4
    assert cand["finite_all"] is True
    assert cand["steps_complete"] is True
    # the z-slab decomposition must be a proper non-overlapping split
    z0 = [r["z0"] for r in cand["ranks"]]
    assert all(a < b for a, b in zip(z0, z0[1:]))
