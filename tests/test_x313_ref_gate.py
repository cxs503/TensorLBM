"""Counterexample tests for the X313 fail-closed SUBOFF reference gate.

Q6 / X52 defect-fix proposal. The gate must:
  (a) reject the inherited AFF-8 default (0.003667) for a bare-hull reference;
  (b) accept a legitimate frozen AFF-1 per-anchor reference;
  (c) reject a wrong-but-not-AFF-8 value (the gap the runner's validate()
      guard misses -- it only rejects the exact AFF-8 value);
  (d) fail closed on missing / non-numeric / non-positive references;
  (e) scan the real in-repo benchmark verdict and record the verdict.

Run:  PYTHONPATH=$PWD/src python3 -m pytest tests/test_x313_ref_gate.py -v
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "tools" / "suboff_accuracy"))
sys.path.insert(0, str(_REPO_ROOT / "src"))

import x313_ref_gate as gate  # noqa: E402

AFF8 = 0.003667


@pytest.fixture(scope="module")
def aff1_map():
    return gate.load_frozen_aff1_references(_REPO_ROOT)


def test_frozen_map_is_six_config1_rows(aff1_map):
    # Table 14 configuration 1 has exactly six bare-hull rows.
    assert len(aff1_map) == 6
    # The primary anchor (5.92 kn) must reproduce the frozen AFF-1 value that
    # the benchmark verdict already carries (zero hand-copy cross-check).
    primary = aff1_map[5.92]
    assert abs(primary - 0.0031420662705313055) < 1e-12


def test_a_aff8_default_is_violation(aff1_map):
    res = gate.check_ct_reference(AFF8, aff1_map)
    assert res["pass"] is False
    assert "AFF-8" in res["reason"]


def test_b_legit_aff1_passes(aff1_map):
    for speed_kn, expected in aff1_map.items():
        res = gate.check_ct_reference(expected, aff1_map)
        assert res["pass"] is True, (speed_kn, res)
        assert res["matched_speed_kn"] == speed_kn


def test_c_wrong_but_not_aff8_is_violation(aff1_map):
    # 0.0035 is not the AFF-8 default and not any frozen AFF-1 value: the
    # runner's validate() guard would let it through; this gate must not.
    res = gate.check_ct_reference(0.0035, aff1_map)
    assert res["pass"] is False
    assert "not a legitimate" in res["reason"]


def test_d_fail_closed_on_bad_inputs(aff1_map):
    # Core invariant: every bad input is rejected (fail-closed = nothing bad passes).
    for bad in (None, "0.0031", "nan", 0.0, -1.0):
        res = gate.check_ct_reference(bad, aff1_map)
        assert res["pass"] is False, (bad, res)
    # Truly malformed inputs carry the explicit fail-closed reason.
    for bad in (None, "nan", 0.0, -1.0):
        res = gate.check_ct_reference(bad, aff1_map)
        assert "fail-closed" in res["reason"], (bad, res)
    # A numeric-but-wrong value is rejected as "not a legitimate" AFF-1 reference.
    res = gate.check_ct_reference("0.0031", aff1_map)
    assert res["pass"] is False and "not a legitimate" in res["reason"]


def test_e_real_verdict_scans_clean(aff1_map):
    verdict_path = _REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "verdict.json"
    report = gate.scan_artifact(verdict_path, _REPO_ROOT)
    assert report["n_checked"] >= 3, report
    # The archived verdict already uses per-anchor AFF-1 references, so the
    # gate must pass it (this is the "defect already worked around" evidence).
    assert report["overall_pass"] is True, json.dumps(report, indent=1)


def test_e2_synthetic_aff8_verdict_is_caught(aff1_map):
    # A synthetic artifact that inherited the AFF-8 default must be caught.
    synthetic = {
        "criteria": {
            "M1_primary_anchor_error": {
                "per_anchor": [
                    {"run_id": "S0-A1", "anchor": "A1", "CT_ref_S0": AFF8},
                ]
            }
        }
    }
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(synthetic, f)
        tmp = f.name
    try:
        report = gate.scan_artifact(tmp, _REPO_ROOT)
        assert report["overall_pass"] is False
        assert report["n_violation"] == 1
        assert "AFF-8" in report["checks"][0]["reason"]
    finally:
        pathlib.Path(tmp).unlink()
