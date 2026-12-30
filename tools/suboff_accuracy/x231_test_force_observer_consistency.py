"""Regression tests for the X231 force-observer consistency micro-probe.

The probe runs one production-faithful SUBOFF soft-geometry trajectory
(L=40, Re=1000, u_in=0.06, eps=0.5, rho0=1.0, D3Q19 GEMM BGK) and records
BOTH force observers at every step: the band-momentum (Ladd) estimator used
by the production fast path, and an independent control-volume observer
(``imported - change`` over a box enclosing the hull soft band).

The registered hypothesis X143 predicted a steady-tail relative difference
<= 2%.  The micro-probe (100 steps = 0.15 flow-through) is a transient and
never reaches the steady tail; the recorded tail difference is > 2%, so the
hypothesis is not supported at this scale.  These tests pin the evidence
record and its reproducibility (``--check``), not a steady-state claim.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.suboff_accuracy import x231_force_observer_consistency as probe  # noqa: E402

EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X231_force_observer_consistency.json"


@pytest.fixture(scope="module")
def record() -> dict:
    if not EVIDENCE.exists():
        pytest.fail(f"evidence JSON missing: {EVIDENCE}")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_evidence_file_exists():
    assert EVIDENCE.exists()
    assert EVIDENCE.stat().st_size > 0


def test_schema_present(record):
    assert record["schema"] == "suboff-acc/x231-force-observer-consistency/v1"


def test_required_keys(record):
    required = {
        "L", "re", "u_in", "eps", "rho0", "steps", "warm",
        "flow_through", "tail_samples", "tail_rel_diff",
        "f_band_tail_mean", "f_cv_tail_mean",
        "f_band_first_half_mean", "f_band_second_half_mean",
        "f_cv_first_half_mean", "f_cv_second_half_mean",
        "decay_band", "decay_cv", "stationary", "note", "wall_s",
        "cv_bounds", "schema",
    }
    assert required <= set(record)


def test_geometry_parameters(record):
    assert record["L"] == 40
    assert record["re"] == 1000.0
    assert record["u_in"] == 0.06
    assert record["eps"] == 0.5
    assert record["rho0"] == 1.0


def test_steps_and_warm(record):
    assert record["steps"] == 100
    assert record["warm"] == 20


def test_flow_through_definition(record):
    # flow-through time in lattice steps = L / u_in
    assert record["flow_through"] == pytest.approx(40.0 / 0.06, rel=1e-12)


def test_sample_flow_through_is_short(record):
    # 100 steps is only 0.15 flow-through: a transient, not a steady tail
    assert record["sample_flow_through"] < 1.0
    assert record["warmup_flow_through"] < 1.0


def test_stationary_flag_is_false(record):
    # micro-probe is explicitly not stationary; no experimental-anchor C_T claim
    assert record["stationary"] is False


def test_note_marks_transient(record):
    assert "transient" in record["note"]
    assert "not stationary" in record["note"]


def test_tail_rel_diff_is_finite(record):
    assert math.isfinite(record["tail_rel_diff"])
    assert record["tail_rel_diff"] > 0.0


def test_falsification_of_x143_threshold(record):
    # X143 predicted tail |F_band - F_CV|/|F_CV| <= 2%; the micro-probe records > 2%
    assert record["tail_rel_diff"] > 0.02


def test_transient_decay_band(record):
    # second-half / first-half band force < 1: transient decay
    assert record["decay_band"] < 1.0


def test_transient_decay_cv(record):
    # second-half / first-half control-volume force < 1: transient decay
    assert record["decay_cv"] < 1.0


def test_cv_bounds_are_interior(record):
    b = record["cv_bounds"]
    for key in ("x0", "x1", "y0", "y1", "z0", "z1"):
        assert key in b
    assert b["x0"] < b["x1"]
    assert b["y0"] < b["y1"]
    assert b["z0"] < b["z1"]


def test_check_reproducible():
    # --check recomputes the trajectory and compares against the saved record
    assert probe._check(json.loads(EVIDENCE.read_text(encoding="utf-8"))) == 0


def test_flow_through_steps_helper():
    assert probe.flow_through_steps() == pytest.approx(40.0 / 0.06, rel=1e-12)
