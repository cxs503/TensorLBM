"""X319 counterexample tests for the merged AFF-8 default-reference fix (X52 F1).

These tests are the counterexample suite: if the fail-closed guard in
``SuboffWallModelLesConfig.validate()`` were removed, ``test_guard_rejects_*``
would fail. The mutation harness (``test_mutation_discriminating_power``)
proves the suite actually detects that mutation by simulating a guard-less
world (patching the isclose tripwire) and showing the probe outcome flips.

Run: PYTHONPATH=$PWD/src python3 -m pytest tools/suboff_accuracy/x319_test_x52fix_audit.py -v
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm import suboff_wallmodel_les_runner as runner  # noqa: E402

AFF8_DEFAULT = 0.003667
FROZEN_CT_EXP = 0.003142
FROZEN_RE_L = 1.1647e7


def _cfg(hull_type: str, ct_reference: float):
    return runner.SuboffWallModelLesConfig(
        nx=16,
        ny=16,
        nz=16,
        hull_length=4.356,
        hull_type=hull_type,
        mesh_source="suboff" if hull_type == "BARE_HULL" else "hybrid",
        reynolds=1.1647e7,
        resolved_reynolds=1.0e5,
        lattice_speed=0.06,
        wall_law="reichardt",
        wall_mode="wall_model_slip",
        smagorinsky_cs=0.05,
        y_plus_lower_bound=30.0,
        y_plus_upper_bound=5000.0,
        steps=100,
        warmup_steps=50,
        checkpoint_interval=2000,
        ct_reference=ct_reference,
    )


def test_guard_rejects_bare_hull_aff8_default():
    """Counterexample core: bare hull + exact AFF-8 default must raise."""
    with pytest.raises(ValueError, match="AFF-8"):
        _cfg("BARE_HULL", AFF8_DEFAULT).validate()


def test_guard_rejects_within_rel_tol():
    """A value inside rel_tol of the AFF-8 default must also be rejected."""
    with pytest.raises(ValueError):
        _cfg("BARE_HULL", AFF8_DEFAULT * (1.0 + 0.5e-3)).validate()


def test_guard_accepts_correct_bare_hull_reference():
    _cfg("BARE_HULL", FROZEN_CT_EXP).validate()


def test_guard_accepts_full_hull_aff8_reference():
    """Legitimate full-hull use of the AFF-8 anchor must not be blocked."""
    _cfg("FULL", AFF8_DEFAULT).validate()


def test_guard_rejects_nonfinite_and_negative():
    with pytest.raises(ValueError):
        _cfg("BARE_HULL", float("nan")).validate()
    with pytest.raises(ValueError):
        _cfg("BARE_HULL", -1.0e-9).validate()


def test_mutation_discriminating_power():
    """Simulate the guard-removed mutation: the tripwire isclose is disabled.

    In the mutated world the M0 probe must flip from raise to pass, proving
    this suite detects the mutation (the test would fail on a guard-less
    runner because test_guard_rejects_bare_hull_aff8_default stops raising).
    """
    with mock.patch.object(runner.math, "isclose", return_value=False):
        _cfg("BARE_HULL", AFF8_DEFAULT).validate()  # must NOT raise in mutated world


def _rederive_anchor_ct(anchor_id: str) -> float:
    from tensorlbm.suboff_reference_data import (
        SUBOFF_TOW_TANK_RESISTANCE_TABLE14,
    )

    refs = json.loads(
        (REPO / "benchmarks/pending/suboff_highre_resistance/refs_lock.json").read_text()
    )
    case = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text())
    rho = float(refs["assumptions"]["rho"])
    kn_to_ms = float(refs["assumptions"]["kn_to_ms"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    bare = {
        float(p.speed_knots): float(p.resistance_n)
        for p in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if p.hull_type == "bare_hull"
    }
    anchor = next(a for a in case["anchors"] if a["id"] == anchor_id)
    kn = float(anchor["speed_kn"])
    v_ms = kn * kn_to_ms
    return bare[kn] / (0.5 * rho * v_ms * v_ms * wsa)


def test_rederived_a1_matches_frozen_anchor():
    ct = _rederive_anchor_ct("A1")
    assert abs(ct - FROZEN_CT_EXP) < 5e-7  # frozen value is 4-sig-fig rounding


def test_rederived_anchors_match_results_p1():
    results = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/results.json").read_text())
    p1 = results["reference_recomputation"]["paths"]["P1"]["points"]
    case = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text())
    for anchor in case["anchors"]:
        key = f"{float(anchor['speed_kn']):.2f}"
        ct_p1 = p1[key]["CT"]
        ct = _rederive_anchor_ct(anchor["id"])
        assert abs(ct - ct_p1) / ct_p1 < 1e-9, anchor["id"]


def test_archived_solver_runs_are_historical_aff8_records():
    runs = REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
    for name in ("S0-A1.json", "S0-A1-G0.json", "S0-A3.json", "S0-A5.json"):
        d = json.loads((runs / name).read_text())
        assert math.isclose(
            d["result"]["ct_reference"], AFF8_DEFAULT, rel_tol=0.0, abs_tol=1e-15
        ), name


def _numeric_aff8_hits(o, path, hits):
    if isinstance(o, dict):
        for k, v in o.items():
            _numeric_aff8_hits(v, f"{path}/{k}", hits)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _numeric_aff8_hits(v, f"{path}/{i}", hits)
    elif isinstance(o, bool):
        pass
    elif isinstance(o, (int, float)):
        if math.isclose(float(o), AFF8_DEFAULT, rel_tol=0.0, abs_tol=1e-15):
            hits.append(path)


def test_current_consumers_have_no_numeric_aff8_reference():
    for name in ("results.json", "verdict.json"):
        hits: list[str] = []
        _numeric_aff8_hits(
            json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH" / name).read_text()),
            "",
            hits,
        )
        assert hits == [], (name, hits)


def test_frozen_re_anchor_consistent():
    refs = json.loads(
        (REPO / "benchmarks/pending/suboff_highre_resistance/refs_lock.json").read_text()
    )
    case = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text())
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    kn_to_ms = float(refs["assumptions"]["kn_to_ms"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    a1 = next(a for a in case["anchors"] if a["id"] == "A1")
    re_l = float(a1["speed_kn"]) * kn_to_ms * l_max / nu
    assert abs(re_l - FROZEN_RE_L) / FROZEN_RE_L < 1e-3
