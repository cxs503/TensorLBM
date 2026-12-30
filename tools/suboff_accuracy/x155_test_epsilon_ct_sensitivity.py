"""Tests for X155 epsilon (soft band width) C_T sensitivity.

The solver arms are the raw evidence (written by --assemble); these tests verify the
analysis logic, the geometry gate, the C_T normalization, and the repeat-bitwise
reproducibility contract on the saved JSON (or on synthetic arms when the JSON is absent).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tools.suboff_accuracy.x155_epsilon_ct_sensitivity import (  # noqa: E402
    ANALYTICAL_AREA_RATIO,
    EPS_VALUES,
    SCHEMA,
    analyze,
    compute_ct,
    flow_through_steps,
    geometry_gate,
)

OUT = _HERE.parent.parent / "docs" / "suboff_accuracy" / "X155_epsilon_ct_sensitivity.json"


def _synthetic_arms(ct_by_eps: dict[float, float]) -> list[dict]:
    """Build synthetic arm records with the given C_T per eps (fx = C_T * area ratio)."""
    arms = []
    for eps in EPS_VALUES:
        ct = ct_by_eps[eps]
        arms.append({
            "tag": f"x155-eps{eps}", "eps": eps, "L": 20, "re": 1000.0, "u_in": 0.06,
            "steps": 100, "warm": 20, "log_every": 10,
            "fx_mean_tail": ct * ANALYTICAL_AREA_RATIO,
            "fx_last": ct * ANALYTICAL_AREA_RATIO,
            "C_T": ct, "finite": True, "ms_per_step": 19.0, "wall_s": 6.0,
            "ftt_steps": flow_through_steps(), "warmup_ftt": 20 / flow_through_steps(),
            "sampling_ftt": 80 / flow_through_steps(), "stationary": "not_stationary",
        })
    arms.append({
        "tag": "x155-eps0.5-repeat", "eps": 0.5, "L": 20, "re": 1000.0, "u_in": 0.06,
        "steps": 100, "warm": 20, "log_every": 10,
        "fx_mean_tail": ct_by_eps[0.5] * ANALYTICAL_AREA_RATIO,
        "fx_last": ct_by_eps[0.5] * ANALYTICAL_AREA_RATIO,
        "C_T": ct_by_eps[0.5], "finite": True, "ms_per_step": 19.0, "wall_s": 6.0,
        "ftt_steps": flow_through_steps(), "warmup_ftt": 20 / flow_through_steps(),
        "sampling_ftt": 80 / flow_through_steps(), "stationary": "not_stationary",
    })
    return arms


def test_compute_ct_normalization():
    """C_T = fx / (S/L^2); a unit force gives the area-ratio reciprocal."""
    assert compute_ct(ANALYTICAL_AREA_RATIO) == pytest.approx(1.0, rel=1e-15)
    assert compute_ct(0.0) == 0.0


def test_geometry_gate():
    """Mother geometry: L/D = 8.57, r_over_l = 1/(2*8.57)."""
    g = geometry_gate()
    assert g["l_over_d"] == pytest.approx(8.57)
    assert g["r_over_l"] == pytest.approx(1.0 / (2.0 * 8.57), rel=1e-15)
    assert g["gate"] == "pass"


def test_flow_through_steps():
    """FTT = L / u_in = 20 / 0.06."""
    assert flow_through_steps() == pytest.approx(20 / 0.06, rel=1e-12)


def test_analysis_monotonic_supported():
    """The X137-supported ladder (monotonic, >5% 1.0 vs 0.3) is classified correctly."""
    arms = _synthetic_arms({0.3: 0.33, 0.5: 0.76, 0.7: 1.53, 1.0: 3.64})
    a = analyze(arms)
    assert a["monotonic_non_decreasing"] is True
    assert a["rel_change_1p0_vs_0p3_pct"] > 5.0
    assert a["verdict"]["x137_supported"] is True
    assert a["verdict"]["x137_falsified"] is False


def test_analysis_nonmonotonic_falsified():
    """A non-monotonic ladder must not be classified as X137-supported."""
    arms = _synthetic_arms({0.3: 0.33, 0.5: 0.76, 0.7: 0.50, 1.0: 3.64})
    a = analyze(arms)
    assert a["monotonic_non_decreasing"] is False
    assert a["verdict"]["x137_supported"] is False


def test_analysis_negligible_falsified():
    """A <1% ladder is classified as X137 not supported at this resolution."""
    arms = _synthetic_arms({0.3: 1.000, 0.5: 1.003, 0.7: 1.006, 1.0: 1.009})
    a = analyze(arms)
    assert a["monotonic_non_decreasing"] is True
    assert a["rel_change_1p0_vs_0p3_pct"] < 1.0
    assert a["verdict"]["x137_falsified"] is True
    assert a["verdict"]["x137_supported"] is False


def test_analysis_scaling_exponent():
    """The scaling exponent is recovered from a pure power law."""
    # C_T ~ eps^2 -> ln(C_T) = ln(k) + 2 ln(eps)
    arms = _synthetic_arms({0.3: 0.09, 0.5: 0.25, 0.7: 0.49, 1.0: 1.00})
    a = analyze(arms)
    assert a["scaling_exponent_p"] == pytest.approx(2.0, rel=0.05)


def test_saved_json_schema_and_repeat():
    """If the assembled JSON exists, its schema and repeat-bitwise contract hold."""
    if not OUT.exists():
        pytest.skip("X155 results JSON not assembled yet")
    saved = json.loads(OUT.read_text())
    assert saved["schema"] == SCHEMA
    assert saved["geometry_gate"]["gate"] == "pass"
    base = next(a for a in saved["arms"] if a["tag"] == "x155-eps0.5")
    rep = next(a for a in saved["arms"] if a["tag"] == "x155-eps0.5-repeat")
    assert base["fx_mean_tail"] == rep["fx_mean_tail"]
    assert saved["analysis"]["repeat_bitwise_identical"] is True
    # every arm is finite and labelled not_stationary (micro scale)
    for a in saved["arms"]:
        assert a["finite"] is True
        assert a["stationary"] == "not_stationary"
