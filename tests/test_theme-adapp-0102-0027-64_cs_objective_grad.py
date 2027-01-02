"""Objective-level dC_d/dC_s gradient (cumulant Smagorinsky SGS) and wall-model link audit.

Task: theme-adapp-0102-0027-64 (AD_APP, scenario infra-for:suboff).

All numbers come from the tool in ``tools/`` (zero hand-copied values).  Scenario tag:
infra-for:suboff — turbulence/SGS model-coefficient calibration readiness of the
differentiable drag objective.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-adapp-0102-0027-64_cs_objective_grad.py"

SPEC = importlib.util.spec_from_file_location("theme_adapp_0102_0027_64_probe", TOOL)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture(scope="module")
def result() -> dict:
    return probe.run_probe(L=12.0, steps=(4,), cs_values=(0.05,), h_rel=1e-3)


def test_ad_fd_gradient_gate(result: dict) -> None:
    """dC_d/dC_s must be finite, non-zero and AD-consistent within the declared gate."""
    rows = result["rows"]
    assert len(rows) == 1
    row = rows[0]
    assert row["admissible"] is True
    assert row["nonzero"] is True
    assert row["sign_match"] is True
    assert row["rel_err"] is not None
    assert row["rel_err"] <= probe.REL_TOL
    assert row["gate_ok"] is True
    assert result["verdict"]["all_gate_ok"] is True
    assert result["verdict"]["max_rel_err"] <= probe.REL_TOL
    # the objective must actually respond to C_s (no vacuous zero-gradient claim)
    assert abs(row["dcd_dcs_ad"]) > 0.0
    assert abs(row["cd_plus"] - row["cd_minus"]) > 0.0


def test_gate_is_fail_closed() -> None:
    """The row gate must reject each failure mode rather than pass by default."""
    assert probe.row_gate(admissible=True, rel_err=0.0, nonzero=True, sign_match=True) is True
    assert probe.row_gate(admissible=False, rel_err=0.0, nonzero=True, sign_match=True) is False
    assert probe.row_gate(admissible=True, rel_err=None, nonzero=True, sign_match=True) is False
    assert (
        probe.row_gate(admissible=True, rel_err=float("nan"), nonzero=True, sign_match=True)
        is False
    )
    assert probe.row_gate(admissible=True, rel_err=1e-3, nonzero=True, sign_match=True) is False
    assert probe.row_gate(admissible=True, rel_err=0.0, nonzero=False, sign_match=True) is False
    assert probe.row_gate(admissible=True, rel_err=0.0, nonzero=True, sign_match=False) is False


def test_learnable_zero_cs_is_rejected() -> None:
    """C_s = 0 with requires_grad must be rejected by the step operator (fail-closed)."""
    with pytest.raises(ValueError):
        probe.drag_coefficient(L=12.0, n_steps=2, cs=0.0, want_grad=True)


def test_wall_model_has_no_objective_gradient_path(result: dict) -> None:
    """No wall-law / wall-parameter symbol is reachable from the differentiable drag chain."""
    audit = result["wall_link_audit"]
    assert audit["wall_symbol_hit_count"] == 0
    assert audit["chain_wall_symbol_modules"] == []
    assert audit["objective_wall_param_gradient_paths"] == 0
    # the audit itself must be falsifiable: the same detector fires on the wall-law module
    assert audit["positive_control"]["detector_fires"] is True
    assert audit["positive_control"]["wall_symbol_hit_count"] > 0
    # the chain's differentiable parameter set is geometry-only; wall_method is a BC selector
    assert audit["chain_differentiable_params"] == [
        "r_over_l",
        "sail_scale",
        "fin_scale",
        "l_over_d_mult",
        "nose_len_mult",
        "stern_len_mult",
        "sail_x_mult",
    ]
    assert audit["config_wall_like_fields"] == ["wall_method"]
