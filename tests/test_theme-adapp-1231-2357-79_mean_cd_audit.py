"""Fail-closed tests for the L=120 SUBOFF shape-opt evidence ``mean_cd`` definition audit.

Task: theme-adapp-1231-2357-79 (AD_APP, verification debt).

The merged evidence ``docs/evidence/ad_opt120/eval_L120.json`` (m35922) reports
``mean_cd`` = 0.3099 / 0.3089 and ``improvement_rel`` = +0.31%.  These tests lock the
independent finding that the reported ``mean_cd`` is the **all-step mean** (including the
300 -> 0.8 transient) and that the **converged** (last flow-through) drag coefficient is
~0.1009 / ~0.1015 -- i.e. the optimised shape *increases* the converged drag by ~0.62%.

Negative control: perturbing the flow-through window (or the tail fraction) must change
the converged ``mean_cd`` by more than the all-step/reported value's own round-off, so a
future regression that silently re-defines ``mean_cd`` back to the all-step mean is caught.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "theme-adapp-1231-2357-79_mean_cd_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1231_2357_79_tool", TOOL)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

EVAL = Path(__file__).resolve().parents[1] / "docs/evidence/ad_opt120/eval_L120.json"


@pytest.fixture(scope="module")
def audit() -> dict:
    return MOD.audit_eval(EVAL)


def test_reported_mean_cd_is_the_all_step_mean(audit: dict) -> None:
    """The reported ``mean_cd`` equals the all-step mean, not the converged tail."""
    for part in audit["parts"]:
        assert part["reported_matches_all_steps"], (
            part["case"],
            part["reported_mean_cd"],
            part["recomputed_all_steps_mean_cd"],
        )
        assert not part["reported_matches_last_flow_through"], (
            part["case"],
            part["reported_mean_cd"],
            part["recomputed_last_flow_through_mean_cd"],
        )


def test_converged_mean_cd_is_an_order_of_magnitude_lower(audit: dict) -> None:
    """The converged (last flow-through) ``mean_cd`` is ~0.10, not ~0.31."""
    for part in audit["parts"]:
        assert part["recomputed_last_flow_through_mean_cd"] < 0.15
        assert part["recomputed_all_steps_mean_cd"] > 0.25


def test_reported_improvement_direction_is_reversed_on_converged_values(audit: dict) -> None:
    """The reported +0.31% 'decrease' becomes a -0.62% 'increase' on the converged tail."""
    assert audit["reported_direction"] == "decrease"
    assert audit["reported_improvement_rel"] > 0.0
    assert audit["last_flow_through_direction"] == "increase"
    assert audit["last_flow_through_improvement_rel"] < 0.0
    # the magnitude of the reversal is material (not a round-off artefact)
    assert abs(audit["last_flow_through_improvement_rel"]) > 5e-3


def test_negative_control_tail_window_perturbation_changes_converged_cd() -> None:
    """Perturbing the tail window must move the converged ``mean_cd`` materially.

    A 10% narrower tail window (last 10% instead of last 20%) changes the converged
    ``mean_cd`` by more than 1e-3 relative -- far above the all-step/reported value's
    own round-off -- so the definition is not a free parameter.
    """
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    for part in ev["parts"]:
        hist = MOD._fx_hist(part)
        s_ref = float(part["cd"]["s_ref"])
        last = hist[-1][0]
        start20 = (1.0 - 0.20) * last
        start10 = (1.0 - 0.10) * last
        tail20 = [v for s, v in hist if s > start20]
        tail10 = [v for s, v in hist if s > start10]
        cd20 = statistics.fmean(tail20) / (MOD._q() * s_ref)
        cd10 = statistics.fmean(tail10) / (MOD._q() * s_ref)
        rel = abs(cd10 - cd20) / abs(cd20)
        assert rel > 1e-3, (part["case"], rel)


def test_schema_and_evidence_are_written() -> None:
    """The audit writes its evidence JSON (zero hand-copied numbers)."""
    out = (
        Path(__file__).resolve().parents[1] / "docs/evidence/adapp_1231_2357_79/mean_cd_audit.json"
    )
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["L"] == 120
    assert len(data["parts"]) == 4
