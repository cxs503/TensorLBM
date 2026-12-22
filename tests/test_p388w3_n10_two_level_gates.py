"""p388w3-n10: acceptance-criterion tests for the two-level (2:1) static
local refinement of TensorLBM (D2Q9).

These tests bind the campaign node's machine acceptance criteria to the
independent capability gates of :mod:`tensorlbm.two_level_gates` at reduced
cost (small step counts / resolutions) so that the mapping

    mass_flux_residual  <= 1e-12   (conservation gate)
    poiseuille_error    <= 1e-2    (poiseuille gate)
    reflection_coeff    <= 1e-2    (reflection gate)
    convergence_order   >= 1.8     (order gate)
    C_D_error           <= 2e-2    (cylinder gate, full cost in the suite)

is covered by CI.  The full-cost numbers live in the campaign artifact
``artifacts/p388w3_n10_gates.json`` produced by
``benchmarks/two_level_static_refinement/p388w3_n10_two_level_gates.py``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_campaign_script():
    spec = importlib.util.spec_from_file_location(
        "p388w3_n10_two_level_gates",
        ROOT / "benchmarks" / "two_level_static_refinement" / "p388w3_n10_two_level_gates.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_conservation_gate_mass_flux_residual() -> None:
    """(a) composite mass bookkeeping must close to round-off (<= 1e-12)."""
    from tensorlbm.two_level_gates import gate_conservation

    out = gate_conservation(shape=(32, 32), steps=60)
    assert out["mass_residual_relative"] <= 1.0e-12
    assert out["passed"]


def test_poiseuille_gate_profile_error() -> None:
    """(b) refined band must reproduce the analytic profile to <= 1%."""
    from tensorlbm.two_level_gates import gate_poiseuille

    out = gate_poiseuille(steps=1200)
    assert out["profile_error_two_level"] <= 0.01
    assert out["passed"]


def test_reflection_gate_spurious_acoustic_reflection() -> None:
    """(c) spurious acoustic reflection of the 2:1 interface must be <= 1%."""
    from tensorlbm.two_level_gates import gate_reflection

    out = gate_reflection(steps=120, sigma_values=(4.0,))
    assert out["worst_reflection_coefficient"] <= 0.01
    assert out["passed"]


def test_order_gate_richardson_observed_order() -> None:
    """(d) Richardson observed order of the composite must be >= 1.8."""
    from tensorlbm.two_level_gates import gate_order

    out = gate_order(resolutions=(16, 32, 64))
    assert math.isfinite(out["observed_order"])
    assert out["observed_order"] >= 1.8
    assert out["passed"]


def test_negative_controls_fail_when_broken() -> None:
    """A gate that cannot fail is void: broken operators must break it."""
    from tensorlbm.two_level_gates import gate_negative_controls

    out = gate_negative_controls(steps=120)
    assert out["no_reflux_fails_mass_gate"]
    assert out["wrong_neq_scale_is_worse"]
    assert out["passed"]


@pytest.mark.slow
def test_cylinder_gate_drag_cross_check() -> None:
    """(e) refined-wake C_D must cross-check the uniform fine grid to <= 2%.

    Full-cost gate; run with ``pytest -m slow`` or the campaign script.
    """
    from tensorlbm.two_level_gates import gate_cylinder

    out = gate_cylinder(steps=12000)
    assert out["c_d_error_two_level"] <= 0.02
    assert out["passed"]


def test_acceptance_mapping_keys() -> None:
    """The campaign script must expose exactly the acceptance keys."""
    mod = _load_campaign_script()
    assert set(mod.ACCEPTANCE) == {
        "mass_flux_residual",
        "poiseuille_error",
        "reflection_coeff",
        "convergence_order",
        "C_D_error",
    }
    assert mod.ACCEPTANCE["mass_flux_residual"]["limit"] == 1.0e-12
    assert mod.ACCEPTANCE["poiseuille_error"]["limit"] == 0.01
    assert mod.ACCEPTANCE["reflection_coeff"]["limit"] == 0.01
    assert mod.ACCEPTANCE["convergence_order"]["limit"] == 1.8
    assert mod.ACCEPTANCE["C_D_error"]["limit"] == 0.02
    # the artifact (if present) must carry the same keys
    art = ROOT / "artifacts" / "p388w3_n10_gates.json"
    if art.exists():
        payload = json.loads(art.read_text())
        assert set(payload["acceptance"]) == set(mod.ACCEPTANCE)


def test_fast_mode_writes_unqualified_acceptance(monkeypatch, tmp_path: Path) -> None:
    """The documented ``--fast`` command must write a valid pending verdict."""
    mod = _load_campaign_script()
    for name in (
        "gate_conservation",
        "gate_poiseuille",
        "gate_reflection",
        "gate_order",
        "gate_negative_controls",
    ):
        monkeypatch.setattr(mod, name, lambda **_kwargs: {"passed": True})

    out = tmp_path / "fast.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p388w3_n10_two_level_gates.py",
            "--fast",
            "--no-figures",
            "--out",
            str(out),
        ],
    )
    assert mod.main() == 0

    payload = json.loads(out.read_text())
    assert payload["all_passed"] is None
    assert set(payload["acceptance"]) == set(mod.ACCEPTANCE)
    for key, spec in mod.ACCEPTANCE.items():
        row = payload["acceptance"][key]
        assert row == {
            "value": None,
            "criterion": f"{key} {spec['op']} {spec['limit']}",
            "passed": None,
        }
