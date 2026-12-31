"""Tests for X304 (boundary-factor audit of the SP1 period-2 boundary-pump claim).

The suite pins the three properties the audit rests on:

* the single-far-field variant is a one-line source patch that is *effective at run time*
  (far-field applications per step measured as 1 instead of 2);
* the predeclared decision rules behave as registered on synthetic arms (supported /
  falsified / inconclusive, including the clause-level detail);
* ``--check`` is fail-closed: it accepts a consistent evidence bundle and rejects a
  mutated one.

The pinned expectations of the last test come from the archived X299 arm B JSON that is
checked into the repository, not from any X304 run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import x304_boundary_factor as X  # noqa: E402

ROOT = HERE.parent.parent


# --------------------------------------------------------------------------------------
# source patch
# --------------------------------------------------------------------------------------
def test_patch_is_a_single_line_and_keeps_the_first_application():
    patched, src, diff = X.patched_source()
    assert src.count(X.PATCH_PATTERN) == 1
    assert src.count(X.FIRST_OUTER) == 1
    assert patched.count(X.PATCH_PATTERN) == 0
    assert patched.count(X.FIRST_OUTER) == 1
    changed = [line for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
    assert len(changed) == 2
    assert len(patched.splitlines()) == len(src.splitlines())


def test_variant_module_is_a_distinct_module_object():
    prod, patched_flag = X.load_runner(False)
    variant, variant_flag = X.load_runner(True)
    assert patched_flag is False and variant_flag is True
    assert prod is not variant
    assert hasattr(variant, "run_suboff_wallmodel_les")
    assert variant.__package__ == "tensorlbm"


# --------------------------------------------------------------------------------------
# run-time effectiveness of the patch (short smoke runs)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm,expected", [("P1", 1.0), ("P0", 2.0)])
def test_farfield_applications_per_step(tmp_path, arm, expected):
    out = tmp_path / f"arm_{arm}.json"
    payload = X.run_arm(arm, str(out), steps=40, budget_s=60.0, threads=4)
    variant = payload["x304"]
    assert payload["run"]["rc"] == 0
    assert payload["run"]["steps_completed"] == 40
    assert variant["farfield_applications_total"] == int(40 * expected)
    assert variant["farfield_applications_per_step"] == pytest.approx(expected, abs=1e-12)
    assert variant["farfield_applications_expected_per_step"] == expected
    assert any("float64" in entry for entry in variant["dtype_evidence"]["dtype_set"])
    if expected == 1.0:
        assert variant["patch_diff"]
        assert variant["patched_source_sha256"] != variant["runner_source_sha256"]
    else:
        assert variant["patch_diff"] == []
        assert variant["patched_source_sha256"] is None


# --------------------------------------------------------------------------------------
# predeclared decision rules
# --------------------------------------------------------------------------------------
def _metrics(g, amp, steps=X.REQUIRED_STEPS, finite=True):
    return {
        "steps_completed": steps,
        "series_finite": finite,
        "field_ux_late_growth_rate_per_step": g,
        "full_domain_ux_nyquist_max": amp,
    }


def _reference(g=0.0126, amp=4.55e-05):
    return {"B": _metrics(g, amp), "C": _metrics(0.0183, 4.64e-05)}


def test_decide_supported_when_boundary_is_invariant():
    m = {arm: _metrics(0.0126 * f, 4.55e-05 * f) for arm, f in zip(X.ARM_ORDER, (1.0, 1.1, 0.9, 1.5, 1.2))}
    out = X.decide(m, _reference())
    assert out["verdict"] == "supported"
    assert out["suppression_clauses"]["P1"] == {"growth_rate_clause": False, "amplitude_clause": False}
    assert out["invariance_P2"] is True
    assert out["residual_growth_P4"] is True


def test_decide_falsified_when_growth_rate_clause_fires():
    m = {arm: _metrics(g, 4.55e-05) for arm, g in zip(X.ARM_ORDER, (0.0126, -0.0047, -0.0065, 0.0005, 0.0008))}
    out = X.decide(m, _reference())
    assert out["verdict"] == "falsified"
    assert out["suppression_clauses"]["P1"]["growth_rate_clause"] is True
    assert out["suppression_clauses"]["P1"]["amplitude_clause"] is False
    assert out["suppression_clauses"]["P2"]["growth_rate_clause"] is True


def test_decide_falsified_when_amplitude_clause_fires():
    m = {arm: _metrics(0.0126, amp) for arm, amp in zip(X.ARM_ORDER, (4.55e-05, 4.0e-06, 4.0e-06, 2.5e-04, 7.5e-03))}
    out = X.decide(m, _reference())
    assert out["verdict"] == "falsified"
    assert out["suppression_clauses"]["P1"]["amplitude_clause"] is True
    assert out["suppression_clauses"]["P1"]["growth_rate_clause"] is False


def test_decide_inconclusive_on_incomplete_or_truncated_arms():
    m = {arm: _metrics(0.0126, 4.55e-05) for arm in X.ARM_ORDER}
    del m["P4"]
    assert X.decide(m, _reference())["verdict"] == "inconclusive"
    m = {arm: _metrics(0.0126, 4.55e-05) for arm in X.ARM_ORDER}
    m["P2"]["steps_completed"] = 500
    assert X.decide(m, _reference())["verdict"] == "inconclusive"
    m = {arm: _metrics(0.0126, 4.55e-05) for arm in X.ARM_ORDER}
    m["P1"]["series_finite"] = False
    assert X.decide(m, _reference())["verdict"] == "inconclusive"


def test_decide_inconclusive_when_baseline_does_not_reproduce():
    m = {arm: _metrics(0.05, 4.55e-05) for arm in X.ARM_ORDER}
    out = X.decide(m, _reference())
    assert out["verdict"] == "inconclusive"
    assert out["reproduction_ok"] is False


def test_decide_narrowed_to_geometry():
    m = {arm: _metrics(g, 4.55e-05) for arm, g in zip(X.ARM_ORDER, (0.0126, 0.012, 0.011, 0.0, -0.001))}
    out = X.decide(m, _reference())
    assert out["verdict"] == "falsified_narrowed_to_geometry"


# --------------------------------------------------------------------------------------
# metrics + fail-closed check
# --------------------------------------------------------------------------------------
def test_extract_metrics_pins_the_archived_x299_arm_b():
    payload = json.loads((ROOT / X.X299_REFERENCE_ARMS["B"]).read_text(encoding="utf-8"))
    m = X.extract_metrics(payload)
    assert m["steps_completed"] == 600
    assert m["field_ux_late_growth_rate_per_step"] == pytest.approx(0.012598767597522173, rel=1e-12)
    assert m["full_domain_ux_nyquist_max"] == pytest.approx(4.551322927333201e-05, rel=1e-12)
    assert m["full_domain_ux_nyquist_argmax_zyx"] == [10, 10, 28]
    assert len(m["field_ux_mode_rms_per_block"]) == 15


def _synthetic_arm(tmp_path: Path, arm: str, g: float, amp: float, steps: int = 600) -> Path:
    rms = [1e-6 * (i + 1) for i in range(15)]
    payload = {
        "schema": "suboff-accuracy/sp1-micro/v1",
        "configuration": {
            "L": 20.0,
            "cells_total": 16000,
            "re": 5.0e5,
            "ma": 0.1,
            "collision_kernel": "bgk_smag",
            "wall_law": "reichardt",
            "wall_mode": "wall_model_slip",
            "solid_handling": "marine_bounce",
            "threads": 16,
            "steps_requested": steps,
            "flow_through_steps": 692.8,
            "precision": "fp32",
        },
        "run": {"steps_completed": steps, "rc": 0, "s_per_step": 0.15, "wall_s": 90.0},
        "series": {"ct_cv": [1e-3 + 1e-6 * (i % 2) for i in range(steps)], "ke_roi": [1.0] * steps},
        "analysis": {
            "roi_field": {
                "ux": {
                    "blocks": {
                        "block": 40,
                        "n_blocks": 15,
                        "late_growth_rate_per_step": g,
                        "late_growth_r2": 0.9,
                        "mode_rms_per_block": rms,
                        "mode_max_per_block": [10.0 * v for v in rms],
                    }
                }
            },
            "full_domain_nyquist": {
                "ux": {
                    "max_nyquist_amplitude_fluid": amp,
                    "far_field": {"max_nyquist_amplitude": amp, "rms_nyquist_amplitude": amp / 10},
                    "near_wall": {"max_nyquist_amplitude": amp / 2},
                    "argmax_zyx": [1, 2, 3],
                }
            },
            "gate": {"full_window": {"label": "nonstationary"}},
        },
        "generated_utc": "2026-12-31T16:00:00Z",
        "x304": {
            "farfield_applications_per_step": 1.0 if X.ARMS[arm]["single_outer"] else 2.0,
            "farfield_applications_expected_per_step": 1 if X.ARMS[arm]["single_outer"] else 2,
            "runner_source_sha256": X._sha256(X.runner_path().read_text(encoding="utf-8")),
        },
    }
    path = tmp_path / f"X304_arm_{arm}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_check_accepts_a_consistent_bundle_and_rejects_mutations(tmp_path):
    arm_paths = {
        arm: str(_synthetic_arm(tmp_path, arm, 0.0126, 4.55e-05)) for arm in X.ARM_ORDER
    }
    reference_paths = {
        key: str(ROOT / rel) for key, rel in X.X299_REFERENCE_ARMS.items()
    }
    arms = {arm: X.load_arm(path) for arm, path in arm_paths.items()}
    reference = {key: X.load_arm(path) for key, path in reference_paths.items()}
    evidence = X.build_comparison(arms, reference)
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=1), encoding="utf-8")
    assert X.check(evidence_path, arm_paths, reference_paths) == []

    mutated = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["decision"]["verdict"] != "inconclusive"
    mutated["decision"]["verdict"] = "inconclusive"
    evidence_path.write_text(json.dumps(mutated), encoding="utf-8")
    problems = X.check(evidence_path, arm_paths, reference_paths)
    assert any("verdict" in problem for problem in problems)

    mutated = json.loads(evidence_path.read_text(encoding="utf-8"))
    mutated["decision"]["verdict"] = evidence["decision"]["verdict"]
    mutated["arms"]["P1"]["field_ux_late_growth_rate_per_step"] = 0.5
    evidence_path.write_text(json.dumps(mutated), encoding="utf-8")
    problems = X.check(evidence_path, arm_paths, reference_paths)
    assert any("P1" in problem for problem in problems)


def test_check_rejects_an_arm_with_the_wrong_farfield_count(tmp_path):
    arm_paths = {
        arm: str(_synthetic_arm(tmp_path, arm, 0.0126, 4.55e-05)) for arm in X.ARM_ORDER
    }
    reference_paths = {key: str(ROOT / rel) for key, rel in X.X299_REFERENCE_ARMS.items()}
    arms = {arm: X.load_arm(path) for arm, path in arm_paths.items()}
    reference = {key: X.load_arm(path) for key, path in reference_paths.items()}
    evidence = X.build_comparison(arms, reference)
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=1), encoding="utf-8")
    tampered = json.loads(Path(arm_paths["P1"]).read_text(encoding="utf-8"))
    tampered["x304"]["farfield_applications_per_step"] = 2.0
    Path(arm_paths["P1"]).write_text(json.dumps(tampered), encoding="utf-8")
    problems = X.check(evidence_path, arm_paths, reference_paths)
    assert any("far-field applications" in problem for problem in problems)
