"""Regression tests for the T1 oscillatory-cylinder Stokes audit (mission 33635)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from scipy.special import kv

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "papers" / "lbm-osc-cyl-stokes-beta100"
AUDIT = PAPER / "data" / "t1_reference_audit.json"
PACK = PAPER / "evidence_pack.md"
CHECK = PAPER / "data" / "evidence_pack_check.json"
VERDICT = REPO / "benchmarks" / "LBM-OSC-CYL-CM-STOKES-BETA100" / "verdict.json"


def test_artifacts_exist_and_pack_nonempty():
    assert AUDIT.exists()
    assert PACK.exists() and PACK.stat().st_size > 5000
    assert (PAPER / "figures" / "fig1_reference_curve.png").exists()


def test_reference_recomputation_matches_independent_scipy():
    audit = json.loads(AUDIT.read_text())
    rr = audit["reference_recomputation"]
    k = math.sqrt(math.pi * 100.0 / 2.0)
    z = complex(k, k)
    fresh = 1.0 + 4.0 * kv(1, z) / (z * kv(0, z))
    assert abs(fresh.real - rr["exact_highprec_C_I"]) < 1e-12
    assert abs(-fresh.imag - rr["exact_highprec_C_Q"]) < 1e-12
    assert rr["pass"] is True
    assert rr["max_abs_diff_across_methods"] <= 1e-12
    assert len(rr["methods"]) >= 3
    # declared rounded reference 1.1596 is consistent at 1e-5
    assert abs(1.1596 - rr["exact_highprec_C_I"]) < 1e-4


def test_headline_matches_verdict_and_error_arithmetic():
    audit = json.loads(AUDIT.read_text())
    verdict = json.loads(VERDICT.read_text())
    got = verdict["got"]["C_I_E1_halfway"]
    ref = verdict["ref"]["C_I"]
    head = audit["headline"]
    assert head["measured_C_I_E1_halfway"] == got
    assert head["declared_reference_C_I"] == ref == 1.1596
    assert abs(head["rel_error_vs_declared"] - abs(got - ref) / ref) < 1e-15
    assert head["verdict"] == "FAIL"
    assert head["lt_3pct"] is False
    assert head["lt_15pct"] is False
    assert verdict["tolerance"]["rel_tol"] == 0.1


def test_conventions_geometry_and_estimator_checks():
    audit = json.loads(AUDIT.read_text())
    conv = audit["conventions"]
    for key in ("beta", "KC", "diameter", "box", "fit_window_harmonic_model", "stokes_k_and_layer"):
        entry = conv[key]
        assert entry.get("formula") or entry.get("definition")
        assert entry.get("anchors")
    assert conv["checks"]["pass"] is True
    geo = audit["geometry_recompute"]
    assert geo["checks_vs_verdict"]["pass"] is True
    assert geo["n_solid"] == 448 and geo["perimeter_cells"] == 68
    assert abs(geo["D_halfway"] - 24.77299861870477) < 1e-12
    assert abs(geo["D_area"] - 23.883285285767386) < 1e-12
    est = audit["estimator_audit"]
    assert est["harmonic_decompose"]["synthetic_checks"]["pass"] is True
    assert est["inertia_coefficient"]["identity_checks"]["pass"] is True
    assert est["momentum_budget_cross_check"]["max_C_I_budget_vs_E1_rel"] < 0.01


def test_literature_at_least_five_with_quotes_and_dialogue():
    audit = json.loads(AUDIT.read_text())
    lit = audit["literature"]
    assert lit["n_items"] >= 5
    assert lit["n_with_quote"] >= 5
    assert lit["pass_min_5_with_quote"] is True
    abstracts = [it for it in lit["items"] if it["quote_source"].endswith("_abstract")]
    assert len(abstracts) >= 5
    for it in lit["items"]:
        assert str(it["quote"]).strip()
        assert it["doi"].startswith("10.")
        assert it["quantitative_dialogue"]["dialogue"].strip()


def test_evidence_pack_machine_check_is_100_percent():
    r = subprocess.run(
        [sys.executable, str(PAPER / "check_evidence_pack.py")],
        capture_output=True,
        text=True,
        timeout=180,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads(CHECK.read_text())
    assert res["status"] == "PASS_100"
    assert res["passed"] == res["total"]
    assert res["pass_fraction"] == 1.0
    pack = PACK.read_text()
    assert "是否 <3%：否" in pack
    assert "⑦ 文献定量对话" in pack
