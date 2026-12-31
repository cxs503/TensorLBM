"""Invariant tests for the SP1 artefacts (error budget, prereg, synthesis)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE / ".." / ".."
DOCS = ROOT / "docs" / "suboff_accuracy"
sys.path.insert(0, str(ROOT / "src"))

TITLE = (
    "[锚点=LBM-SUBOFF-BENCH] suboff-acc SP1: synthesis - error budget (source x contribution x "
    "evidence grade x CH verdict), in-container period-2 elimination experiments, confirmation "
    "config decision, prereg, run protocol, compute budget, dispatch list"
)


def _load(name: str) -> dict:
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def test_budget_rows_and_required_fields():
    b = _load("SP1_error_budget.json")
    assert b["n_rows"] >= 10
    assert b["n_rows"] == len(b["rows"])
    ids = [r["id"] for r in b["rows"]]
    assert len(ids) == len(set(ids))
    vocab = set(b["status_vocabulary"])
    for r in b["rows"]:
        for key in (
            "id",
            "source",
            "lanes",
            "files",
            "evidence_grade",
            "ch_verdict",
            "status",
            "quantified",
            "direction",
            "metrics",
        ):
            assert r.get(key) not in (None, "", []), (r["id"], key)
        assert r["status"] in vocab, r["id"]
        assert (r["magnitude_pct"] is None) != ("reason_no_magnitude" not in r), r["id"]
        assert r["evidence_grade"][0] in ("A", "B", "C"), r["id"]


def test_budget_metrics_are_finite_and_sourced():
    b = _load("SP1_error_budget.json")
    for r in b["rows"]:
        for m in r["metrics"]:
            v = m["value"]
            if isinstance(v, float):
                assert math.isfinite(v), (r["id"], m["name"])
            assert m["source_file"] and m["source_path"]
            path = ROOT / m["source_file"]
            if path.suffix in (".json", ".md", ".py") and "src/" not in m["source_file"]:
                assert path.exists(), (r["id"], m["source_file"])


def test_budget_blocked_count_and_blocking_row():
    b = _load("SP1_error_budget.json")
    blocked = [r["id"] for r in b["rows"] if r["status"] == "blocked"]
    assert b["n_blocked"] == len(blocked)
    assert "R01" in blocked
    r01 = next(r for r in b["rows"] if r["id"] == "R01")
    assert "CONFIRMED" in r01["ch_verdict"]
    assert r01["magnitude_pct"] is None


def test_budget_reference_matches_in_repo_transcription():
    b = _load("SP1_error_budget.json")
    results = json.loads((ROOT / "benchmarks/LBM-SUBOFF-BENCH/results.json").read_text(encoding="utf-8"))
    ct = results["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["CT"]
    assert b["target"]["Ct_exp"] == pytest.approx(ct, rel=0, abs=0)
    assert b["target"]["gate_pct"] == 5.0


def test_budget_excludes_refuted_lanes():
    b = _load("SP1_error_budget.json")
    lanes = " ".join(e["lane"] for e in b["excluded_appendix"])
    assert "H6" in lanes and "H7" in lanes
    sources = " ".join(r["source"] + " " + " ".join(r["lanes"]) for r in b["rows"])
    # the void H6 lane may only be mentioned as refuted, never as a row
    assert not any("H6" in r["lanes"] and r["status"] != "blocked" for r in b["rows"])
    assert "H6 (void)" not in sources


def test_prereg_fields_and_blind_interval():
    p = _load("SP1_prereg.json")
    for key in (
        "hypothesis",
        "predicted_sign",
        "predicted_magnitude",
        "distinguishing_experiment",
        "falsification_condition",
        "planned_runs",
        "created_at",
    ):
        assert p.get(key), key
    assert p["created_at"].endswith("Z")
    ref = p["reference_values"]
    assert ref["ct_source_2"] == pytest.approx(ref["ct_from_source_1_wsa_5p998"], rel=1e-12)
    pred = p["confirmation_run"]["blind_prediction"]
    factor = ref["blockage_factor"]
    assert pred["interval"][0] == pytest.approx(0.0030 / factor, rel=1e-12)
    assert pred["interval"][1] == pytest.approx(0.0032, rel=1e-12)
    assert pred["interval_rel_pct"][0] < -20.0 < pred["interval_rel_pct"][1] < 5.0
    assert "1e-3" in " ".join(p["stability_gate"]["criteria"])


def test_prereg_reference_values_against_source_module():
    from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

    p = _load("SP1_prereg.json")
    pt = next(
        x
        for x in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if x.hull_type == "bare_hull" and abs(x.speed_knots - 5.92) < 0.02
    )
    ct = pt.resistance_n / (0.5 * 1000.0 * pt.speed_mps**2 * 5.998)
    assert p["reference_values"]["ct_from_source_1_wsa_5p998"] == pytest.approx(ct, rel=1e-12)


def test_synthesis_title_headline_and_experiments():
    text = (DOCS / "SP1_synthesis.md").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "# " + TITLE
    assert "**HONEST-FAIL**" in text
    for token in ("E0", "E0b", "E1", "E2a", "E3", "E7", "not run", "Pending independent review"):
        assert token in text, token
    assert "1e-3" in text


def test_micro_run_data_files_are_within_size_limits():
    total = 0
    for f in (DOCS / "SP1_data").glob("*.json"):
        size = f.stat().st_size
        assert size <= 2 * 1024 * 1024, f.name
        total += size
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["run"]["wall_s"] <= 120.0, f.name
        assert d["configuration"]["L"] <= 60.0, f.name
    assert total <= 4 * 1024 * 1024
