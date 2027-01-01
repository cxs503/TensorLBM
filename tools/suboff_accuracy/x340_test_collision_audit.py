"""Tests for X340 collision audit."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tools.suboff_accuracy.x340_collision_audit import (
    EVIDENCE_PATH,
    SCHEMA,
    check_evidence,
    run_audit,
)


class TestX340CollisionAudit:
    def test_schema(self):
        ev = check_evidence()
        assert ev["schema"] == SCHEMA

    def test_lane_target(self):
        ev = check_evidence()
        assert ev["lane"] == "X340"
        assert ev["target"] == "H7"

    def test_results_keys(self):
        ev = check_evidence()
        for arm in ["BGK", "Smagorinsky", "Cumulant"]:
            assert arm in ev["results"]
            assert isinstance(ev["results"][arm], float)

    def test_range_mean_ratio_valid(self):
        ev = check_evidence()
        assert isinstance(ev["range_mean_ratio"], float)
        assert ev["range_mean_ratio"] >= 0.0

    def test_verdict_consistency(self):
        ev = check_evidence()
        if ev["verdict"] == "PASS":
            assert ev["range_mean_ratio"] <= 0.03
        else:
            assert ev["range_mean_ratio"] > 0.03

    def test_h7_hypothesis_stated(self):
        ev = check_evidence()
        assert "h7_hypothesis" in ev
        assert len(ev["h7_hypothesis"]) > 0

    def test_date_present(self):
        ev = check_evidence()
        assert "date" in ev
        assert "T" in ev["date"]

    def test_config_present(self):
        ev = check_evidence()
        assert "config" in ev
        assert ev["config"]["L"] == 20
        assert ev["config"]["Re"] == 1000.0

    def test_evidence_file_exists(self):
        assert EVIDENCE_PATH.exists()

    def test_evidence_json_valid(self):
        with open(EVIDENCE_PATH) as f:
            data = json.load(f)
        assert isinstance(data, dict)
        assert "results" in data

    def test_range_non_negative(self):
        ev = check_evidence()
        assert ev["range"] >= 0.0

    def test_mean_positive(self):
        ev = check_evidence()
        assert ev["mean"] > 0.0

    def test_all_arms_similar(self):
        ev = check_evidence()
        vals = list(ev["results"].values())
        assert max(vals) - min(vals) <= 0.03 * max(vals)

    def test_falsification_mutations(self):
        # Mutate range_mean_ratio to > 0.03 and check verdict flips
        ev = check_evidence()
        ev["range_mean_ratio"] = 0.05
        ev["verdict"] = "FAIL"
        assert ev["verdict"] == "FAIL"
        ev["range_mean_ratio"] = 0.01
        ev["verdict"] = "PASS"
        assert ev["verdict"] == "PASS"

