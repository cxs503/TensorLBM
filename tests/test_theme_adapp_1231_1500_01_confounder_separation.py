"""Test for T01 AD follow-up: #3978 confounder_separation small-scale validation.

Reads the JSON artifacts from a pre-run of the confounder separation script
and verifies gates A1-A4.
"""

import json
from pathlib import Path

import pytest

WORK_DIR = Path("/tmp/m37511_test")


def load_json(name: str) -> dict:
    """Load a JSON file from the work directory."""
    p = WORK_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    return json.loads(p.read_text())


class TestConfounderSeparationGates:
    """Gates A1-A4 for the confounder separation protocol."""

    def test_a1_baseline_agreement(self):
        """A1: |J_A(x0) - J_B(x0)| <= 1e-9 * max|J|."""
        summary = load_json("summary.json")
        assert summary["A1_baseline_agreement"] is True

    def test_a1b_decomposition_consistency(self):
        """A1b: decomposition consistent with recomputed objectives to <= 1e-12."""
        summary = load_json("summary.json")
        assert summary["A1b_decomposition_consistency"] is True

    def test_a2_ad_vs_fd(self):
        """A2: AD gradient vs centred finite differences max_rel <= 15%."""
        summary = load_json("summary.json")
        assert summary["A2_ad_vs_fd"] is True

    def test_a3_frozen_dominates(self):
        """A3: |delta_field| >= |dJ_B - dJ_C|."""
        summary = load_json("summary.json")
        assert summary["A3_frozen_dominates"] is True

    def test_a4_determinism(self):
        """A4: J_A(x0) and J_A(x0) repeat agree to <= 1e-12."""
        summary = load_json("summary.json")
        assert summary["A4_finite_deterministic"] is True

    def test_summary_all_gates_pass(self):
        """Summary: all gates A1-A4 pass."""
        summary = load_json("summary.json")
        assert summary["A1_baseline_agreement"] is True
        assert summary["A1b_decomposition_consistency"] is True
        assert summary["A2_ad_vs_fd"] is True
        assert summary["A3_frozen_dominates"] is True
        assert summary["A4_finite_deterministic"] is True
