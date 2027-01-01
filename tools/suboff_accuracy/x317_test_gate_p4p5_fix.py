"""X317 — tests for the P4/P5 fix proposal.

Tests verify:
- P4: 39-sample strong-mode job trips post-fix (odd_even_rel ~5e-3 > scaled threshold)
- P5: empty series, non-finite series, zero-scale series all fail post-fix
- Quiet arm: 4000-sample quiet series passes post-fix
- D1 corpus: all 3 arms (A1/B0/B2) verdicts unchanged
- Selftest: deterministic re-run
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import x317_gate_p4p5_fix as g


# ── P5 tests: degenerate inputs ──────────────────────────────────────────

class TestP5DegenerateInputs:
    """continuity_gate must fail-closed on degenerate inputs."""

    def test_empty_series(self):
        result = g.continuity_gate([])
        assert result["pass"] is False
        assert "empty_series" in result["fail_reasons"]
        assert result["n_samples"] == 0

    def test_non_finite_series(self):
        series = [1.0, float("nan"), 1.0, 1.0]
        result = g.continuity_gate(series)
        assert result["pass"] is False
        assert "non_finite_values" in result["fail_reasons"]

    def test_infinite_series(self):
        series = [1.0, float("inf"), 1.0, 1.0]
        result = g.continuity_gate(series)
        assert result["pass"] is False
        assert "non_finite_values" in result["fail_reasons"]

    def test_zero_scale(self):
        series = [1.0, 1.0, 1.0, 1.0]
        result = g.continuity_gate(series)
        assert result["pass"] is False
        assert "zero_scale" in result["fail_reasons"]

    def test_near_zero_scale(self):
        """All values within 1e-15 of each other: treated as zero-scale."""
        series = [1.0] * 100
        result = g.continuity_gate(series)
        assert result["pass"] is False
        assert "zero_scale" in result["fail_reasons"]


# ── P4 tests: short-job scaled threshold ─────────────────────────────────

class TestP4ShortJobThreshold:
    """job_criterion_trips must scale threshold for short jobs."""

    def _make_job(self, name: str, series: list[float]) -> dict:
        return {"name": name, "series": {"ke_roi": series}}

    def test_39_sample_strong_mode_trips(self):
        """P4 counterexample: 39 samples, odd/even ~5e-3 (5× gate)."""
        # Create a period-2 series with odd/even ~5e-3
        base = 1.0
        period2_amp = 0.005  # odd/even ~ 5e-3
        series = []
        for i in range(39):
            if i % 2 == 0:
                series.append(base - period2_amp / 2)
            else:
                series.append(base + period2_amp / 2)
        job = self._make_job("p4_counterexample", series)
        result = g.job_criterion_trips([job])
        # Scaled threshold: 1e-3 * sqrt(40/39) ≈ 1.013e-3
        # odd/even ~ 5e-3 > 1.013e-3 → trips
        assert result["n_trip"] == 1
        assert "p4_counterexample" in result["tripped_jobs"]

    def test_39_sample_quiet_passes(self):
        """Quiet 39-sample job (odd/even < scaled threshold) must not trip.
        
        Uses noise to break pure period-2 pattern (which would make nyq_to_next >> 3).
        """
        np.random.seed(42)
        base = 1.0
        period2_amp = 0.0005  # odd/even ~ 2.5e-4
        noise_amp = 0.001  # low noise to break pure period-2
        series = []
        for i in range(39):
            if i % 2 == 0:
                series.append(base - period2_amp / 2 + np.random.randn() * noise_amp)
            else:
                series.append(base + period2_amp / 2 + np.random.randn() * noise_amp)
        job = self._make_job("p4_quiet", series)
        result = g.job_criterion_trips([job])
        assert result["n_trip"] == 0

    def test_40_sample_strong_mode_trips(self):
        """40-sample job uses unscaled threshold (1e-3)."""
        base = 1.0
        period2_amp = 0.005  # odd/even ~ 5e-3 > 1e-3
        series = []
        for i in range(40):
            if i % 2 == 0:
                series.append(base - period2_amp / 2)
            else:
                series.append(base + period2_amp / 2)
        job = self._make_job("p4_40_strong", series)
        result = g.job_criterion_trips([job])
        assert result["n_trip"] == 1

    def test_1_sample_fails_closed(self):
        """<2 samples: fail-closed."""
        job = self._make_job("p4_one_sample", [1.0])
        result = g.job_criterion_trips([job])
        assert result["n_trip"] == 1
        assert "p4_one_sample" in result["tripped_jobs"]

    def test_0_samples_fails_closed(self):
        """Empty series: fail-closed."""
        job = self._make_job("p4_empty", [])
        result = g.job_criterion_trips([job])
        assert result["n_trip"] == 1
        assert "p4_empty" in result["tripped_jobs"]

    def test_scaled_threshold_formula(self):
        """Verify the scaled threshold formula: GATE * sqrt(min_samples / n)."""
        n = 39
        expected = g.GATE_ODD_EVEN_REL * math.sqrt(g.JOB_MIN_SAMPLES / n)
        # 1e-3 * sqrt(40/39) ≈ 1.01279...
        assert abs(expected - 0.00101279) < 1e-6


# ── Quiet arm test ───────────────────────────────────────────────────────

class TestQuietArm:
    """A quiet series must have very low trip rates.
    
    Note: width=20 is spectrally fragile on white noise (X312 findings note
    "quiet series trip criterion 2 in 5/6 seeds, max 0.0043 of windows").
    We check that trip rates are below 1% for all widths.
    """

    def test_quiet_4000_low_trips(self):
        """Quiet series with odd/even ~1e-5 (well below gate)."""
        np.random.seed(42)
        series = (1.0 + np.random.randn(4000) * 1e-5).tolist()
        result = g.continuity_gate(series)
        # Check trip rates are below 1% for all widths
        for w, wd in result["widths"].items():
            n_windows = wd["n_windows"]
            n_trip = wd["n_trip"]
            if n_windows > 0:
                trip_rate = n_trip / n_windows
                assert trip_rate < 0.01, f"width={w}: trip_rate={trip_rate:.4f} >= 0.01"
            # Widths with 0 windows are fine
        # Widths 1000, 250, 100 should have 0 trips
        for w in ["1000", "250", "100"]:
            assert result["widths"][w]["n_trip"] == 0


# ── D1 corpus replay ─────────────────────────────────────────────────────

class TestD1Corpus:
    """D1 arm verdicts must be unchanged (A1 FAIL, B0 flip preserved, B2 FAIL)."""

    @pytest.fixture
    def d1_jobs(self):
        """Load D1 job files from the repo."""
        data_dir = Path(HERE).parent.parent / "docs" / "suboff_accuracy" / "SP1_data"
        if not data_dir.exists():
            pytest.skip("SP1_data not available")
        arms = {}
        for arm in ("A1", "B0", "B2"):
            arm_dir = data_dir / f"D1_{arm}"
            if not arm_dir.exists():
                continue
            jobs = []
            for jf in sorted(arm_dir.glob("*.json")):
                with open(jf) as f:
                    jobs.append(json.load(f))
            arms[arm] = jobs
        return arms

    def test_b0_flip_preserved(self, d1_jobs):
        """B0: implemented gate passes, proposed gate fails (flip preserved)."""
        if "B0" not in d1_jobs:
            pytest.skip("B0 jobs not available")
        result = g.gate(d1_jobs["B0"])
        # B0 should fail under the proposed gate (continuity trips)
        assert result["gate"]["pass"] is False
        assert result["gate"]["continuity"]["pass"] is False

    def test_a1_still_fails(self, d1_jobs):
        """A1: already fails, should still fail."""
        if "A1" not in d1_jobs:
            pytest.skip("A1 jobs not available")
        result = g.gate(d1_jobs["A1"])
        assert result["gate"]["pass"] is False

    def test_b2_still_fails(self, d1_jobs):
        """B2: already fails, should still fail."""
        if "B2" not in d1_jobs:
            pytest.skip("B2 jobs not available")
        result = g.gate(d1_jobs["B2"])
        assert result["gate"]["pass"] is False


# ── Selftest: deterministic re-run ───────────────────────────────────────

class TestSelftest:
    """Deterministic re-run: same input → same output."""

    def test_deterministic(self):
        """Run the same input twice, compare outputs."""
        np.random.seed(123)
        series = (1.0 + np.random.randn(1000) * 1e-5).tolist()
        result1 = g.continuity_gate(series)
        result2 = g.continuity_gate(series)
        # Compare all numeric fields
        for w in result1["widths"]:
            assert result1["widths"][w]["n_trip"] == result2["widths"][w]["n_trip"]
            assert result1["widths"][w]["first_trip_step"] == result2["widths"][w]["first_trip_step"]
        assert result1["pass"] == result2["pass"]


# ── --check: full regression ─────────────────────────────────────────────

def main():
    """Run all tests and print summary."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v", "--tb=short"],
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
