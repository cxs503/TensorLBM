"""SP1-D1b stitch-jump detection and trajectory-comparison tests.

The detector exists to flag a discontinuity introduced by a job stitch in a
per-step scalar series.  These tests pin both directions of the decision:
a synthetic discontinuity must be flagged, and a smooth trajectory must not.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "suboff_accuracy"))
sys.path.insert(0, str(ROOT / "src"))

import sp1_d1b_restart as restart  # noqa: E402


def test_sp1_d1b_stitch_jump_detector_flags_step_amplification() -> None:
    """A 5000x amplitude jump at the stitch boundary is flagged."""
    series = [1.0 + 0.01 * math.sin(i * 0.7) for i in range(20)]
    # the stitched continuation starts at index 12 with a large oscillation
    series[12:] = [v + 5000.0 * (1.0 if (i % 2 == 0) else -1.0) for i, v in enumerate(series[12:], 12)]
    result = restart.stitch_jump_detector(series, stitch_step=12, window=6)
    assert result["valid"] is True
    assert result["jump_detected"] is True
    assert result["jump_ratio"] is not None
    assert result["jump_ratio"] > 50.0


def test_sp1_d1b_stitch_jump_detector_clean_series_not_flagged() -> None:
    """A smooth periodic series with no stitch artifact is not flagged."""
    series = [0.01 * math.sin(i * 0.3) for i in range(40)]
    for stitch in (10, 20, 30):
        result = restart.stitch_jump_detector(series, stitch_step=stitch, window=10)
        assert result["valid"] is True
        assert result["jump_detected"] is False


def test_sp1_d1b_compare_records_reports_first_divergence() -> None:
    """compare_records localises the first differing digest and its amplitude."""
    ref = [
        {"step": s, "digest": f"d{s:02d}", "ke": 1.0 + s, "ct_cv": 0.01 * s,
         "f_max_abs": 2.0 * s, "force_x": 3.0 + s}
        for s in range(1, 7)
    ]
    test = [dict(r) for r in ref]
    # steps 1-3 identical; step 4 diverges in digest and amplitude
    test[3]["digest"] = "diverge"
    test[3]["f_max_abs"] = 8.0 * 4
    test[3]["ke"] = (1.0 + 4) * 1.01
    cmp = restart.compare_records(ref, test)
    assert cmp["matched_steps"] == 6
    assert cmp["bitwise_identical_steps"] == 5
    assert cmp["first_divergence_step"] == 4
    assert cmp["amplitude_ratio_at_divergence"] == (32.0 / 8.0)
    assert cmp["max_rel_diff"]["ke"] > 0.0
    assert cmp["max_rel_diff"]["ct_cv"] == 0.0


def test_sp1_d1b_compare_records_tolerates_suffix_window() -> None:
    """A resumed segment is a suffix of the reference and compares cleanly."""
    ref = [
        {"step": s, "digest": f"d{s:02d}", "ke": 1.0 * s, "ct_cv": 1.0 * s,
         "f_max_abs": 1.0 * s, "force_x": 1.0 * s}
        for s in range(1, 9)
    ]
    test = ref[5:]
    cmp = restart.compare_records(ref, test, tolerate_missing=True)
    assert cmp["matched_steps"] == 3
    assert cmp["step_window"] == [6, 8]
    assert cmp["first_divergence_step"] is None
    assert all(v == 0.0 for v in cmp["max_rel_diff"].values())
