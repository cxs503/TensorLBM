"""X351 counterexample test: wall-model y+ applicability fail-closed fix.

Verifies:
1. The fix logic (``check_wall_yplus_applicability``) raises
   ``WallYPlusApplicabilityError`` when the y+ applicability verdict is not
   admitted (fail-closed).
2. The fix logic is a no-op when the verdict is admitted or when there are
   no active wall nodes (``y_plus_summary is None``).
3. The current production code is fail-open: the ``admitted`` field produced
   by ``summarize_wall_exchange_yplus`` is not consumed as a gate before the
   Guo forcing (reproduces the X351 static-audit code-gate finding).
4. The four archived benchmark records exhibit the fail-open signature
   (y+ out of bounds AND ``maximum_rejected_fraction == 0.0``).

No solver is run.  No reference value is invented.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "suboff_accuracy"))

from x351_wall_yplus_applicability_fix import (  # noqa: E402
    FIX_DIFF,
    WallYPlusApplicabilityError,
    check_wall_yplus_applicability,
)


# ---------------------------------------------------------------------------
# 1. Fix logic: fail-closed gate.
# ---------------------------------------------------------------------------


def test_fix_raises_when_not_admitted() -> None:
    """The fix must raise when the y+ applicability verdict is not admitted."""
    y_plus_summary = {
        "admitted": False,
        "in_range_fraction": 0.42,
        "minimum_in_range_fraction": 0.9,
        "lower_bound_y_plus": 30.0,
        "upper_bound_y_plus": 5000.0,
        "finite_samples": 100,
        "requested_samples": 100,
    }
    with pytest.raises(WallYPlusApplicabilityError) as exc_info:
        check_wall_yplus_applicability(y_plus_summary)
    msg = str(exc_info.value)
    assert "fail-closed" in msg
    assert "0.4200" in msg  # in_range_fraction formatted to 4 decimals
    assert "0.9000" in msg  # minimum_in_range_fraction formatted to 4 decimals
    # The exception carries the summary for post-mortem.
    assert exc_info.value.y_plus_summary["admitted"] is False


def test_fix_noop_when_admitted() -> None:
    """The fix must not raise when the y+ applicability verdict is admitted."""
    y_plus_summary = {
        "admitted": True,
        "in_range_fraction": 0.95,
        "minimum_in_range_fraction": 0.9,
        "lower_bound_y_plus": 30.0,
        "upper_bound_y_plus": 5000.0,
    }
    # Must not raise.
    check_wall_yplus_applicability(y_plus_summary)


def test_fix_noop_when_no_active_nodes() -> None:
    """The fix must not raise when there are no active wall nodes (None)."""
    check_wall_yplus_applicability(None)


def test_fix_defaults_to_admitted_when_field_missing() -> None:
    """If the ``admitted`` field is missing, the fix defaults to admitted
    (backward-compatible with older diagnostics that lack the field)."""
    y_plus_summary = {
        "in_range_fraction": 0.95,
        "minimum_in_range_fraction": 0.9,
    }
    # Must not raise (admitted defaults to True).
    check_wall_yplus_applicability(y_plus_summary)


# ---------------------------------------------------------------------------
# 2. Current production code is fail-open.
# ---------------------------------------------------------------------------


def test_current_code_is_fail_open() -> None:
    """The ``admitted`` field is computed but not consumed as a gate before
    the Guo forcing in the current production code."""
    wall_model = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_model.py"
    assert wall_model.exists(), "wall_model.py not found"
    lines = wall_model.read_text(encoding="utf-8").splitlines()

    # Find the Guo forcing gate line.
    guo_gate_idx = None
    for i, ln in enumerate(lines):
        if ln.strip() == "if apply_wall_stress:":
            guo_gate_idx = i
            break
    assert guo_gate_idx is not None, "if apply_wall_stress: not found"

    # Scan from the top of the file to the Guo forcing gate and look for an
    # ``admitted`` check.  If none is found, the current code is fail-open.
    prefix = lines[:guo_gate_idx]
    import re

    admitted_gate = any(
        re.match(r"^if\s+(not\s+)?\w*\.?admitted\b", ln.strip()) for ln in prefix
    )
    assert not admitted_gate, (
        "Expected the current production code to be fail-open (no admitted "
        "gate before the Guo forcing), but an admitted gate was found."
    )


def test_admitted_field_is_computed() -> None:
    """The ``admitted`` field is computed by summarize_wall_exchange_yplus."""
    yplus_mod = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_exchange_yplus.py"
    assert yplus_mod.exists(), "wall_exchange_yplus.py not found"
    text = yplus_mod.read_text(encoding="utf-8")
    assert "admitted=(" in text, "admitted= not found in wall_exchange_yplus.py"


# ---------------------------------------------------------------------------
# 3. Archived records exhibit the fail-open signature.
# ---------------------------------------------------------------------------


def test_archived_records_fail_open_signature() -> None:
    """All four archived benchmark records show y+ out of bounds while
    maximum_rejected_fraction == 0.0 (the fail-open signature)."""
    runs_dir = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
    run_ids = ("S0-A1", "S0-A1-G0", "S0-A3", "S0-A5")
    n_fail_open = 0
    for run_id in run_ids:
        path = runs_dir / f"{run_id}.json"
        assert path.exists(), f"archived record not found: {path}"
        with path.open(encoding="utf-8") as fh:
            doc = json.load(fh)
        cfg = doc.get("configuration", {})
        res = doc.get("result", {})
        wsa = res.get("wall_stress_applicability", {})
        yb = cfg.get("y_plus_bounds")
        assert isinstance(yb, (list, tuple)) and len(yb) == 2, (
            f"{run_id}: y_plus_bounds missing or malformed"
        )
        lower, upper = float(yb[0]), float(yb[1])
        y_min = wsa.get("y_plus_min")
        y_max = wsa.get("y_plus_max")
        max_rej = wsa.get("maximum_rejected_fraction")
        below = y_min is not None and y_min < lower
        above = y_max is not None and y_max > upper
        out_of_bounds = bool(below or above)
        fail_open = out_of_bounds and (max_rej == 0.0)
        if fail_open:
            n_fail_open += 1
    assert n_fail_open == len(run_ids), (
        f"Expected all {len(run_ids)} archived records to exhibit the "
        f"fail-open signature, but only {n_fail_open} did."
    )


# ---------------------------------------------------------------------------
# 4. The fix diff is well-formed.
# ---------------------------------------------------------------------------


def test_fix_diff_is_well_formed() -> None:
    """The proposed fix diff is a unified diff that adds the fail-closed gate."""
    assert FIX_DIFF.startswith("--- a/src/tensorlbm/boundary/wall_model.py")
    assert "+++ b/src/tensorlbm/boundary/wall_model.py" in FIX_DIFF
    assert "WallYPlusApplicabilityError" in FIX_DIFF
    assert "admitted" in FIX_DIFF
    # The diff must add a raise statement.
    assert "raise WallYPlusApplicabilityError" in FIX_DIFF


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
