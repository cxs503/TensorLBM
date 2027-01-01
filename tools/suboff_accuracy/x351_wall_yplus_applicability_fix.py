"""X351 fix proposal: wall-model y+ applicability fail-closed gate.

This module contains the minimal fail-closed fix for the y+ applicability
fail-open defect identified by the X351 static audit.

The defect: ``summarize_wall_exchange_yplus`` computes an ``admitted``
verdict (fraction of active wall nodes with y+ inside the declared bounds),
but no solver path branches on it.  The Guo forcing (wall-model application)
is gated only by ``apply_wall_stress`` / ``use_guo``, so the wall model is
applied even when the y+ distribution lies outside the valid range.

The fix: after the y+ summary is computed, check ``admitted``.  If it is
False, raise :class:`WallYPlusApplicabilityError` (fail-closed: the run
stops rather than producing an out-of-bounds wall-model result).

This file is a *proposal* — it does not modify any existing file.  The
counterexample test (``x351_test_wall_yplus_applicability_fix.py``) verifies
that the fix logic is correct and that the current code is fail-open.
"""

from __future__ import annotations

from typing import Any


class WallYPlusApplicabilityError(RuntimeError):
    """Raised when the wall-model y+ applicability check fails (fail-closed)."""

    def __init__(self, y_plus_summary: dict[str, Any]) -> None:
        in_range = y_plus_summary.get("in_range_fraction", float("nan"))
        minimum = y_plus_summary.get("minimum_in_range_fraction", float("nan"))
        lower = y_plus_summary.get("lower_bound_y_plus", float("nan"))
        upper = y_plus_summary.get("upper_bound_y_plus", float("nan"))
        super().__init__(
            "Wall-model y+ applicability check failed (fail-closed): "
            f"in_range_fraction={in_range:.4f} < "
            f"minimum_in_range_fraction={minimum:.4f}. "
            f"Declared y+ bounds: [{lower}, {upper}]. "
            "The wall model was applied outside its valid y+ range. "
            "Refusing to continue."
        )
        self.y_plus_summary = dict(y_plus_summary)


def check_wall_yplus_applicability(
    y_plus_summary: dict[str, Any] | None,
) -> None:
    """Fail-closed gate: raise if the y+ applicability verdict is not admitted.

    Parameters
    ----------
    y_plus_summary:
        The dict returned by
        ``tensorlbm.boundary.wall_exchange_yplus.summarize_wall_exchange_yplus``
        (via ``WallStressDiagnostics.y_plus_summary``).  If ``None`` (no
        active wall nodes), the check is a no-op (nothing to gate).

    Raises
    ------
    WallYPlusApplicabilityError
        If ``y_plus_summary`` is not ``None`` and its ``admitted`` field is
        ``False`` (i.e. the fraction of active wall nodes with y+ inside the
        declared bounds is below ``minimum_in_range_fraction``).
    """
    if y_plus_summary is None:
        return
    admitted = y_plus_summary.get("admitted", True)
    if not admitted:
        raise WallYPlusApplicabilityError(y_plus_summary)


# ---------------------------------------------------------------------------
# Minimal diff (proposal only — not applied to any existing file).
#
# File: src/tensorlbm/boundary/wall_model.py
# Location: immediately after the ``y_plus_summary = (...)`` assignment
#           (around line 1500, inside the ``if return_wall_diagnostics:``
#           block, before the ``diagnostics = WallStressDiagnostics(...)``
#           construction at line 1592).
#
# The diff adds a fail-closed gate that raises if the y+ applicability
# verdict is not admitted.
# ---------------------------------------------------------------------------

FIX_DIFF = """\
--- a/src/tensorlbm/boundary/wall_model.py
+++ b/src/tensorlbm/boundary/wall_model.py
@@ -1500,6 +1500,14 @@
             if active
             else None
         )
+        # X351 fail-closed gate: refuse to continue if the wall-model y+
+        # applicability verdict is not admitted (i.e. the fraction of active
+        # wall nodes with y+ inside the declared bounds is below
+        # minimum_in_range_fraction).  Without this gate the wall model is
+        # applied outside its valid y+ range and the defect is silent.
+        if y_plus_summary is not None and not y_plus_summary.get("admitted", True):
+            from .wall_exchange_yplus import WallYPlusApplicabilityError
+            raise WallYPlusApplicabilityError(y_plus_summary)
         if pressure_gradient_parameter is not None:
             finite_parameter_mask = torch.isfinite(pressure_gradient_parameter) & torch.isfinite(
                 signed_pressure_gradient_parameter
"""

# The fix also requires adding the WallYPlusApplicabilityError class to
# wall_exchange_yplus.py (or importing it from a shared location).  The
# minimal addition to wall_exchange_yplus.py is:
#
#   class WallYPlusApplicabilityError(RuntimeError):
#       """Raised when the wall-model y+ applicability check fails."""
#
# (The full class is defined in this module for the counterexample test.)
