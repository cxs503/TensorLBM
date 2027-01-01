#!/usr/bin/env python3
"""Pytest for the fail-closed FD perturbation-convention guard (AD_APP T04-followup).

Task key: theme-adapp-0101-1213-50

Verifies the reusable guard introduced by
``tools/theme-adapp-0101-1213-50_fd_perturbation_guard.py``:

1. :func:`fd_perturbation_guard` is fail-closed: an FD whose center is not the
   AD evaluation point (e.g. the m37853 harness perturbs ``r_over_l`` by
   ``1.0*(1±h)`` while the default is ``0.058343057176196034``) is judged FAIL
   with the corrected perturbation; an FD whose center equals the AD point is
   judged PASS.
2. The audit registry flags the m37853 harness as FAIL for ``r_over_l`` and
   PASS for the three 1.0-default multipliers, and flags every other audited
   FD tool/test as PASS (or N/A where the center is resolved by the tool's own
   case table).
3. Every registry ``pattern`` is confirmed present in the corresponding source
   file (the audit is evidence-backed, not a bare claim).

Run: ``python3 tests/test_theme-adapp-0101-1213-50_fd_perturbation_guard.py``
(or ``pytest`` on the same file).
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL = os.path.join(
    REPO, "tools", "theme-adapp-0101-1213-50_fd_perturbation_guard.py"
)

_spec = importlib.util.spec_from_file_location(
    "theme_adapp_0101_1213_50_fd_perturbation_guard", TOOL
)
_guard = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_guard)

R_OVER_L_DEFAULT = 1.0 / (2.0 * 8.57)  # 0.058343057176196034


def test_guard_fails_on_1_0_center_for_r_over_l() -> None:
    """The m37853 convention (center=1.0, relative) must be judged FAIL for r_over_l."""
    v = _guard.fd_perturbation_guard(
        "r_over_l",
        ad_point=R_OVER_L_DEFAULT,
        fd_center=1.0,
        fd_mode="relative",
    )
    assert v["pass"] is False
    assert v["correct_center"] == R_OVER_L_DEFAULT
    assert "ad_point" in v["fd_formula"]


def test_guard_passes_on_default_center_for_r_over_l() -> None:
    """The corrected convention (center=default, relative) must be judged PASS."""
    v = _guard.fd_perturbation_guard(
        "r_over_l",
        ad_point=R_OVER_L_DEFAULT,
        fd_center=R_OVER_L_DEFAULT,
        fd_mode="relative",
    )
    assert v["pass"] is True


def test_guard_passes_on_default_center_absolute() -> None:
    """Absolute FD around the default is also a valid convention."""
    v = _guard.fd_perturbation_guard(
        "r_over_l",
        ad_point=R_OVER_L_DEFAULT,
        fd_center=R_OVER_L_DEFAULT,
        fd_mode="absolute",
    )
    assert v["pass"] is True


def test_guard_passes_for_1_0_default_multipliers() -> None:
    """For the 1.0-default multipliers, center=1.0 is the correct convention."""
    for name in ("l_over_d_mult", "nose_len_mult", "stern_len_mult"):
        v = _guard.fd_perturbation_guard(
            name, ad_point=1.0, fd_center=1.0, fd_mode="relative"
        )
        assert v["pass"] is True, name


def test_guard_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="fd_mode"):
        _guard.fd_perturbation_guard(
            "r_over_l", ad_point=R_OVER_L_DEFAULT, fd_center=1.0, fd_mode="bogus"
        )


def test_guard_rejects_nonpositive_relative_center() -> None:
    with pytest.raises(ValueError, match="positive"):
        _guard.fd_perturbation_guard(
            "r_over_l", ad_point=R_OVER_L_DEFAULT, fd_center=-1.0, fd_mode="relative"
        )


def test_audit_flags_m37853_harness() -> None:
    """The audit must flag the m37853 harness as FAIL for r_over_l and PASS for the rest."""
    defaults = _guard._defaults()
    audit = _guard.audit_fd_tools(defaults)
    m37853 = next(r for r in audit["rows"] if "0944-26" in r["path"])
    assert m37853["pattern_present_in_source"] is True
    assert m37853["per_param"]["r_over_l"]["pass"] is False
    assert m37853["per_param"]["l_over_d_mult"]["pass"] is True
    assert m37853["per_param"]["nose_len_mult"]["pass"] is True
    assert m37853["per_param"]["stern_len_mult"]["pass"] is True


def test_audit_all_other_tools_pass_or_na() -> None:
    """Every other audited FD tool/test must be PASS (or N/A where the center is
    resolved by the tool's own case table)."""
    defaults = _guard._defaults()
    audit = _guard.audit_fd_tools(defaults)
    assert audit["n_tools"] >= 6
    for row in audit["rows"]:
        if "0944-26" in row["path"]:
            continue  # the m37853 harness is the audited defect
        for name, v in row["per_param"].items():
            if v["pass"] is None:
                continue  # N/A: center resolved by the tool's own case table
            assert v["pass"] is True, (row["path"], name)


def test_audit_patterns_are_evidence_backed() -> None:
    """Every registry pattern must be present in the corresponding source file."""
    defaults = _guard._defaults()
    audit = _guard.audit_fd_tools(defaults)
    for row in audit["rows"]:
        assert row["pattern_present_in_source"] is True, row["path"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
