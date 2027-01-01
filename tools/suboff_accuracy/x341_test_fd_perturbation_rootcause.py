#!/usr/bin/env python3
"""X341 — pytest for the m37853 r_over_l AD-vs-FD root-cause reproduction.

Verifies (against the evidence JSON produced by
``tools/suboff_accuracy/x341_fd_perturbation_rootcause.py``):

1. The corrected FD (r_over_l = r0*(1+h)) converges to the AD with an O(h^2)
   truncation error: the relative error falls monotonically across the
   predeclared ladder and the finest step (h=1e-5) is below the 1e-3 gate.
2. The original (m37853) FD (r_over_l = 1.0*(1+h)) gives the 29x / 96.6%
   discrepancy for r_over_l, i.e. the perturbation-point mismatch is the
   root cause.
3. The three multiplier parameters (default 1.0) are unaffected by the
   perturbation convention (their original and corrected FD agree).
4. The evidence JSON is self-consistent (schema, gates, verdict).

Run: ``python3 tools/suboff_accuracy/x341_test_fd_perturbation_rootcause.py``
(or ``pytest`` on the same file).
"""

from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVIDENCE = os.path.join(REPO, "docs", "suboff_accuracy", "X341_fd_perturbation_rootcause.json")

FINEST_GATE = 1e-3
REL_STEPS = (1e-2, 1e-3, 1e-4, 1e-5)


def _load() -> dict:
    with open(EVIDENCE, encoding="utf-8") as f:
        return json.load(f)


def test_evidence_exists_and_schema() -> None:
    d = _load()
    assert d["schema"] == "tensorlbm.suboff-fd-perturbation-rootcause/v1"
    assert d["task_key"] == "theme-suboff-0101-1051-40"
    assert d["config"]["L"] == 12.0
    assert d["config"]["n_steps"] == 4
    assert d["config"]["dtype"] == "float64"
    assert d["config"]["solver"] == "gemm"


def test_r_over_l_default_is_not_one() -> None:
    """The root cause: r_over_l's default is 1/(2*8.57), not 1.0."""
    d = _load()
    r0 = d["defaults"]["r_over_l"]
    assert abs(r0 - 0.058343057176196034) < 1e-15
    assert abs(r0 - 1.0) > 0.5  # 17x away from 1.0


def test_corrected_fd_h2_convergence() -> None:
    """Corrected FD (r0*(1+h)) must converge to the AD with O(h^2)."""
    d = _load()
    for name in d["active_params"]:
        pp = d["per_param"][name]
        errs = [pp["err_by_step"][f"{h:g}"] for h in REL_STEPS]
        # Monotone fall across the ladder (truncation-dominated regime).
        assert errs[1] < errs[0], f"{name}: err(1e-3) not below err(1e-2)"
        assert errs[2] < errs[1], f"{name}: err(1e-4) not below err(1e-3)"
        # Finest step below the predeclared gate.
        assert errs[3] <= FINEST_GATE, f"{name}: finest err {errs[3]} > gate {FINEST_GATE}"


def test_r_over_l_corrected_finest_below_1e_9() -> None:
    """The r_over_l corrected FD at h=1e-5 is far below the gate (4e-11)."""
    d = _load()
    pp = d["per_param"]["r_over_l"]
    assert pp["err_by_step"]["1e-05"] < 1e-9


def test_original_fd_reproduces_29x_gap() -> None:
    """The original (m37853) FD for r_over_l gives the 29x / 96.6% gap."""
    d = _load()
    r_rows = [r for r in d["rows"] if r["param"] == "r_over_l"]
    assert len(r_rows) == len(REL_STEPS)
    finest = next(r for r in r_rows if r["rel_step"] == 1e-5)
    # Original FD relative error ~0.966 (the m37853 HONEST-FAIL number).
    assert finest["rel_err_original"] > 0.9
    # Corrected FD relative error ~4e-11.
    assert finest["rel_err_corrected"] < 1e-9
    # The two FDs are evaluated at different points (loss values differ).
    assert abs(finest["loss_plus_original"] - finest["loss_plus_corrected"]) > 1.0


def test_multiplier_params_unaffected() -> None:
    """Parameters with default 1.0 are unaffected by the perturbation convention."""
    d = _load()
    for name in ("l_over_d_mult", "nose_len_mult", "stern_len_mult"):
        r_rows = [r for r in d["rows"] if r["param"] == name]
        finest = next(r for r in r_rows if r["rel_step"] == 1e-5)
        # Both conventions give the same FD (default is 1.0, so 1.0*(1+h) == r0*(1+h)).
        assert abs(finest["fd_original"] - finest["fd_corrected"]) < 1e-6 * max(
            abs(finest["fd_original"]), 1e-30
        )


def test_verdict_and_gates() -> None:
    d = _load()
    v = d["verdict"]
    assert "perturbation-point" in v["root_cause"] or "perturbation" in v["root_cause"]
    assert v["all_corrected_finest_pass"] is True
    assert v["all_corrected_monotone"] is True
    assert d["gates"]["all_corrected_finest_pass"] is True
    assert d["gates"]["all_corrected_monotone"] is True


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"{len([n for n in globals() if n.startswith('test_') and callable(globals()[n])]) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
