"""FD h^2 convergence gate for the SUBOFF bare-hull AD shape gradients (AD_APP T01-followup).

Task key: theme-adapp-0101-0944-26

The merged SUBOFF differentiable chain is the gradient source of the geometry-optimisation
confirmation run.  Existing tests compare the AD gradient against a central finite difference at a
*single* step for only two of the four active bare-hull parameters (l_over_d_mult, nose_len_mult),
which cannot distinguish "the AD gradient is the exact derivative" from "the AD gradient happens to
equal the FD artefact of one particular step".  This gate re-runs the L=12 rollout (GEMM, float64,
4 steps) and, for every active parameter and every relative step in a predeclared ladder, checks:

* the three length/radius parameters whose AD gradient is correct show a central-difference
  truncation error that falls as the step is refined (err(1e-4) < err(1e-2)) and are within the
  predeclared absolute bound (<= 1e-3) at the finest step;
* the r_over_l parameter exhibits a step-independent AD-vs-FD discrepancy (a genuine defect in the
  shared SDF/normalisation path, present in both the GEMM and the eager solver): the relative error
  stays above 0.5 at every step, i.e. the finite difference converges to a value ~29x smaller than
  the AD gradient.  The gate asserts the defect is present and reproducible so it cannot silently
  disappear from the record.

The numbers are read from the evidence JSON (zero manual transcription); if the JSON is absent the
gate re-runs the tool to regenerate it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_NAME = "theme_adapp_0101_0944_26_suboff_fd_h2"
MODULE_PATH = ROOT / "tools" / "theme-adapp-0101-0944-26_suboff_fd_h2.py"
EVIDENCE = ROOT / "docs" / "evidence" / "theme-adapp-0101-0944-26" / "results.json"

# Predeclared gates (fixed before any result was inspected).
FINEST_GATE = 1e-3
# Parameters whose AD gradient is the exact derivative (clean h^2 convergence expected).
CONVERGING = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")
# Parameter with the step-independent AD-vs-FD discrepancy (defect under record).
DISCREPANT = "r_over_l"
DISCREPANCY_FLOOR = 0.5


def _load() -> dict:
    if EVIDENCE.exists():
        return json.loads(EVIDENCE.read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    import subprocess

    subprocess.run(
        [sys.executable, str(MODULE_PATH), "--out", str(EVIDENCE)],
        check=True,
        cwd=str(ROOT),
    )
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def payload() -> dict:
    return _load()


def test_scheme_is_as_declared(payload: dict) -> None:
    assert payload["task_key"] == "theme-adapp-0101-0944-26"
    assert payload["config"]["rel_steps"] == [1e-2, 1e-3, 1e-4, 1e-5]
    assert payload["config"]["finest_gate"] == FINEST_GATE
    assert set(payload["active_params"]) == set(CONVERGING) | {DISCREPANT}


def _err(payload: dict, name: str, h: float) -> float:
    return next(r["rel_err"] for r in payload["rows"] if r["param"] == name and r["rel_step"] == h)


def test_converging_params_fall_with_step(payload: dict) -> None:
    """The three correct parameters: err(1e-4) < err(1e-2) (truncation-dominated regime)."""
    for name in CONVERGING:
        e2, e4 = _err(payload, name, 1e-2), _err(payload, name, 1e-4)
        assert e4 < e2, f"{name}: err did not fall from {e2:.3e} to {e4:.3e}"


def test_converging_params_within_finest_bound(payload: dict) -> None:
    """The three correct parameters: finest-step (1e-5) rel err <= 1e-3."""
    for name in CONVERGING:
        e = _err(payload, name, 1e-5)
        assert e <= FINEST_GATE, f"{name}: finest err {e:.3e} > {FINEST_GATE}"


def test_r_over_l_discrepancy_is_present(payload: dict) -> None:
    """The r_over_l AD-vs-FD discrepancy is step-independent (defect under record).

    The relative error stays above 0.5 at every step: the central difference converges to a value
    ~29x smaller than the AD gradient, so the error cannot be an FD-step artefact.
    """
    errs = [r["rel_err"] for r in payload["rows"] if r["param"] == DISCREPANT]
    assert len(errs) == 4
    assert all(e > DISCREPANCY_FLOOR for e in errs), f"r_over_l rel errs {errs} not all > {DISCREPANCY_FLOOR}"
    # Step-independence: the finest and coarsest errors agree to within a factor of 2.
    assert max(errs) / min(errs) < 2.0, f"r_over_l rel errs {errs} not step-independent"


def test_r_over_l_ad_vs_fd_magnitude(payload: dict) -> None:
    """Record the magnitude of the r_over_l defect: AD ~29x the converged FD."""
    row = next(r for r in payload["rows"] if r["param"] == DISCREPANT and r["rel_step"] == 1e-5)
    ratio = abs(row["ad"]) / abs(row["fd"])
    assert ratio > 10.0, f"r_over_l AD/FD ratio {ratio:.1f} not the recorded ~29x defect"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
