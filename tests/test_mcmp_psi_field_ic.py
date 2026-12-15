"""Regression test for the m32290 root cause (benchmark LBM-SC-MCMP-PSI-FIELD).

Root cause (round 1, m32213): the case used a *symmetric* initial condition
(``rho1_in == rho2_in`` and ``rho1_out == rho2_out``).  That state is an exact
invariant of the two-component Shan-Chen (MCMP) dynamics: when ``psi1 == psi2``
pointwise the pair forces are identical (``F1 == F2``) and the two components
evolve in lock-step, so **no phase separation can ever develop from it, for any
``G_12``** -- the droplet simply relaxes as a single uniform mixture.  The fix
is a broken-symmetry IC (droplet = component-1 rich, bath = component-2 rich).

R3 update (m32316): the IC is now the coexistence values (total ~1.0), not the
spec's high-density target (total 5.0/1.0).  The broken-symmetry requirement
remains: the droplet must be component-1 rich and the bath must be
component-2 rich.

``test_make_ic_breaks_component_symmetry`` is the regression gate: it fails on
the pre-fix code (no ``make_ic`` / symmetric IC) and passes on the post-fix
code.  ``test_symmetric_ic_is_invariant`` demonstrates the underlying physics
with a short run at a coupling above the phase-separation threshold.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest  # noqa: F401  (marks the file as a test module)

_REPO = Path(__file__).resolve().parents[1]
_RUN_PY = _REPO / "benchmarks" / "LBM-SC-MCMP-PSI-FIELD" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("sc_mcmp_psi_field_run", _RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_import_preserves_grad_mode():
    import torch

    with torch.enable_grad():
        _load_run_module()
        assert torch.is_grad_enabled()


def test_make_ic_breaks_component_symmetry():
    """The case IC must break the component-exchange symmetry (the fix).

    R3: the IC is the coexistence values (total ~1.0), not the spec's
    high-density target (total 5.0/1.0).
    """
    run = _load_run_module()
    ic = run.make_ic()
    # droplet is comp1-rich, bath is comp2-rich
    assert ic["rho1_in"] > ic["rho2_in"], "droplet must be comp1-rich"
    assert ic["rho2_out"] > ic["rho1_out"], "bath must be comp2-rich"
    # total densities are ~1.0 (coexistence), not 5.0/1.0 (single-component)
    rho_tot_in = ic["rho1_in"] + ic["rho2_in"]
    rho_tot_out = ic["rho1_out"] + ic["rho2_out"]
    assert abs(rho_tot_in - 1.0) < 0.1, f"rho_tot_in={rho_tot_in} must be ~1.0 (coexistence)"
    assert abs(rho_tot_out - 1.0) < 0.1, f"rho_tot_out={rho_tot_out} must be ~1.0 (coexistence)"
    # every component density strictly positive (the force kernel divides by it)
    for k, v in ic.items():
        assert v > 0.0, f"{k} must be > 0, got {v}"


def test_symmetric_ic_is_invariant():
    """Physics gate: a symmetric IC never separates (the bug); a broken-symmetry
    IC does, at a coupling above the phase-separation threshold (G_12=-2.5)."""
    from tensorlbm.mcmp_verification import simulate_static_droplet

    def contrast(r: dict) -> float:
        rho1 = r["rho1"]
        c = r["n"] // 2
        r1_in = float(rho1[c - 2 : c + 2, c - 2 : c + 2].mean())
        r1_out = float(rho1[0:4, 0:4].mean())
        return abs(r1_in - r1_out)

    common = dict(
        G_12=-2.5,
        n=48,
        radius_init=14.0,
        steps=2500,
        tau1=1.0,
        tau2=1.0,
        u_eq="mixture",
        interface_width=4.0,
        stop_tol=1e-3,
        check_every=500,
        device="cpu",
    )
    sym = simulate_static_droplet(rho1_in=0.5, rho2_in=0.5, rho1_out=0.5, rho2_out=0.5, **common)
    brk = simulate_static_droplet(rho1_in=0.9, rho2_in=0.1, rho1_out=0.1, rho2_out=0.9, **common)
    assert contrast(brk) > 0.2, (
        f"broken-symmetry IC must phase-separate, got contrast={contrast(brk):.3f}"
    )
    assert contrast(sym) < 0.05, (
        f"symmetric IC must NOT separate (exact invariant), got contrast={contrast(sym):.3f}"
    )
