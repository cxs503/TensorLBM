"""Regression test for the m32316 R3 fix (benchmark LBM-SC-MCMP-PSI-FIELD).

Root cause (R1/R2): the case implementation was not well-posed for the
two-component Shan-Chen (MCMP) model:

1. **Wrong validation quantity**: R1/R2 used ``psi = rho_tot`` (total density)
   and compared it against a 5.0/1.0 step function.  But the two-component
   MCMP model separates by **composition** (rho1 vs rho2), not by total
   density.  The total density stays ~uniform (ratio ~1.0), so the 5.0/1.0
   step can never form.

2. **Incompatible IC**: R1/R2 used a high-density IC (total 5.0/1.0), which is
   a single-component liquid-vapour target, not the two-component model's
   coexistence (total ~1.0).  At G_12 <= -2.0 the high-density IC diverges
   to NaN.

3. **Invalid reference**: The spec's "Palabos reference psi_exp profiles
   (m18359 audit)" is a PLACEHOLDER (m18359 D1: "Palabos side was NEVER
   executed, the 'G=1.2' values are hand-typed").

4. **Wrong u_eq**: R1/R2 used ``u_eq="mixture"``, which prevents convergence
   to the coexistence state.  The verified mcmp_laplace case uses
   ``u_eq="self"`` (the default).

The R3 fix corrects these issues:
- Uses the compositional field ``rho1`` as ``psi`` (not total density).
- Uses the coexistence values as the IC (same approach as mcmp_laplace).
- Uses the verified mcmp_laplace droplet coexistence as the reference.
- Uses ``u_eq="self"`` (the default, same as mcmp_laplace).

``test_ic_is_coexistence`` is the regression gate: it fails on the pre-fix
code (high-density IC) and passes on the post-fix code (coexistence IC).
``test_u_eq_is_self`` checks that the fix uses the correct u_eq.
``test_reference_is_mcmp_laplace`` checks that the fix uses the verified
reference.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest  # noqa: F401  (marks the file as a test module)

_REPO = Path(__file__).resolve().parents[1]
_RUN_PY = _REPO / "benchmarks" / "LBM-SC-MCMP-PSI-FIELD" / "run.py"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("sc_mcmp_psi_field_run_r3", _RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ic_is_coexistence():
    """The case IC must be the coexistence values (the R3 fix).

    Pre-fix: high-density IC (total 5.0/1.0) -> fails.
    Post-fix: coexistence IC (total ~1.0) -> passes.
    """
    run = _load_run_module()
    ic = run.make_ic()
    # Total density must be ~1.0 (coexistence), not 5.0/1.0 (single-component)
    rho_tot_in = ic["rho1_in"] + ic["rho2_in"]
    rho_tot_out = ic["rho1_out"] + ic["rho2_out"]
    assert abs(rho_tot_in - 1.0) < 0.1, f"rho_tot_in={rho_tot_in} must be ~1.0 (coexistence)"
    assert abs(rho_tot_out - 1.0) < 0.1, f"rho_tot_out={rho_tot_out} must be ~1.0 (coexistence)"
    # Droplet is comp1-rich, bath is comp2-rich (broken symmetry)
    assert ic["rho1_in"] > ic["rho2_in"], "droplet must be comp1-rich"
    assert ic["rho2_out"] > ic["rho1_out"], "bath must be comp2-rich"
    # Every component density strictly positive
    for k, v in ic.items():
        assert v > 0.0, f"{k} must be > 0, got {v}"


def test_u_eq_is_self():
    """The case must use u_eq='self' (the R3 fix, same as mcmp_laplace).

    Pre-fix: u_eq='mixture' -> fails.
    Post-fix: u_eq='self' -> passes.
    """
    run = _load_run_module()
    # The run_mcmp_droplet function must use u_eq="self"
    import inspect

    src = inspect.getsource(run.run_mcmp_droplet)
    assert 'u_eq="self"' in src, "run_mcmp_droplet must use u_eq='self'"
    assert 'u_eq="mixture"' not in src, "run_mcmp_droplet must NOT use u_eq='mixture'"


def test_reference_is_mcmp_laplace():
    """The case must use the verified mcmp_laplace reference (the R3 fix).

    Pre-fix: invalid Palabos reference (5.0/1.0 step) -> fails.
    Post-fix: mcmp_laplace droplet coexistence -> passes.
    """
    run = _load_run_module()
    # The reference must be the mcmp_laplace droplet coexistence
    # (rho1_liq=0.9314, rho1_gas=0.1371, density_ratio=6.795)
    assert abs(run.RHO1_LIQ_REF - 0.9314) < 0.01, f"RHO1_LIQ_REF={run.RHO1_LIQ_REF} must be ~0.9314"
    assert abs(run.RHO1_GAS_REF - 0.1371) < 0.01, f"RHO1_GAS_REF={run.RHO1_GAS_REF} must be ~0.1371"
    assert abs(run.RATIO_REF - 6.795) < 0.1, f"RATIO_REF={run.RATIO_REF} must be ~6.795"
    # The reference must NOT be the invalid Palabos reference (5.0/1.0 step)
    assert abs(run.RHO1_LIQ_REF - 5.0) > 1.0, (
        "RHO1_LIQ_REF must NOT be 5.0 (invalid Palabos reference)"
    )
    assert abs(run.RHO1_GAS_REF - 1.0) > 0.5, (
        "RHO1_GAS_REF must NOT be 1.0 (invalid Palabos reference)"
    )
