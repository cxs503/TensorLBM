"""Regression test: LBM-FRAZIL-KD-PHI-SWEEP must converge inside its step budget.

Defect (m35112, honest FAIL): the benchmark's full 8-point phi sweep did not
finish inside the verification re-run window.  Root cause: at the original
channel height H=16 the steady-state transient decays on the diffusion time
scale H^2/nu ~ 5e3 lattice steps, so the sweep needed ~5.4e4 steps
(~200 s at ~3.6 ms/step) and timed out (local 120 s budget; cluster jobs
returned empty artifacts).

Fix (m35122): the case now runs the channel at H=8 with a higher lattice
viscosity target (tau = 0.5 + 3*0.1 = 0.8, still < 1.5) and 6 Newton
iterations for the implicit power-law closure (quadratic convergence; 6 is
beyond machine precision).  The physics is unchanged: the
(K, a) -> (lambda K, lambda a) lattice rescaling leaves the velocity field
exactly invariant, and the flow-field-inverted mu_r stays within the 10%
tolerance of the Krieger-Dougherty reference.

This test pins the step budget that keeps the sweep inside the re-run
window: the worst-case phi (0.5, most shear-thinning, longest transient)
must (a) converge within 4000 steps at the case's channel height and
(b) recover the K-D viscosity within tolerance from the LBM flow field.
Before the fix (H=16) the same run needs ~1.04e4 steps and does NOT
converge within the budget, so the test fails.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_PY = ROOT / "benchmarks" / "LBM-FRAZIL-KD-PHI-SWEEP" / "run.py"

#: Predeclared step budget for the worst-case phi point.  The full 8-point
#: sweep must stay inside the verification re-run window; 4000 steps for the
#: slowest point keeps the whole sweep well under it.
STEP_BUDGET = 4000
#: Worst-case volume fraction (most shear-thinning -> longest transient).
PHI_WORST = 0.5
#: Krieger-Dougherty reference mu_r at phi=0.5 (case.json, Krieger &
#: Dougherty 1959, phi_max=0.6, [eta]=2.5).
KD_REF_WORST = 14.696938
#: Case tolerance on mu_r.
REL_TOL = 0.10


def _load_case_module():
    """Import the benchmark driver as a module (its settings are the case)."""
    spec = importlib.util.spec_from_file_location("frazil_kd_phi_sweep_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_worst_case_converges_within_step_budget():
    case = _load_case_module()
    # The budget must fit inside the case's own step ceiling.
    assert case.MAX_STEPS >= STEP_BUDGET, (
        f"case MAX_STEPS={case.MAX_STEPS} is below the {STEP_BUDGET}-step budget"
    )
    run = case.run_frazil_poiseuille(
        PHI_WORST,
        mu_water=case.MU_WATER,
        u_ref=case.U_REF,
        H=case.H_CHANNEL,
        nx=case.NX,
        phi_max=0.6,
        wall_viscosity_target=case.WALL_VISCOSITY_TARGET,
        max_steps=STEP_BUDGET,
        tol=case.TOL,
        avg_steps=case.AVG_STEPS,
        init=case.INIT,
    )
    assert run["converged"], (
        f"worst-case phi={PHI_WORST} did not converge within the {STEP_BUDGET}-step "
        f"budget at H={case.H_CHANNEL} (steps={run['steps']}); the sweep would "
        f"exceed the verification re-run window"
    )
    # The measurement chain must still reproduce the K-D reference.
    meas = case.effective_viscosity_from_channel(run, mu_water=case.MU_WATER)
    rel_err = abs(meas["mu_r"] - KD_REF_WORST) / KD_REF_WORST
    assert rel_err <= REL_TOL, (
        f"flow-field-inverted mu_r={meas['mu_r']:.6f} deviates {rel_err:.4f} "
        f"from the K-D reference {KD_REF_WORST} (tol {REL_TOL})"
    )
