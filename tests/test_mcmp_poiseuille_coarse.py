"""Regression test for benchmark LBM-MCMP-POISEUILLE-COARSE (mission 33658, R2).

Pins the scored Shan-Chen MCMP arm of benchmarks/LBM-MCMP-POISEUILLE-COARSE
(H=16, M=3, f=0.5, G_12=-2.5, tau_lower=1.0, G_x=5e-5, 5000 steps,
u_eq="self", force_scheme="shift") so that a solver change cannot silently
move the benchmark's honest-FAIL signature.

The case is an honest FAIL: the spurious-current ratio S/u_max,mix is ~1.46
against the predeclared 0.005 bound, and the interface position sits 5.02%
above f=0.5 (marginally over the 5% tolerance).  This test asserts the run
stays finite/stratified/steady and reproduces that signature; it does NOT
assert the gates pass.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402


def test_mcmp_poiseuille_coarse_scored_signature():
    rec = run_case(
        ny=18,
        nx=4,
        half=8.5,
        tau_lower=1.0,
        tau_upper=2.0,
        G_x=5e-5,
        steps=5000,
        G_12=-2.5,
        u_eq="self",
        force_scheme="shift",
        rho_heavy=0.7,
        rho_light=0.3,
        interface_width=3.0,
        mode="two_phase",
        wall_mode="mirror",
        sc_form="standard",
    )
    assert rec["finite"], "solution diverged"
    assert rec["stratified"], "phases mixed"
    assert rec["steady"], "flow not steady after 5000 steps"

    frac = (rec["interface_crossing"] - 0.5) / 16.0
    rel_err = abs(frac - 0.5) / 0.5
    ratio = rec["spurious_mix"] / rec["u_max_mix"]
    # honest-FAIL signature (numbers from verdict.json, mission 33658 R2)
    assert 0.048 <= rel_err <= 0.053, f"interface rel error drifted: {rel_err}"
    assert 1.3 <= ratio <= 1.7, f"spurious ratio drifted: {ratio}"
    assert ratio > 0.005, (
        "unexpected PASS of the spurious-current gate; update the benchmark verdict"
    )
    assert torch.isfinite(torch.tensor(rec["Q_mix"]))
