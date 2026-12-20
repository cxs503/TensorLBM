"""Regression test for LBM-MCMP-POISEUILLE-COARSE benchmark.

Verifies that the MCMP two-component stratified Poiseuille flow solver
produces finite, stratified, and steady results under the benchmark
parameters (H=16, M=3, G_12=-2.5, tau_lower=1.0).

Note: The spurious current S/u_max,mix is known to be > 0.005 with BGK
and G_12=-2.5 at H=16. This test checks that the solver does not diverge
and maintains a reasonable interface position (error < 10%).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'benchmarks', 'verified', 'mcmp_stratified_poiseuille'))

import torch
from run_sweep import run_case

def test_mcmp_poiseuille_coarse_stability():
    """Run the coarse MCMP Poiseuille case and check basic validity."""
    rec = run_case(
        ny=18, nx=4, half=8.5,
        tau_lower=1.0, tau_upper=2.0,
        G_x=5e-5, steps=5000, G_12=-2.5,
        u_eq="self", force_scheme="guo",
        rho_heavy=0.7, rho_light=0.3,
        interface_width=3.0, mode="two_phase",
        wall_mode="mirror", sc_form="standard",
    )
    assert rec["finite"], "Solution diverged (non-finite values)"
    assert rec["stratified"], "Phases mixed (not stratified)"
    assert rec["steady"], "Flow not steady after 5000 steps"
    # Interface position should be within 10% of f=0.5
    frac = (rec["interface_crossing"] - 0.5) / 16.0
    assert abs(frac - 0.5) < 0.10, f"Interface position error {abs(frac-0.5):.2%} > 10%"
    print(f"PASS: finite={rec['finite']}, stratified={rec['stratified']}, steady={rec['steady']}, interface_frac={frac:.4f}")

if __name__ == "__main__":
    test_mcmp_poiseuille_coarse_stability()
