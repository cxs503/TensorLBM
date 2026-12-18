#!/usr/bin/env python3
"""Chunked 60k-step steady-state confirmation for LBM-MCMP-POISEUILLE-M5.

Runs the M=5 case to 60000 steps using the runner's checkpoint/resume so each
invocation stays a short local test.  On resume, ``steps`` is the REMAINING
count (the runner loops ``range(start_step, start_step+steps)``).  Emits Q_mix
at the end so the 30k and 60k steady-state values can be compared.
"""

from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case

TOTAL = 60000
CKPT = os.path.join(REPO, "runs", "m5_60k_ckpt.pt")
done = 0
if os.path.exists(CKPT):
    st = torch.load(CKPT, weights_only=False)
    done = int(st["step"])
    print(f"resuming: checkpoint at step {done}", flush=True)
remaining = max(1, TOTAL - done)
out = run_case(
    ny=33,
    nx=4,
    half=16,
    tau_lower=1.0,
    tau_upper=3.0,
    G_x=5e-5,
    steps=remaining,
    G_12=-2.5,
    u_eq="viscous",
    force_scheme="guo",
    rho_heavy=0.7,
    rho_light=0.3,
    interface_width=3.0,
    mode="two_phase",
    sample_every=3000,
    state_path=CKPT,
    time_budget_s=100,
    resume=done > 0,
)
if out.get("interrupted"):
    print(json.dumps({"interrupted": True, "step": out["step"]}, indent=2))
else:
    print(
        json.dumps(
            {
                "steps_total": out["steps_total"],
                "finite": out["finite"],
                "steady": out["steady"],
                "Q_mix": out["Q_mix"],
                "interface_crossing": out["interface_crossing"],
                "phi_contrast": out["phi_contrast"],
                "hist_tail": out["history"][-4:],
            },
            indent=2,
        )
    )
