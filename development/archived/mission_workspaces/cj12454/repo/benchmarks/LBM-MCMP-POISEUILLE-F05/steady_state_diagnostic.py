"""Steady-state diagnostic for LBM-MCMP-POISEUILLE-F05 (100k-step run).

Purpose: determine whether the F05 discrepancy is a *transient* (insufficient
steps) or a *systematic* model error.  Runs the case to 100000 steps using the
harness's built-in checkpoint/resume (``time_budget_s`` + ``state_path``), in
time-budgeted chunks so each invocation stays short.  Re-invoke until the
target is reached; the final invocation writes ``runs/f05_long.json``.

The 100k result (steady=True, plateau from ~50k steps) shows the flow rate and
peak velocity remain ~50% above the closed-form reference at steady state, so
the F05 failure is systematic, not a step-count artifact.

Usage (repeat until it prints DONE)::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-F05/steady_state_diagnostic.py
"""

from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
torch.set_grad_enabled(False)

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

TARGET = 100000
STATE = os.path.join(ROOT, "runs", "f05_long_state.pt")
OUT = os.path.join(ROOT, "runs", "f05_long.json")

done = 0
if os.path.exists(STATE):
    done = int(torch.load(STATE, weights_only=False)["step"])
remaining = TARGET - done
print(f"[diag] done={done} remaining={remaining}", flush=True)
if remaining <= 0:
    print("[diag] target already reached; nothing to do", flush=True)
    raise SystemExit(0)

rec = run_case(
    ny=33,
    nx=4,
    half=16.0,
    tau_lower=1.0,
    tau_upper=1.0,  # M=1: 0.5 + 1*(1.0-0.5)
    G_x=5e-5,
    steps=remaining,
    G_12=-2.5,
    u_eq="viscous",
    force_scheme="guo",
    rho_heavy=0.7,
    rho_light=0.3,
    interface_width=3.0,
    mode="two_phase",
    wall_mode="mirror",
    sc_form="standard",
    sample_every=2000,
    state_path=STATE,
    time_budget_s=100,
    resume=os.path.exists(STATE),
)

if rec.get("interrupted"):
    print(f"[diag] INTERRUPTED at step {rec['step']} (re-invoke to resume)", flush=True)
    raise SystemExit(0)

h = [x for x in rec.get("history", []) if x.get("finite")]
out = dict(
    n_samples=len(h),
    steady=rec["steady"],
    Q_mix=rec["Q_mix"],
    u_max_mix=rec["u_max_mix"],
    spurious_mix=rec["spurious_mix"],
    interface_crossing=rec["interface_crossing"],
    phi_contrast=rec["phi_contrast"],
    steps_total=rec["steps_total"],
    history=h,
)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(out, f)
print("DONE", flush=True)
print("steady:", rec["steady"])
for r in h[-5:]:
    print(
        f"  step {r['step']:7d}  Q1+Q2={r['Q1'] + r['Q2']:.5f}  "
        f"u_max={r['u_max']:.5f}  spurious={r['spurious']:.5f}"
    )
print(
    f"FINAL Q_mix={rec['Q_mix']:.5f}  u_max_mix={rec['u_max_mix']:.5f}  "
    f"spurious_ratio={rec['spurious_mix'] / rec['u_max_mix']:.5f}  "
    f"interface_crossing={rec['interface_crossing']:.4f}"
)
