"""T10 follow-up (verification debt): dtype-specific measured bound for the SUBOFF GEMM fast path.

The two production docstrings (``tensorlbm.gemm_step`` and
``tensorlbm.suboff_fast_cpu`` module headers) state that the GEMM fast path differs from the
eager production chain by "``~1e-7`` relative per step, force ``~1e-6``" **without naming a
dtype**.  This module reconciles that claim with measurement on an identical grid and step
count:

* the eager production chain  -- ``tensorlbm.autograd_path.differentiable_step`` (soft solid);
* the GEMM split form        -- ``tensorlbm.gemm_step.differentiable_step_gemm(form="split")``;
* the GEMM packed form       -- ``tensorlbm.gemm_step.differentiable_step_gemm(form="packed")``
  (the single-GEMM form of the forward executor).

All arms share the same grid (L=12), the same 50 steps, the same boundary specs and the same
force estimator, so only the collision arithmetic differs.  The measured maximum relative field
difference and the maximum relative force difference are bounded per dtype by predeclared
tolerances (``TOL`` below, matching the dtype gates of
``test_differentiable_step_equivalence.py`` but at 50 steps instead of 4).

Measurement (container CPU) shows the documented ``~1e-7`` is the **fp32** scale: the **fp64**
production reference differs by only ``~1e-15`` per step (``~1e-14`` after 50 steps), i.e. the
unqualified docstring bound is ~8 orders of magnitude looser than the fp64 measurement.  The
docstrings are corrected to state the dtype-specific measured bound.

The measured numbers are written, without manual transcription, to the evidence JSON next to
this test.  Each ``(dtype, form)`` parameter appends its arm to that file (the file is rebuilt
from scratch by the first arm of a fresh run, keyed on a run id), so a partially selected run
still measures fresh data instead of reading a stale file.

A negative control perturbs the GEMM arm's collision relaxation and must turn the bound red,
proving the two arms are genuinely different operators (not a tautology).
"""

from __future__ import annotations

import datetime
import json
import os
import uuid
from pathlib import Path

import pytest
import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, initial_field

TASK_KEY = "theme-siteadapt-1231-2127-29"
EVIDENCE_PATH = Path(__file__).resolve().parents[1] / "docs" / f"{TASK_KEY}_gemm_eager_bound_evidence.json"

# Identical grid / step count for every arm (the task's "same grid, same steps").
L = 12.0
STEPS = 50
CHECKPOINTS = (1, 10, 25, 50)

# Predeclared per-dtype gates (match test_differentiable_step_equivalence.py's dtype gates,
# now applied at 50 steps).  FP64 is the production reference; FP32's own rounding is ~1e-7.
TOL = {torch.float64: 1e-12, torch.float32: 1e-5}

# A run id groups the arms of one evidence file; the first arm of a run rewrites the file.
_RUN_ID_ENV = "T10FOLLOWUP_RUN_ID"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _build(dtype: torch.dtype):
    dname = str(dtype).split(".")[-1]
    config = SuboffAdConfig(L=L, n_steps=STEPS, device="cpu", dtype=dname, mults={})
    geom = SuboffAdGeometry(config.grid, config.mults, device="cpu", dtype=dtype, weight_dtype=dname)
    nz, ny, nx = config.grid.nz, config.grid.ny, config.grid.nx
    w = geom.fluid_weight(nz, ny, nx, dtype=dtype, device="cpu").detach()
    f0 = initial_field(w, config).detach().clone()
    inlet = InletSpec(ux=config.u_in, rho0=config.rho0, method="equilibrium")
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    return config, geom, w, f0, inlet, outlet, walls


def _lockstep(dtype: torch.dtype, gemm_form: str, perturb_tau: float = 0.0):
    """Run eager + one GEMM form in lockstep; return the measured differences.

    ``perturb_tau > 0`` adds a collision-relaxation perturbation to the GEMM arm only (negative
    control): the two arms must then differ by far more than the gate.
    """
    config, geom, w, f0, inlet, outlet, walls = _build(dtype)
    f_e = f0.clone()
    f_g = f0.clone()
    tau_g = config.tau + perturb_tau
    field_rel = {}
    force_e, force_g = [], []
    for step in range(1, STEPS + 1):
        f_e, pe = differentiable_step(f_e, config.tau, soft=geom, return_probe=True, inlet=inlet, outlet=outlet, walls=walls)
        f_g, pg = differentiable_step_gemm(f_g, tau_g, weight=w, form=gemm_form, return_probe=True, inlet=inlet, outlet=outlet, walls=walls)
        force_e.append(float(obstacle_force(pe, 1.0 - w)[0]))
        force_g.append(float(obstacle_force(pg, 1.0 - w)[0]))
        if step in CHECKPOINTS:
            field_rel[step] = _rel(f_g, f_e)
    return {
        "final_field_rel": _rel(f_g, f_e),
        "checkpoint_field_rel": {str(k): v for k, v in field_rel.items()},
        "max_force_rel": max((abs(g - e) / abs(e) if e else 0.0) for e, g in zip(force_e, force_g)),
        "force_first": force_e[0],
        "force_last": force_e[-1],
        "tau": config.tau,
        "u_in": config.u_in,
        "grid_nx_ny_nz": [config.grid.nx, config.grid.ny, config.grid.nz],
        "band_cells": int((w < 1.0).sum()),
    }


def _run_id() -> str:
    return os.environ.get(_RUN_ID_ENV) or uuid.uuid4().hex


def _record_arm(arm_key: str, result: dict, run_id: str) -> None:
    """Append one arm to the evidence JSON, rebuilding the file at the start of a run."""
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if EVIDENCE_PATH.exists():
        try:
            evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            evidence = None
    else:
        evidence = None
    if not isinstance(evidence, dict) or evidence.get("run_id") != run_id:
        evidence = {
            "task_key": TASK_KEY,
            "run_id": run_id,
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "protocol": (
                "same grid (L=12) + same 50 steps + same boundaries + same force estimator; "
                "only the collision arithmetic differs (eager vs GEMM split/packed)"
            ),
            "steps": STEPS,
            "checkpoints": list(CHECKPOINTS),
            "tol": {str(k).split(".")[-1]: v for k, v in TOL.items()},
            "arms": {},
        }
    evidence["arms"][arm_key] = result
    evidence["generated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("form", ["split", "packed"])
def test_gemm_fast_path_bound_vs_eager(dtype, form) -> None:
    """One GEMM form stays within the predeclared per-dtype gate over 50 steps; arm is recorded."""
    run_id = _run_id()
    result = _lockstep(dtype, form)
    gate = TOL[dtype]
    assert result["final_field_rel"] <= gate, (
        f"{str(dtype).split('.')[-1]}/{form}: final field rel {result['final_field_rel']:.3e} > gate {gate:.0e}"
    )
    assert result["max_force_rel"] <= gate, (
        f"{str(dtype).split('.')[-1]}/{form}: max force rel {result['max_force_rel']:.3e} > gate {gate:.0e}"
    )
    _record_arm(f"{str(dtype).split('.')[-1]}_{form}", result, run_id)


def test_negative_control_perturbed_gemm_tau_is_red() -> None:
    """Perturbing the GEMM arm's relaxation must break the gate (proves the arms differ)."""
    dtype = torch.float64
    gate = TOL[dtype]
    # A 1e-3 absolute tau perturbation moves the collision by far more than the 1e-12 gate.
    result = _lockstep(dtype, "split", perturb_tau=1e-3)
    assert result["final_field_rel"] > gate, (
        f"negative control: perturbed GEMM tau did not break the gate (rel {result['final_field_rel']:.3e} <= {gate:.0e})"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
