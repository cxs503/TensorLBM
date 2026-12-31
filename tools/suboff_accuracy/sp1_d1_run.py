"""SP1-D1 driver: three-arm stability-gate A/B at L=60 + fp64 L=30 diagnostics.

The arms and their configuration follow the frozen pre-registration
``docs/suboff_accuracy/SP1_prereg.json`` (``distinguishing_experiment`` and
``planned_runs``):

======  ==========================================================  ======
arm     configuration                                               dtype
======  ==========================================================  ======
B0      as-is (sponge on x+/y-/y+/z-/z+, far-field BC twice/step)   fp64
A1      inlet sponge (x- added) + far-field BC once/step, before    fp64
        the sponge
B2      as-is                                                       fp32
======  ==========================================================  ======

L=60, resolved Re = 1e5, wall viscosity at the main anchor, 4000 steps
(2 flow-throughs at u_lu = 0.06, 120/0.06 = 2000 steps per flow-through).

The candidate fix lives in ``tensorlbm.suboff_wallmodel_les_runner`` as two
explicit configuration flags (``inlet_sponge``, ``far_field_once``), both
defaulting to the as-is behaviour; this driver switches them on for the A1 arm
and for the D2 ``farfield_once`` case only.  The field-level diagnostics are
the ones of ``sp1_micro.py`` (unchanged, hooks only); this driver adds the
dtype switch, the checkpoint/resume bookkeeping and a per-job ``driver`` block
in the micro JSON.

Sub-commands
------------
``plan``   checkpoint split plan for a measured s/step (markdown + JSON)
``cmd``    print the shell command of one job (for the queue submission)
``job``    run one job: one segment of an arm, one D2 case, or the probe
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / ".." / ".." / "src") not in sys.path:
    sys.path.insert(0, str(HERE / ".." / ".." / "src"))

# --------------------------------------------------------------------------
# Pre-registered configuration (SP1_prereg.json; do not tune after seeing data)
# --------------------------------------------------------------------------
#: main anchor Reynolds number (benchmarks/LBM-SUBOFF-BENCH/case.json, A1)
ANCHOR_RE = 1.1647e7
#: prereg: "resolved Re = 1e5"
RESOLVED_RE = 1.0e5
#: prereg confirmation configuration: lattice_speed 0.06 -> 2000 steps per
#: flow-through at L=60 (grid 120 x 60 x 60), so 4000 steps = 2 flow-throughs
LATTICE_SPEED = 0.06
D1_L = 60.0
D1_STEPS = 4000
D1_THREADS = 16
#: soft wall-clock budget of one job (the queue timeout is 900 s)
JOB_BUDGET_S = 780.0
#: fraction of the budget used when the chunk size is derived from the probe
PLAN_SAFETY = 0.9

ARMS: dict[str, dict[str, Any]] = {
    "B0": {
        "prefix": "sasp1_b0_fp64",
        "dtype": "torch.float64",
        "inlet_sponge": False,
        "far_field_once": False,
        "description": "control, fp64, as-is",
    },
    "A1": {
        "prefix": "sasp1_a1_fix_fp64",
        "dtype": "torch.float64",
        "inlet_sponge": True,
        "far_field_once": True,
        "description": "fix (inlet sponge + single far-field application), fp64",
    },
    "B2": {
        "prefix": "sasp1_b2_fp32",
        "dtype": "torch.float32",
        "inlet_sponge": False,
        "far_field_once": False,
        "description": "control, fp32, as-is",
    },
}

#: D2: fp64 repeats of the L=30 diagnostics (SP1 synthesis section 6)
D2_BASE: dict[str, Any] = {
    "L": 30.0,
    "re": 5.0e5,
    "ma": 0.1,
    "nu_scale": 1.0,
    "ramp_steps": 300,
    "wall_mode": "wall_model_slip",
    "solid_handling": "marine_bounce",
    "geometry": "suboff",
    "steps": 1000,
    "threads": 8,
    "dtype": "torch.float64",
}
D2_CASES: dict[str, dict[str, Any]] = {
    "channel": {"geometry": "channel"},
    "nu10": {"nu_scale": 0.1},
    "ramp0": {"ramp_steps": 0},
    "solid_flatplate": {"solid_handling": "flatplate_where"},
    "farfield_once": {"far_field_once": True},
}
#: control for the D2 reading (not part of the task list): the unchanged fp64
#: L=30 configuration, without which "which case stops the growth" has no
#: reference.  Same budget and diagnostics as the five cases.
D2_CONTROLS: dict[str, dict[str, Any]] = {"base": {}}
D2_PREFIX = "sasp1_l30_fp64"


# --------------------------------------------------------------------------
# configuration builders
# --------------------------------------------------------------------------
def d1_micro_kwargs(arm: str, *, steps: int, threads: int, budget_s: float, out: str, name: str, purpose: str) -> dict[str, Any]:
    """Keyword arguments of ``sp1_micro.run_micro`` for one D1 job."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return {
        "name": name,
        "L": D1_L,
        "re": ANCHOR_RE,
        # run_micro forms u_lu = ma / sqrt(3); the prereg fixes u_lu = 0.06
        "ma": LATTICE_SPEED * math.sqrt(3.0),
        "steps": int(steps),
        "kernel": "bgk_smag",
        # run_micro sets resolved_reynolds = re / nu_scale
        "nu_scale": ANCHOR_RE / RESOLVED_RE,
        "ramp_steps": 300,
        "wall_mode": "wall_model_slip",
        "solid_handling": "marine_bounce",
        "geometry": "suboff",
        # the sponge switch of this driver is the runner flag, not the hook
        "inlet_sponge": False,
        "threads": int(threads),
        "budget_s": float(budget_s),
        "roi_margin": 6,
        "max_roi_cells": 12000,
        "out": out,
        "purpose": purpose,
    }


def d2_micro_kwargs(case: str, *, budget_s: float, out: str, name: str, purpose: str) -> dict[str, Any]:
    """Keyword arguments of ``sp1_micro.run_micro`` for one D2 case."""
    if case not in D2_CASES and case not in D2_CONTROLS:
        raise ValueError(f"unknown D2 case {case!r}")
    cfg = dict(D2_BASE)
    cfg.update(D2_CASES.get(case, D2_CONTROLS.get(case, {})))
    return {
        "name": name,
        "L": float(cfg["L"]),
        "re": float(cfg["re"]),
        "ma": float(cfg["ma"]),
        "steps": int(cfg["steps"]),
        "kernel": "bgk_smag",
        "nu_scale": float(cfg["nu_scale"]),
        "ramp_steps": int(cfg["ramp_steps"]),
        "wall_mode": str(cfg["wall_mode"]),
        "solid_handling": str(cfg["solid_handling"]),
        "geometry": str(cfg["geometry"]),
        "inlet_sponge": False,
        "threads": int(cfg["threads"]),
        "budget_s": float(budget_s),
        "roi_margin": 6,
        "max_roi_cells": 12000,
        "out": out,
        "purpose": purpose,
    }


# --------------------------------------------------------------------------
# checkpoint split
# --------------------------------------------------------------------------
def chunk_size(s_per_step: float, budget_s: float = JOB_BUDGET_S, safety: float = PLAN_SAFETY) -> int:
    """Steps per job that fit in the soft budget (even number, >= 2)."""
    if s_per_step <= 0.0:
        raise ValueError("s_per_step must be positive")
    n = int(safety * budget_s / s_per_step)
    return max(2, 2 * (n // 2))


def split_plan(
    s_per_step: float,
    *,
    total_steps: int = D1_STEPS,
    budget_s: float = JOB_BUDGET_S,
    safety: float = PLAN_SAFETY,
    start: int = 0,
) -> dict[str, Any]:
    """Split ``total_steps`` into jobs of at most ``budget_s`` wall clock.

    The checkpoint interval is the chunk size, so a job that is stopped by the
    soft budget leaves a checkpoint at the last chunk boundary and the next
    job resumes from it (never losing more than the unfinished part of one
    chunk).
    """
    chunk = chunk_size(s_per_step, budget_s, safety)
    segments: list[dict[str, Any]] = []
    pos = int(start)
    index = 1
    while pos < total_steps:
        target = min(pos + chunk, total_steps)
        segments.append(
            {
                "job_index": index,
                "start": pos,
                "target": target,
                "steps": target - pos,
                "est_wall_s": round((target - pos) * s_per_step, 1),
            }
        )
        pos = target
        index += 1
    return {
        "s_per_step": s_per_step,
        "budget_s": budget_s,
        "safety": safety,
        "chunk": chunk,
        "total_steps": total_steps,
        "n_jobs": len(segments),
        "est_wall_total_s": round(sum(s["est_wall_s"] for s in segments), 1),
        "segments": segments,
    }


def plan_markdown(plan: dict[str, Any]) -> str:
    lines = [
        "| job | start | target | steps | est. wall s |",
        "|---|---|---|---|---|",
    ]
    for s in plan["segments"]:
        lines.append(f"| {s['job_index']} | {s['start']} | {s['target']} | {s['steps']} | {s['est_wall_s']} |")
    lines.append("")
    lines.append(
        f"chunk = {plan['chunk']} steps at {plan['s_per_step']:.4f} s/step "
        f"(budget {plan['budget_s']:.0f} s, safety {plan['safety']}); "
        f"{plan['n_jobs']} jobs, est. {plan['est_wall_total_s']:.0f} s of stepping per arm"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# job (node side)
# --------------------------------------------------------------------------
def _checkpoint_step(path: str | None, checkpoint_io: str = "torch") -> int | None:
    if not path or not Path(path).exists():
        return None
    state = _numpy_loader(path) if checkpoint_io == "numpy" else _torch_loader(path)
    return int(state["step"])


def _torch_loader(path: str) -> dict[str, Any]:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _numpy_saver(payload: dict[str, Any], path: str | Path) -> Path:
    """Checkpoint writer that stores tensors as raw numpy arrays (no pickle).

    Same payload and same atomic replace as ``checkpoint_io.atomic_torch_save``;
    only the container format differs.  Used where ``torch.save`` of the
    populations aborts the process (heap corruption on one remote node).
    """
    import os

    import numpy as np

    arrays: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for key, value in payload.items():
        if hasattr(value, "detach"):
            arrays[key] = value.detach().cpu().numpy()
        else:
            meta[key] = value
    arrays["__meta__"] = np.array(json.dumps(meta))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as fh:
            np.savez(fh, **arrays)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _numpy_loader(path: str | Path, map_location: Any = None, weights_only: bool = True, **_: Any) -> dict[str, Any]:
    """Reader of :func:`_numpy_saver` files, shaped like ``torch.load`` output."""
    import numpy as np
    import torch

    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = json.loads(str(data["__meta__"].item()))
        for key in data.files:
            if key != "__meta__":
                out[key] = torch.from_numpy(data[key])
    return out


def _configuration_block(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Configuration block of the micro JSON (same keys as sp1_micro.run_micro)."""
    L = float(kwargs["L"])
    nx, ny, nz = int(round(2 * L)), int(round(L)), int(round(L))
    u_lu = float(kwargs["ma"]) / math.sqrt(3.0)
    re = float(kwargs["re"])
    collision_nu = u_lu * L / (re / float(kwargs["nu_scale"]))
    wall_nu = u_lu * L / re
    return {
        "re": re,
        "ma": float(kwargs["ma"]),
        "lattice_speed": u_lu,
        "L": L,
        "grid": [nx, ny, nz],
        "cells_total": nx * ny * nz,
        "collision_nu": collision_nu,
        "wall_nu": wall_nu,
        "tau": 0.5 + 3.0 * collision_nu,
        "tau_minus_half": 3.0 * collision_nu,
        "nu_scale": float(kwargs["nu_scale"]),
        "steps_requested": int(kwargs["steps"]),
        "warmup_steps": 0,
        "flow_through_steps": nx / u_lu,
        "precision": "fp32 (constant of sp1_micro.py; see driver.dtype_observed)",
        "collision_kernel": kwargs["kernel"],
        "wall_law": "reichardt",
        "wall_mode": kwargs["wall_mode"],
        "ramp_steps": int(kwargs["ramp_steps"]),
        "smagorinsky_cs": 0.05,
        "solid_handling": kwargs["solid_handling"],
        "geometry": kwargs["geometry"],
        "inlet_sponge": kwargs["inlet_sponge"],
        "mesh_source": "gradient" if kwargs["geometry"] == "channel" else "suboff",
        "threads": int(kwargs["threads"]),
    }


def _partial_document(state: dict[str, Any], step: int) -> dict[str, Any] | None:
    """Micro-JSON-shaped document of the state at a checkpoint (crash safety)."""
    import time

    rec = state.get("recorder")
    if rec is None:
        return None
    elapsed = time.time() - float(rec.t0)
    done = int(rec.steps)
    return {
        "schema": "suboff-accuracy/sp1-micro/v1-partial",
        "name": state["name"],
        "purpose": state["purpose"],
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": _configuration_block(state["kwargs"]),
        "run": {
            "steps_completed": done,
            "wall_s": elapsed,
            "s_per_step": elapsed / max(done, 1),
            "rc": 3,
            "rc_meaning": {"0": "completed", "3": "stopped at a checkpoint (budget or crash)", "4": "exception"},
            "budget_s": state["budget_s"],
        },
        "cross_check": {},
        "analysis": {},
        "fine_envelopes": {},
        "series": {
            "ke_roi": list(rec.ke_roi),
            "ct_cv": list(rec.ct_cv),
            "ct_me": list(rec.ct_me),
            "ct_wall_total": [a + b for a, b in zip(rec.ct_fric, rec.ct_bfl)],
            "rho_roi_mean": list(rec.rho_roi_mean),
        },
        "driver": {
            "schema": "suboff-accuracy/sp1-d1-driver/v1",
            "arm": state["arm"],
            "case": state["case"],
            "job_index": state["job_index"],
            "probe": False,
            "partial": True,
            "dtype_declared": state["dtype_name"],
            "dtype_observed": state["dtype_seen"],
            "inlet_sponge": state["inlet_sponge"],
            "far_field_once": state["far_field_once"],
            "checkpoint_path": state["ckpt"],
            "checkpoint_io": state["checkpoint_io"],
            "resume": state["resume"],
            "start_step": state["start"],
            "target_step": state["target"],
            "chunk": state["chunk"],
            "steps_this_job": done,
            "checkpoint_step": int(step),
            "rc": 3,
            "wall_s": elapsed,
            "s_per_step": elapsed / max(done, 1),
            "note": "written at a checkpoint; the completed run overwrites this file",
        },
    }


def run_job(
    *,
    arm: str | None,
    case: str | None,
    job_index: int,
    start: int,
    target: int | None,
    chunk: int | None,
    threads: int | None,
    budget_s: float,
    out: str,
    ckpt: str | None,
    probe: bool,
    overrides: dict[str, Any] | None = None,
    checkpoint_io: str = "torch",
    checkpoint_interval: int | None = None,
    refuse_arch: str | None = None,
) -> dict[str, Any]:
    """Run one job through ``sp1_micro.run_micro`` and add the driver block.

    ``overrides`` replaces entries of the micro keyword arguments (tests only;
    the pre-registered configuration is never overridden from the command line).
    """
    import dataclasses
    import os
    import platform

    import torch

    import sp1_micro

    if refuse_arch and platform.machine() == refuse_arch:
        # fp64 runs of this driver abort with glibc heap corruption on the
        # loongarch64 node; refuse immediately (exit 75 = re-submit) instead of
        # burning minutes before the crash.
        print(f"SP1_D1_JOB refused: machine={platform.machine()}", flush=True)
        raise SystemExit(75)
    from tensorlbm import suboff_wallmodel_les_runner as R

    if (arm is None) == (case is None):
        raise ValueError("exactly one of --arm / --case is required")
    if case is not None and case not in D2_CASES and case not in D2_CONTROLS:
        raise ValueError(f"unknown D2 case {case!r}")
    if arm is not None:
        spec = ARMS[arm]
        dtype_name = spec["dtype"]
        inlet_sponge = bool(spec["inlet_sponge"])
        far_field_once = bool(spec["far_field_once"])
        name = f"{spec['prefix']}_j{job_index:02d}" + ("_probe" if probe else "")
        purpose = (
            "SP1-D1 timing probe (no checkpoint)" if probe else f"SP1-D1 arm {arm}: {spec['description']}"
        )
        kwargs = d1_micro_kwargs(
            arm,
            steps=int(target),
            threads=int(threads or D1_THREADS),
            budget_s=budget_s,
            out=out,
            name=name,
            purpose=purpose,
        )
    else:
        cfg = dict(D2_BASE)
        cfg.update(D2_CASES.get(case, D2_CONTROLS.get(case, {})))
        dtype_name = str(cfg["dtype"])
        inlet_sponge = False
        far_field_once = bool(cfg.get("far_field_once", False))
        name = f"{D2_PREFIX}_{case}"
        purpose = f"SP1-D2 fp64 L=30 diagnostic: {case}"
        kwargs = d2_micro_kwargs(case, budget_s=budget_s, out=out, name=name, purpose=purpose)

    if overrides:
        kwargs.update(overrides)
    resume = bool(start > 0)
    if resume and not ckpt:
        raise ValueError("resume (start > 0) requires --ckpt")
    if ckpt:
        Path(ckpt).parent.mkdir(parents=True, exist_ok=True)

    seen: dict[str, Any] = {"dtype": None, "resumed_from_step": None, "steps_completed": None, "finite": None}
    state: dict[str, Any] = {
        "recorder": None,
        "name": name,
        "purpose": purpose,
        "kwargs": kwargs,
        "arm": arm,
        "case": case,
        "job_index": int(job_index),
        "dtype_name": dtype_name,
        "dtype_seen": None,
        "inlet_sponge": inlet_sponge,
        "far_field_once": far_field_once,
        "ckpt": ckpt,
        "checkpoint_io": checkpoint_io,
        "resume": resume,
        "start": int(start),
        "target": int(target) if target is not None else None,
        "chunk": int(chunk) if chunk is not None else None,
        "budget_s": float(budget_s),
    }
    orig_recorder = sp1_micro.Recorder

    class _TrackedRecorder(orig_recorder):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kw: Any) -> None:
            super().__init__(*args, **kw)
            state["recorder"] = self

    sp1_micro.Recorder = _TrackedRecorder
    orig_run = R.run_suboff_wallmodel_les
    orig_kernel = R.collide_smagorinsky_bgk3d

    def kernel_hook(f: Any, *args: Any, **kw: Any) -> Any:
        if seen["dtype"] is None:
            seen["dtype"] = str(f.dtype)
            state["dtype_seen"] = seen["dtype"]
        return orig_kernel(f, *args, **kw)

    def checkpoint_saver(payload: dict[str, Any], path: Any) -> Any:
        written = _numpy_saver(payload, path)
        document = _partial_document(state, int(payload["step"]))
        if document is not None:
            destination = Path(out)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
            temporary.write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding="utf-8")
            temporary.replace(destination)
        return written

    def run_hook(config: Any) -> Any:
        # the configuration is a frozen dataclass: rebuild it, never assign
        changes: dict[str, Any] = {}
        if inlet_sponge:
            changes["inlet_sponge"] = True
        if far_field_once:
            changes["far_field_once"] = True
        if ckpt:
            changes["checkpoint_path"] = ckpt
            changes["resume"] = resume
            changes["checkpoint_interval"] = int(
                checkpoint_interval or chunk or (int(target or 0) - int(start))
            )
        if changes:
            config = dataclasses.replace(config, **changes)
        if resume and seen["resumed_from_step"] is None:
            # a budget stop skips the artifact; the checkpoint holds the step
            seen["resumed_from_step"] = _checkpoint_step(ckpt, checkpoint_io)
        previous = torch.get_default_dtype()
        torch.set_default_dtype(getattr(torch, dtype_name.split(".")[-1]))
        orig_save = R.atomic_torch_save
        orig_load = torch.load
        if checkpoint_io == "numpy":
            R.atomic_torch_save = checkpoint_saver
            torch.load = _numpy_loader
        try:
            artifact = orig_run(config)
        finally:
            torch.set_default_dtype(previous)
            R.atomic_torch_save = orig_save
            torch.load = orig_load
        res = artifact.get("result", {}) if isinstance(artifact, dict) else {}
        conf = artifact.get("configuration", {}) if isinstance(artifact, dict) else {}
        if conf.get("resumed_from_step") is not None:
            seen["resumed_from_step"] = conf.get("resumed_from_step")
        seen["steps_completed"] = res.get("steps_completed")
        seen["finite"] = res.get("finite")
        return artifact

    R.run_suboff_wallmodel_les = run_hook
    R.collide_smagorinsky_bgk3d = kernel_hook
    try:
        result = sp1_micro.run_micro(**kwargs)
    finally:
        R.run_suboff_wallmodel_les = orig_run
        R.collide_smagorinsky_bgk3d = orig_kernel
        sp1_micro.Recorder = orig_recorder

    ckpt_step = _checkpoint_step(ckpt, checkpoint_io)
    run = result.get("run", {})
    result["driver"] = {
        "schema": "suboff-accuracy/sp1-d1-driver/v1",
        "arm": arm,
        "case": case,
        "job_index": int(job_index),
        "probe": bool(probe),
        "dtype_declared": dtype_name,
        "dtype_observed": seen["dtype"],
        "inlet_sponge": inlet_sponge,
        "far_field_once": far_field_once,
        "checkpoint_path": ckpt,
        "checkpoint_io": checkpoint_io,
        "checkpoint_interval": int(checkpoint_interval or chunk) if (checkpoint_interval or chunk) else None,
        "resume": resume,
        "start_step": int(seen["resumed_from_step"] or 0),
        "target_step": int(target) if target is not None else None,
        "chunk": int(chunk) if chunk is not None else None,
        "steps_this_job": run.get("steps_completed"),
        "runner_steps_completed": seen["steps_completed"],
        "runner_finite": seen["finite"],
        "checkpoint_step": ckpt_step,
        "rc": run.get("rc"),
        "wall_s": run.get("wall_s"),
        "s_per_step": run.get("s_per_step"),
        "anchor_re": ANCHOR_RE,
        "resolved_re": RESOLVED_RE,
        "lattice_speed": LATTICE_SPEED,
        "note": (
            "sp1_micro.py writes configuration.precision='fp32' as a constant; "
            "driver.dtype_observed (dtype of the populations entering the collision "
            "kernel) is the authoritative precision of the run"
        ),
    }
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    brief = {
        "name": result.get("name"),
        "arm": arm,
        "case": case,
        "job_index": job_index,
        "rc": run.get("rc"),
        "steps_this_job": run.get("steps_completed"),
        "start_step": result["driver"]["start_step"],
        "checkpoint_step": ckpt_step,
        "target_step": target,
        "wall_s": run.get("wall_s"),
        "s_per_step": run.get("s_per_step"),
        "dtype_observed": seen["dtype"],
        "gate": result.get("analysis", {}).get("gate", {}).get("pass"),
        "out": out,
    }
    print("SP1_D1_JOB " + json.dumps(brief, ensure_ascii=False), flush=True)
    return result


def next_segment(
    arm: str,
    data_dir: str,
    *,
    budget_s: float = JOB_BUDGET_S,
    safety: float = PLAN_SAFETY,
    total_steps: int = D1_STEPS,
    first_s_per_step: float | None = None,
    resume_from: int | None = None,
    job_index: int | None = None,
    checkpoint_io: str = "torch",
    checkpoint_interval: int | None = None,
) -> dict[str, Any]:
    """Next job of an arm, derived from the job JSON files already on disk.

    The chunk of the next job is sized from the measured s/step of the last
    job (which includes the set-up and the checkpoint I/O, so it is
    conservative).  A job that was stopped by the soft budget leaves a
    checkpoint at the last chunk boundary and the next job resumes there.
    """
    files = sorted(Path(data_dir).glob(f"D1_{arm}_j*.json"))
    jobs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    jobs.sort(key=lambda j: int(j["driver"].get("job_index", 1)))
    if jobs:
        last = jobs[-1]
        drv = last["driver"]
        done = int(last["run"]["steps_completed"])
        rc = int(last["run"]["rc"])
        ckpt = drv.get("checkpoint_step")
        if rc == 0:
            start = int(drv["start_step"]) + done
        elif ckpt is not None:
            start = int(ckpt)
        else:
            start = int(drv["start_step"])  # nothing survived: redo the segment
        s_per_step = float(last["run"]["s_per_step"])
    else:
        start = 0
        s_per_step = float(first_s_per_step or 1.0)
    if resume_from is not None:
        start = int(resume_from)
    index = int(job_index or len(jobs) + 1)
    if start >= total_steps:
        return {"arm": arm, "done": True, "start": start, "jobs": len(jobs)}
    chunk = chunk_size(s_per_step, budget_s, safety)
    target = min(start + chunk, total_steps)
    out = f"{data_dir}/D1_{arm}_j{index:02d}.json"
    ckpt_path = f"ckpt/{arm}.pt"
    return {
        "arm": arm,
        "done": False,
        "job_index": index,
        "start": start,
        "target": target,
        "chunk": chunk,
        "s_per_step": s_per_step,
        "out": out,
        "ckpt": ckpt_path,
        "command": job_command(
            arm=arm,
            case=None,
            job_index=index,
            start=start,
            target=target,
            chunk=chunk,
            threads=D1_THREADS,
            budget_s=budget_s,
            out=out,
            ckpt=ckpt_path,
            probe=False,
            checkpoint_io=checkpoint_io,
            checkpoint_interval=checkpoint_interval,
        ),
    }


def job_command(
    *,
    arm: str | None,
    case: str | None,
    job_index: int,
    start: int,
    target: int | None,
    chunk: int | None,
    threads: int | None,
    budget_s: float,
    out: str,
    ckpt: str | None,
    probe: bool,
    checkpoint_io: str = "torch",
    checkpoint_interval: int | None = None,
) -> str:
    """Shell command of one job, run from the root of the staged tree."""
    parts = [
        "PYTHONPATH=src:tools/suboff_accuracy",
        "python3 tools/suboff_accuracy/sp1_d1_run.py job",
    ]
    if arm is not None:
        parts.append(f"--arm {arm}")
    if case is not None:
        parts.append(f"--case {case}")
    parts.append(f"--job-index {int(job_index)}")
    parts.append(f"--start {int(start)}")
    if target is not None:
        parts.append(f"--target {int(target)}")
    if chunk is not None:
        parts.append(f"--chunk {int(chunk)}")
    if threads is not None:
        parts.append(f"--threads {int(threads)}")
    parts.append(f"--budget-s {float(budget_s):.0f}")
    parts.append(f"--out {out}")
    if ckpt:
        parts.append(f"--ckpt {ckpt}")
    if probe:
        parts.append("--probe")
    if checkpoint_io != "torch":
        parts.append(f"--checkpoint-io {checkpoint_io}")
    if checkpoint_interval is not None:
        parts.append(f"--checkpoint-interval {int(checkpoint_interval)}")
    return " ".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="sub", required=True)

    pp = sub.add_parser("plan", help="checkpoint split plan for a measured s/step")
    pp.add_argument("--s-per-step", type=float, required=True)
    pp.add_argument("--total", type=int, default=D1_STEPS)
    pp.add_argument("--budget-s", type=float, default=JOB_BUDGET_S)
    pp.add_argument("--safety", type=float, default=PLAN_SAFETY)
    pp.add_argument("--start", type=int, default=0)
    pp.add_argument("--json-out", default=None)

    pc = sub.add_parser("cmd", help="print the shell command of one job")
    pc.add_argument("--arm", choices=sorted(ARMS), default=None)
    pc.add_argument("--case", choices=sorted(set(D2_CASES) | set(D2_CONTROLS)), default=None)
    pc.add_argument("--job-index", type=int, default=1)
    pc.add_argument("--start", type=int, default=0)
    pc.add_argument("--target", type=int, default=None)
    pc.add_argument("--chunk", type=int, default=None)
    pc.add_argument("--threads", type=int, default=None)
    pc.add_argument("--budget-s", type=float, default=JOB_BUDGET_S)
    pc.add_argument("--out", required=True)
    pc.add_argument("--ckpt", default=None)
    pc.add_argument("--probe", action="store_true")
    pc.add_argument("--checkpoint-io", choices=("torch", "numpy"), default="torch")
    pc.add_argument("--checkpoint-interval", type=int, default=None)

    pn = sub.add_parser("next", help="next job of an arm from the JSON files on disk")
    pn.add_argument("--arm", choices=sorted(ARMS), required=True)
    pn.add_argument("--data-dir", default="docs/suboff_accuracy/SP1_data")
    pn.add_argument("--budget-s", type=float, default=JOB_BUDGET_S)
    pn.add_argument("--safety", type=float, default=PLAN_SAFETY)
    pn.add_argument("--first-s-per-step", type=float, default=None)
    pn.add_argument("--resume-from", type=int, default=None)
    pn.add_argument("--job-index", type=int, default=None)
    pn.add_argument("--checkpoint-io", choices=("torch", "numpy"), default="torch")
    pn.add_argument("--checkpoint-interval", type=int, default=None)

    pj = sub.add_parser("job", help="run one job (node side)")
    pj.add_argument("--arm", choices=sorted(ARMS), default=None)
    pj.add_argument("--case", choices=sorted(set(D2_CASES) | set(D2_CONTROLS)), default=None)
    pj.add_argument("--job-index", type=int, default=1)
    pj.add_argument("--start", type=int, default=0)
    pj.add_argument("--target", type=int, default=None)
    pj.add_argument("--chunk", type=int, default=None)
    pj.add_argument("--threads", type=int, default=None)
    pj.add_argument("--budget-s", type=float, default=JOB_BUDGET_S)
    pj.add_argument("--out", required=True)
    pj.add_argument("--ckpt", default=None)
    pj.add_argument("--probe", action="store_true")
    pj.add_argument("--checkpoint-io", choices=("torch", "numpy"), default="torch")
    pj.add_argument("--checkpoint-interval", type=int, default=None)
    pj.add_argument("--refuse-arch", default=None)

    a = p.parse_args()
    if a.sub == "plan":
        plan = split_plan(a.s_per_step, total_steps=a.total, budget_s=a.budget_s, safety=a.safety, start=a.start)
        print(plan_markdown(plan))
        if a.json_out:
            Path(a.json_out).write_text(json.dumps(plan, indent=1), encoding="utf-8")
        return
    if a.sub == "next":
        seg = next_segment(
            a.arm,
            a.data_dir,
            budget_s=a.budget_s,
            safety=a.safety,
            first_s_per_step=a.first_s_per_step,
            resume_from=a.resume_from,
            job_index=a.job_index,
            checkpoint_io=a.checkpoint_io,
            checkpoint_interval=a.checkpoint_interval,
        )
        print(json.dumps(seg, ensure_ascii=False))
        return
    if a.sub == "cmd":
        print(
            job_command(
                arm=a.arm,
                case=a.case,
                job_index=a.job_index,
                start=a.start,
                target=a.target,
                chunk=a.chunk,
                threads=a.threads,
                budget_s=a.budget_s,
                out=a.out,
                ckpt=a.ckpt,
                probe=a.probe,
                checkpoint_io=a.checkpoint_io,
                checkpoint_interval=a.checkpoint_interval,
            )
        )
        return
    run_job(
        arm=a.arm,
        case=a.case,
        job_index=a.job_index,
        start=a.start,
        target=a.target,
        chunk=a.chunk,
        threads=a.threads,
        budget_s=a.budget_s,
        out=a.out,
        ckpt=a.ckpt,
        probe=a.probe,
        checkpoint_io=a.checkpoint_io,
        checkpoint_interval=a.checkpoint_interval,
        refuse_arch=a.refuse_arch,
    )


if __name__ == "__main__":
    main()
