#!/usr/bin/env python3
"""SP1-D1b job definitions and remote command builder.

The lane has two parts:

* **R term** (this delivery): does a checkpoint restart reproduce the
  uninterrupted trajectory?  Arms ``F`` (both boundary switches) and ``B``
  (base) are run at L=30 in fp64: one main job ``1 -> N`` saving a checkpoint
  at ``N - 100`` and one resume job ``N - 100 -> N`` in a new process.
* **attribution arms** (deferred to a separate delivery): ``E``, ``S``, ``C``,
  ``E32``.  Their definitions are kept here for continuity, but no job is
  issued for them by this lane.

``sp1_d1b_run.py`` only *builds* commands; submission is a separate explicit
step so that the lane cannot accidentally fan out compute.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

SCHEMA = "suboff-accuracy/sp1-d1b-run/v1"

#: Full arm table (R arms + deferred attribution arms).
ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "B": {"far_field_once": False, "inlet_sponge": False, "dtype": "fp64"},
    "E": {"far_field_once": True, "inlet_sponge": False, "dtype": "fp64"},
    "S": {"far_field_once": False, "inlet_sponge": True, "dtype": "fp64"},
    "F": {"far_field_once": True, "inlet_sponge": True, "dtype": "fp64"},
    "C": {"far_field_once": False, "inlet_sponge": False, "dtype": "fp64", "channel": True},
    "E32": {"far_field_once": True, "inlet_sponge": False, "dtype": "fp32"},
}

#: Arms used by the restart-consistency (R) term.
R_ARMS: tuple[str, ...] = ("F", "B")

#: Arms deferred to a separate delivery; defined, never submitted here.
ATTRIBUTION_ARMS: tuple[str, ...] = ("E", "S", "C", "E32")

R_L = 30.0
R_STEPS = 700
R_CHECKPOINT_STEP = 600
R_THREADS = 8
R_DTYPE = "float64"


def arm_flags(arm: str) -> dict[str, bool]:
    """Boundary-switch values of an arm (``channel`` is not a runner switch)."""
    if arm not in ARM_CONFIGS:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = ARM_CONFIGS[arm]
    return {
        "far_field_once": bool(cfg["far_field_once"]),
        "inlet_sponge": bool(cfg["inlet_sponge"]),
    }


def job_prefix(arm: str, part: str, lane: str = "sasp1_d1b") -> str:
    """Stable run-id prefix for one R-term job."""
    return f"{lane}_{arm.lower()}_{part}"


def probe_command(
    *,
    arm: str = "B",
    L: float = R_L,
    steps: int = 50,
    threads: int = R_THREADS,
    dtype: str = R_DTYPE,
    out: str = "d1b_out/probe.json",
) -> str:
    return (
        "PYTHONPATH=src python3 tools/suboff_accuracy/sp1_d1b_restart.py "
        f"--phase probe --arm {arm} --L {L:g} --steps {int(steps)} "
        f"--threads {int(threads)} --dtype {dtype} --out {out}"
    )


def main_command(
    *,
    arm: str,
    L: float = R_L,
    steps: int = R_STEPS,
    checkpoint_step: int = R_CHECKPOINT_STEP,
    threads: int = R_THREADS,
    dtype: str = R_DTYPE,
    ckpt: str = "d1b_out/ckpt_main.pt",
    ckpt_out: str = "d1b_out/ckpt_step.pt",
    out: str = "d1b_out/main.json",
) -> str:
    return (
        "PYTHONPATH=src python3 tools/suboff_accuracy/sp1_d1b_restart.py "
        f"--phase main --arm {arm} --L {L:g} --steps {int(steps)} "
        f"--threads {int(threads)} --dtype {dtype} --ckpt {ckpt} "
        f"--checkpoint-interval {int(checkpoint_step)} "
        f"--checkpoint-step {int(checkpoint_step)} --ckpt-out {ckpt_out} "
        f"--out {out}"
    )


def resume_command(
    *,
    arm: str,
    L: float = R_L,
    steps: int = R_STEPS,
    threads: int = R_THREADS,
    dtype: str = R_DTYPE,
    ckpt: str = "d1b_out/ckpt_step.pt",
    ref_records: str | None = "d1b_out/ref_main.json",
    ref_final_ckpt: str | None = "d1b_out/ckpt_final_ref.pt",
    out: str = "d1b_out/resume.json",
    repeat: bool = False,
) -> str:
    parts = [
        "PYTHONPATH=src python3 tools/suboff_accuracy/sp1_d1b_restart.py",
        "--phase", "resume-repeat" if repeat else "resume",
        "--arm", arm,
        "--L", f"{L:g}",
        "--steps", str(int(steps)),
        "--threads", str(int(threads)),
        "--dtype", dtype,
        "--ckpt", ckpt,
        "--out", out,
    ]
    if not repeat and ref_records:
        parts += ["--ref-records", ref_records]
    if not repeat and ref_final_ckpt:
        parts += ["--ref-final-ckpt", ref_final_ckpt]
    if repeat and ref_records:
        parts += ["--ref-records", ref_records]
    return " ".join(parts)


def job_plan(arm: str) -> list[dict[str, Any]]:
    """Ordered command descriptors for one R-term arm (not submitted here)."""
    return [
        {
            "part": "main",
            "prefix": job_prefix(arm, "r_main"),
            "steps": R_STEPS,
            "checkpoint_step": R_CHECKPOINT_STEP,
            "command": main_command(arm=arm),
        },
        {
            "part": "resume",
            "prefix": job_prefix(arm, "r_resume"),
            "steps": R_STEPS,
            "checkpoint_step": R_CHECKPOINT_STEP,
            "command": resume_command(arm=arm, repeat=True),
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="SP1-D1b R-term command builder")
    ap.add_argument("--print", action="store_true", help="print the R-term job plan as JSON")
    ap.add_argument("--arm", default=None, choices=sorted(ARM_CONFIGS))
    a = ap.parse_args()
    if not a.print:
        print(__doc__)
        return 0
    arms = (a.arm,) if a.arm else R_ARMS
    print(json.dumps({"schema": SCHEMA, "r_arms": list(R_ARMS), "jobs": {arm: job_plan(arm) for arm in arms}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
