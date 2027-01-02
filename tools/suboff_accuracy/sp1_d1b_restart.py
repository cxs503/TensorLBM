#!/usr/bin/env python3
"""SP1-D1b restart-consistency checker and remote job driver.

Question
--------
Does a SUBOFF wall-model LES run that is *resumed from a checkpoint* reproduce,
step by step, the trajectory of an uninterrupted run that saved that checkpoint?

The checker is deliberately redundant:

* a **continuous** run (one call, ``1 -> steps``) is the reference;
* a **same-process resume** (run to the checkpoint step, then call again with
  ``resume=True`` in the same Python process) isolates in-process state;
* a **new-process resume** (a fresh interpreter resumes from the saved
  checkpoint) isolates cross-process state.

Every step is fingerprinted through a passive hook on the runner's
control-volume observer: a SHA-256 digest of the populations tensor (bitwise
identity), the population max-abs amplitude, the kinetic energy, and the
control-volume force channels.  A divergence is reported by first differing
step, the field amplitude ratio at that step and the maximum relative
difference of each scalar channel.

Arms
----
``B`` is the base configuration; ``F`` enables both boundary switches
(``far_field_once`` + ``inlet_sponge``), i.e. the configuration that was
suspected of a checkpoint-restart artifact.  Both run in fp64.

CLI phases
----------
``inseat``        run the whole L=16 continuous / same-process / new-process
                  comparison for one arm in the current interpreter;
``probe``         run a short timing probe and emit a timing receipt;
``main``          run ``1 -> steps`` saving a checkpoint at ``--checkpoint-step``
                  (and the end), emitting per-step records (continuous side);
``resume``        resume from a checkpoint to ``--steps`` in a fresh process and
                  compare against ``--ref-records`` (resumed side);
``resume-repeat`` run the ``resume`` job twice in two fresh subprocesses to
                  measure intrinsic run-to-run repeatability.

No accuracy claim is made here; this tool only decides restart consistency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensorlbm import suboff_wallmodel_les_runner as R  # noqa: E402

SCHEMA = "suboff-accuracy/sp1-d1b/v1"

#: Fixed physical / numerical anchor shared with the SP1-D1 lane.
ANCHOR_RE = 1.1647e7
RESOLVED_RE = 1.0e5
LATTICE_SPEED = 0.06

#: Arm definitions: ``B`` is base (no boundary switch), ``F`` is both switches.
ARM_FLAGS: dict[str, dict[str, bool]] = {
    "B": {"inlet_sponge": False, "far_field_once": False},
    "F": {"inlet_sponge": True, "far_field_once": True},
}
ARM_DESCRIPTION: dict[str, str] = {
    "B": "base: far_field_once=False, inlet_sponge=False (fp64)",
    "F": "both boundary switches: far_field_once=True, inlet_sponge=True (fp64)",
}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def grid_for(L: float) -> tuple[int, int, int]:
    """Grid ``(nx, ny, nz) = (2L, L, L)`` used by the micro-run lane."""
    return (int(round(2 * L)), int(round(L)), int(round(L)))


def build_kwargs(
    arm: str,
    *,
    L: float,
    steps: int,
    checkpoint_path: str | os.PathLike[str] | None = None,
    resume: bool = False,
    checkpoint_interval: int | None = None,
) -> dict[str, Any]:
    """Keyword arguments of :class:`SuboffWallModelLesConfig` for one job."""
    if arm not in ARM_FLAGS:
        raise ValueError(f"unknown arm {arm!r}")
    flags = ARM_FLAGS[arm]
    nx, ny, nz = grid_for(L)
    kwargs: dict[str, Any] = {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "hull_length": float(L),
        "hull_type": "BARE_HULL",
        "mesh_source": "suboff",
        "reynolds": ANCHOR_RE,
        "resolved_reynolds": RESOLVED_RE,
        "lattice_speed": LATTICE_SPEED,
        "wall_law": "reichardt",
        "wall_mode": "wall_model_slip",
        "ramp_steps": 300,
        "smagorinsky_cs": 0.05,
        "positivity_limiter": True,
        "solid_handling": "marine_bounce",
        "collision_kernel": "bgk_smag",
        "sponge_width": 8,
        "sponge_strength": 0.2,
        "cv_margin": 8,
        "steps": int(steps),
        "warmup_steps": 0,
        "report_interval": 0,
        "wall_diagnostic_interval": 10**9,
        "device": "cpu",
        "ct_reference": 0.0,
        "reference_source": "none (SP1-D1b restart-consistency check; no accuracy claim)",
        "inlet_sponge": bool(flags["inlet_sponge"]),
        "far_field_once": bool(flags["far_field_once"]),
        "resume": bool(resume),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
    }
    if checkpoint_interval is not None:
        kwargs["checkpoint_interval"] = int(checkpoint_interval)
    return kwargs


def build_config(arm: str, **kw: Any) -> "R.SuboffWallModelLesConfig":
    config = R.SuboffWallModelLesConfig(**build_kwargs(arm, **kw))
    config.validate()
    return config


def force_denominator(L: float, lattice_speed: float = LATTICE_SPEED) -> float:
    """``0.5 * u^2 * S_analytic(L)`` used to normalise the force channels."""
    return 0.5 * float(lattice_speed) ** 2 * float(R.analytic_bare_hull_area(float(L)))


# --------------------------------------------------------------------------- #
# Per-step fingerprint probe
# --------------------------------------------------------------------------- #
def tensor_digest(t: torch.Tensor) -> str:
    """Short hexadecimal digest of a populations tensor (exact bits)."""
    arr = t.detach().to("cpu").contiguous().to(torch.float64).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


class StepProbe:
    """Passive per-step recorder installed on the control-volume observer."""

    def __init__(
        self,
        *,
        start_step: int = 0,
        denominator: float = 1.0,
        keep_fields_from: int | None = None,
    ) -> None:
        self.start_step = int(start_step)
        self.denominator = float(denominator)
        self.keep_fields_from = keep_fields_from
        self.records: list[dict[str, Any]] = []
        self.fields: dict[int, torch.Tensor] = {}
        self._orig: Any = None

    def install(self) -> None:
        self._orig = R.observe_control_volume_force
        orig = self._orig
        probe = self

        def hook(old: Any, f: Any, post: Any, cv: Any, **kw: Any) -> Any:
            result = orig(old, f, post, cv, **kw)
            step = probe.start_step + len(probe.records) + 1
            rho, ux, uy, uz = R.macroscopic3d(f)
            ke = 0.5 * float((rho * (ux * ux + uy * uy + uz * uz)).sum().item())
            force_x = float(result.force_on_body[0].item())
            probe.records.append(
                {
                    "step": int(step),
                    "digest": tensor_digest(f),
                    "f_max_abs": float(f.detach().abs().max().item()),
                    "ke": float(ke),
                    "force_x": force_x,
                    "ct_cv": force_x / probe.denominator,
                    "import_x": float(result.momentum_import[0].item()),
                    "change_x": float(result.fluid_momentum_change[0].item()),
                }
            )
            if probe.keep_fields_from is not None and step >= probe.keep_fields_from:
                probe.fields[int(step)] = f.detach().to("cpu").clone()
            return result

        R.observe_control_volume_force = hook

    def restore(self) -> None:
        if self._orig is not None:
            R.observe_control_volume_force = self._orig
            self._orig = None


# --------------------------------------------------------------------------- #
# Segment runner
# --------------------------------------------------------------------------- #
def checkpoint_step_of(path: str | os.PathLike[str]) -> int:
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    return int(state["step"])


def run_segment(
    arm: str,
    *,
    L: float,
    steps: int,
    checkpoint_path: str | os.PathLike[str] | None = None,
    resume: bool = False,
    checkpoint_interval: int | None = None,
    capture_checkpoint_step: int | None = None,
    capture_checkpoint_path: str | os.PathLike[str] | None = None,
    keep_fields_from: int | None = None,
    threads: int = 1,
    dtype: str = "float64",
) -> dict[str, Any]:
    """Run one segment of the runner with the step probe installed."""
    torch.set_num_threads(int(threads))
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(getattr(torch, dtype))
    start_step = 0
    if resume:
        if not checkpoint_path:
            raise ValueError("resume requires checkpoint_path")
        start_step = checkpoint_step_of(checkpoint_path)
    config = build_config(
        arm,
        L=L,
        steps=steps,
        checkpoint_path=checkpoint_path,
        resume=resume,
        checkpoint_interval=checkpoint_interval,
    )
    probe = StepProbe(
        start_step=start_step,
        denominator=force_denominator(L),
        keep_fields_from=keep_fields_from,
    )
    probe.install()
    orig_save = R.atomic_torch_save
    if capture_checkpoint_step is not None:
        if capture_checkpoint_path is None:
            raise ValueError("capture_checkpoint_step requires capture_checkpoint_path")
        capture_step = int(capture_checkpoint_step)
        capture_path = str(capture_checkpoint_path)

        def saver(payload: Any, path: Any) -> Any:
            written = orig_save(payload, path)
            if int(payload["step"]) == capture_step:
                orig_save(payload, capture_path)
            return written

        R.atomic_torch_save = saver

    t0 = time.time()
    rc = 0
    error_type: str | None = None
    artifact: dict[str, Any] | None = None
    try:
        artifact = R.run_suboff_wallmodel_les(config)
    except Exception as exc:  # report the type only, never the message text
        rc = 4
        error_type = type(exc).__name__
    finally:
        wall_s = time.time() - t0
        probe.restore()
        R.atomic_torch_save = orig_save
        torch.set_default_dtype(prev_dtype)

    n_steps = len(probe.records)
    result_block = (artifact or {}).get("result", {}) if isinstance(artifact, dict) else {}
    return {
        "schema": SCHEMA,
        "arm": arm,
        "L": float(L),
        "grid": list(grid_for(L)),
        "steps_requested": int(steps),
        "resume": bool(resume),
        "start_step": int(start_step),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_interval": int(checkpoint_interval) if checkpoint_interval is not None else None,
        "dtype": dtype,
        "threads": int(threads),
        "rc": rc,
        "error_type": error_type,
        "wall_s": float(wall_s),
        "steps_recorded": n_steps,
        "s_per_step": (float(wall_s) / n_steps) if n_steps else None,
        "steps_completed": result_block.get("steps_completed"),
        "finite": result_block.get("finite"),
        "records": probe.records,
        "_fields": probe.fields,
    }


def strip_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serialisable copy of a segment result."""
    out = {k: v for k, v in payload.items() if not k.startswith("_")}
    return out


# --------------------------------------------------------------------------- #
# Comparison helpers
# --------------------------------------------------------------------------- #
def _rel(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / scale


def compare_records(
    ref: list[dict[str, Any]],
    test: list[dict[str, Any]],
    *,
    tolerate_missing: bool = False,
) -> dict[str, Any]:
    """Compare two per-step record lists over their common step window.

    Returns first divergent step (digest mismatch), amplitude ratio there, and
    the maximum relative difference of each scalar channel.  ``tolerate_missing``
    allows the test series to be a suffix (e.g. a resumed segment).
    """
    ref_by = {int(r["step"]): r for r in ref}
    test_by = {int(r["step"]): r for r in test}
    steps = sorted(set(ref_by) & set(test_by))
    missing_ref = sorted(set(test_by) - set(ref_by))
    missing_test = sorted(set(ref_by) - set(test_by))
    if not steps:
        return {
            "matched_steps": 0,
            "first_divergence_step": None,
            "amplitude_ratio_at_divergence": None,
            "max_rel_diff": {},
            "missing_in_ref": missing_ref[:5],
            "missing_in_test": missing_test[:5],
        }
    first_div: int | None = None
    amp_ratio: float | None = None
    max_rel: dict[str, float] = {
        "ke": 0.0,
        "ct_cv": 0.0,
        "f_max_abs": 0.0,
        "force_x": 0.0,
    }
    max_rel_step: dict[str, int] = {k: steps[0] for k in max_rel}
    n_identical = 0
    for s in steps:
        r, t = ref_by[s], test_by[s]
        if r["digest"] == t["digest"]:
            n_identical += 1
        elif first_div is None:
            first_div = s
            denom = r["f_max_abs"]
            amp_ratio = (t["f_max_abs"] / denom) if denom else None
        for key in max_rel:
            d = _rel(r[key], t[key])
            if d > max_rel[key]:
                max_rel[key] = d
                max_rel_step[key] = s
    if not tolerate_missing and (missing_ref or missing_test):
        raise ValueError(
            f"step windows differ: missing_in_ref={missing_ref[:3]} "
            f"missing_in_test={missing_test[:3]}"
        )
    return {
        "matched_steps": len(steps),
        "step_window": [steps[0], steps[-1]],
        "bitwise_identical_steps": n_identical,
        "first_divergence_step": first_div,
        "amplitude_ratio_at_divergence": amp_ratio,
        "max_rel_diff": max_rel,
        "max_rel_diff_step": max_rel_step,
        "missing_in_ref": missing_ref[:5],
        "missing_in_test": missing_test[:5],
    }


def compare_fields(
    ref_fields: dict[int, torch.Tensor],
    test_fields: dict[int, torch.Tensor],
) -> dict[str, Any]:
    """Per-step relative sup-norm field difference over a common step window."""
    steps = sorted(set(ref_fields) & set(test_fields))
    if not steps:
        return {"matched_steps": 0, "max_rel_field_diff": None, "first_divergence_step": None}
    worst = 0.0
    worst_step = steps[0]
    first_div: int | None = None
    for s in steps:
        a = ref_fields[s].detach().to("cpu")
        b = test_fields[s].detach().to("cpu")
        denom = float(a.abs().max().item())
        diff = float((b - a).abs().max().item())
        rel = (diff / denom) if denom > 0.0 else 0.0
        if diff > 0.0 and first_div is None:
            first_div = s
        if rel > worst:
            worst = rel
            worst_step = s
    return {
        "matched_steps": len(steps),
        "first_divergence_step": first_div,
        "max_rel_field_diff": worst,
        "max_rel_field_diff_step": worst_step,
    }


def stitch_jump_detector(
    series: list[float],
    stitch_step: int,
    *,
    window: int = 10,
) -> dict[str, Any]:
    """Detect a discontinuity of a per-step scalar series at a stitch boundary.

    ``series`` is indexed by step (``series[0]`` is step 1).  The boundary jump
    is ``|series[stitch_step] - series[stitch_step - 1]|``.  Its reference scale
    is the median of the ``window`` step-to-step increments strictly *before*
    the boundary (so a post-stitch oscillation cannot inflate the scale).  A
    jump is reported when the boundary increment exceeds 50x that scale.
    """
    if stitch_step <= 0 or stitch_step >= len(series):
        return {"valid": False, "jump_ratio": None, "jump_detected": False}
    diffs: list[float] = []
    lo = max(1, stitch_step - window)
    for i in range(lo, stitch_step):
        diffs.append(abs(series[i] - series[i - 1]))
    diffs.sort()
    n = len(diffs)
    if n == 0:
        scale = 0.0
    elif n % 2 == 1:
        scale = diffs[n // 2]
    else:
        scale = 0.5 * (diffs[n // 2 - 1] + diffs[n // 2])
    jump = abs(series[stitch_step] - series[stitch_step - 1])
    if scale > 0.0:
        ratio = jump / scale
        detected = ratio > 50.0
    else:
        ratio = None
        detected = jump > 0.0
    return {"valid": True, "jump": jump, "scale": scale, "jump_ratio": ratio, "jump_detected": bool(detected)}


# --------------------------------------------------------------------------- #
# In-seat (L=16) comparison
# --------------------------------------------------------------------------- #
def _write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)


def run_inseat_arm(
    arm: str,
    *,
    L: float = 16.0,
    pre_steps: int = 60,
    post_steps: int = 20,
    threads: int = 1,
    workdir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Continuous vs same-process vs new-process restart comparison for one arm."""
    total = pre_steps + post_steps
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix=f"sp1_d1b_{arm}_"))
    tmp.mkdir(parents=True, exist_ok=True)
    ckpt_main = tmp / "ckpt60.pt"
    ckpt_same = tmp / "ckpt60_same.pt"
    ckpt_new = tmp / "ckpt60_new.pt"

    # 1) uninterrupted reference 1 -> total
    cont = run_segment(
        arm, L=L, steps=total, threads=threads, keep_fields_from=pre_steps + 1
    )

    # 2) run to the checkpoint step and save the checkpoint there
    main = run_segment(
        arm,
        L=L,
        steps=pre_steps,
        checkpoint_path=ckpt_main,
        checkpoint_interval=pre_steps,
        threads=threads,
    )
    if main["rc"] != 0:
        return {
            "arm": arm,
            "error_type": main["error_type"],
            "stage": "main",
            "completed": False,
        }

    # 3) same-process resume from a copy of the checkpoint
    shutil.copy2(ckpt_main, ckpt_same)
    same = run_segment(
        arm,
        L=L,
        steps=total,
        checkpoint_path=ckpt_same,
        resume=True,
        checkpoint_interval=total,
        threads=threads,
        keep_fields_from=pre_steps + 1,
    )

    # 4) new-process resume from another copy of the checkpoint
    shutil.copy2(ckpt_main, ckpt_new)
    new_json = tmp / "new_process.json"
    new_fields = tmp / "new_process_fields.pt"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--phase",
        "resume",
        "--arm",
        arm,
        "--L",
        str(L),
        "--steps",
        str(total),
        "--ckpt",
        str(ckpt_new),
        "--threads",
        str(threads),
        "--out",
        str(new_json),
        "--fields-out",
        str(new_fields),
        "--keep-fields-from",
        str(pre_steps + 1),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not new_json.exists():
        return {
            "arm": arm,
            "stage": "new-process",
            "proc_rc": proc.returncode,
            "completed": False,
        }
    new = json.loads(new_json.read_text(encoding="utf-8"))

    # 5) comparisons
    window = list(range(pre_steps + 1, total + 1))
    cont_window = [r for r in cont["records"] if r["step"] in window]
    same_window = [r for r in same["records"] if r["step"] in window]
    new_window = [r for r in new["records"] if r["step"] in window]
    prefix_ref = [r for r in cont["records"] if r["step"] <= pre_steps]
    prefix_main = [r for r in main["records"] if r["step"] <= pre_steps]

    same_cmp = compare_records(cont_window, same_window)
    new_cmp = compare_records(cont_window, new_window)
    prefix_cmp = compare_records(prefix_ref, prefix_main)

    same_fields = compare_fields(cont["_fields"], same.get("_fields", {}))
    new_fields_map: dict[int, torch.Tensor] = {}
    if new_fields.exists():
        new_fields_map = torch.load(str(new_fields), map_location="cpu", weights_only=False)
    new_fields_cmp = compare_fields(cont["_fields"], new_fields_map)

    # stitch jump detector on the ct_cv series across the checkpoint boundary
    series_same = [r["ct_cv"] for r in (cont["records"][:pre_steps] + same_window)]
    stitch_same = stitch_jump_detector(series_same, pre_steps + 1)

    result = {
        "schema": SCHEMA,
        "phase": "inseat",
        "arm": arm,
        "L": float(L),
        "grid": list(grid_for(L)),
        "pre_steps": int(pre_steps),
        "post_steps": int(post_steps),
        "threads": int(threads),
        "dtype": "float64",
        "wall_s": {
            "continuous": cont["wall_s"],
            "main": main["wall_s"],
            "same_process_resume": same["wall_s"],
            "new_process_resume": float(new["timing"]["wall_s"]),
        },
        "continuous_vs_same_process": same_cmp,
        "continuous_vs_new_process": new_cmp,
        "continuous_field_vs_same_process": same_fields,
        "continuous_field_vs_new_process": new_fields_cmp,
        "prefix_continuous_vs_main": prefix_cmp,
        "stitch_jump_same_process": stitch_same,
        "records": {
            "continuous_window": cont_window,
            "same_process_window": same_window,
            "new_process_window": new_window,
        },
    }
    _write_json(tmp / "inseat.json", result)
    return result


def run_inseat(
    arms: tuple[str, ...] = ("F", "B"),
    *,
    L: float = 16.0,
    pre_steps: int = 60,
    post_steps: int = 20,
    threads: int = 1,
    out: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "phase": "inseat",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "L": float(L),
        "pre_steps": int(pre_steps),
        "post_steps": int(post_steps),
        "threads": int(threads),
        "arms": {},
    }
    for arm in arms:
        payload["arms"][arm] = run_inseat_arm(
            arm, L=L, pre_steps=pre_steps, post_steps=post_steps, threads=threads
        )
    if out:
        _write_json(out, payload)
    return payload


# --------------------------------------------------------------------------- #
# CLI helpers for the remote job phases
# --------------------------------------------------------------------------- #
def _timing_block(seg: dict[str, Any]) -> dict[str, Any]:
    return {
        "rc": seg["rc"],
        "error_type": seg["error_type"],
        "steps_recorded": seg["steps_recorded"],
        "wall_s": seg["wall_s"],
        "s_per_step": seg["s_per_step"],
        "steps_completed": seg["steps_completed"],
        "finite": seg["finite"],
    }


def phase_probe(a: argparse.Namespace) -> dict[str, Any]:
    seg = run_segment(
        a.arm, L=a.L, steps=a.steps, threads=a.threads, dtype=a.dtype
    )
    out = {
        "schema": SCHEMA,
        "phase": "probe",
        "arm": a.arm,
        "L": float(a.L),
        "grid": list(grid_for(a.L)),
        "dtype": a.dtype,
        "threads": int(a.threads),
        "timing": _timing_block(seg),
        "projected_seconds_for_steps": (
            float(seg["s_per_step"]) * a.project_steps
            if seg["s_per_step"] is not None
            else None
        ),
        "project_steps": int(a.project_steps),
    }
    return out


def phase_main(a: argparse.Namespace) -> dict[str, Any]:
    seg = run_segment(
        a.arm,
        L=a.L,
        steps=a.steps,
        checkpoint_path=a.ckpt,
        checkpoint_interval=a.checkpoint_interval or int(a.steps),
        capture_checkpoint_step=a.checkpoint_step,
        capture_checkpoint_path=a.checkpoint_out,
        threads=a.threads,
        dtype=a.dtype,
    )
    out = {
        "schema": SCHEMA,
        "phase": "main",
        "arm": a.arm,
        "L": float(a.L),
        "grid": list(grid_for(a.L)),
        "dtype": a.dtype,
        "threads": int(a.threads),
        "checkpoint_step": int(a.checkpoint_step),
        "steps_requested": int(a.steps),
        "timing": _timing_block(seg),
        "records": seg["records"],
    }
    return out


def phase_resume(a: argparse.Namespace) -> dict[str, Any]:
    seg = run_segment(
        a.arm,
        L=a.L,
        steps=a.steps,
        checkpoint_path=a.ckpt,
        resume=True,
        checkpoint_interval=a.checkpoint_interval or int(a.steps),
        threads=a.threads,
        dtype=a.dtype,
        keep_fields_from=a.keep_fields_from,
    )
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "phase": "resume",
        "arm": a.arm,
        "L": float(a.L),
        "grid": list(grid_for(a.L)),
        "dtype": a.dtype,
        "threads": int(a.threads),
        "resumed_from_step": seg["start_step"],
        "steps_requested": int(a.steps),
        "timing": _timing_block(seg),
        "records": seg["records"],
    }
    if a.fields_out and seg["_fields"]:
        torch.save(seg["_fields"], a.fields_out)
    if a.ref_records:
        ref = json.loads(Path(a.ref_records).read_text(encoding="utf-8"))
        window = [r for r in seg["records"]]
        out["comparison_vs_ref"] = compare_records(
            ref.get("records", []), window, tolerate_missing=True
        )
    if a.ref_final_ckpt and Path(a.ref_final_ckpt).exists():
        state = torch.load(a.ref_final_ckpt, map_location="cpu", weights_only=True)
        ref_f = state["populations"]
        last = sorted(seg["_fields"])
        if last:
            test_f = seg["_fields"][last[-1]]
            denom = float(ref_f.abs().max().item())
            diff = float((test_f - ref_f).abs().max().item())
            out["final_field_vs_ref"] = {
                "step": int(last[-1]),
                "ref_f_max_abs": denom,
                "rel_inf_diff": (diff / denom) if denom > 0 else None,
            }
    return out


def phase_resume_repeat(a: argparse.Namespace) -> dict[str, Any]:
    """Run the resume twice in two fresh subprocesses to measure repeatability."""
    tmp = Path(tempfile.mkdtemp(prefix="sp1_d1b_repeat_"))
    runs: list[dict[str, Any]] = []
    for i in (1, 2):
        out_json = tmp / f"resume_{i}.json"
        ckpt_copy = tmp / f"ckpt_run{i}.pt"
        shutil.copy2(a.ckpt, ckpt_copy)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--phase",
            "resume",
            "--arm",
            a.arm,
            "--L",
            str(a.L),
            "--steps",
            str(a.steps),
            "--ckpt",
            str(ckpt_copy),
            "--threads",
            str(a.threads),
            "--out",
            str(out_json),
        ]
        if a.ref_records:
            cmd += ["--ref-records", a.ref_records]
        if a.ref_final_ckpt:
            cmd += ["--ref-final-ckpt", a.ref_final_ckpt, "--keep-fields-from", str(a.steps)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0 or not out_json.exists():
            return {
                "schema": SCHEMA,
                "phase": "resume-repeat",
                "arm": a.arm,
                "error": "resume subprocess failed",
                "proc_rc": proc.returncode,
                "completed": False,
            }
        runs.append(json.loads(out_json.read_text(encoding="utf-8")))
    repeat_cmp = compare_records(runs[0]["records"], runs[1]["records"])
    out = {
        "schema": SCHEMA,
        "phase": "resume-repeat",
        "arm": a.arm,
        "L": float(a.L),
        "dtype": a.dtype,
        "threads": int(a.threads),
        "run1_timing": runs[0]["timing"],
        "run2_timing": runs[1]["timing"],
        "repeat_run1_vs_run2": repeat_cmp,
    }
    if a.ref_records:
        ref = json.loads(Path(a.ref_records).read_text(encoding="utf-8"))
        out["comparison_vs_ref_run1"] = compare_records(
            ref.get("records", []), runs[0]["records"], tolerate_missing=True
        )
        out["comparison_vs_ref_run2"] = compare_records(
            ref.get("records", []), runs[1]["records"], tolerate_missing=True
        )
    for i, run in enumerate(runs, 1):
        if "final_field_vs_ref" in run:
            out[f"final_field_vs_ref_run{i}"] = run["final_field_vs_ref"]
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="SP1-D1b checkpoint-restart consistency checker"
    )
    ap.add_argument("--phase", required=True, choices=("inseat", "probe", "main", "resume", "resume-repeat"))
    ap.add_argument("--arm", default="F")
    ap.add_argument("--arms", default="F,B")
    ap.add_argument("--L", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--pre-steps", type=int, default=60)
    ap.add_argument("--post-steps", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--ckpt")
    ap.add_argument("--ckpt-out", dest="checkpoint_out")
    ap.add_argument("--checkpoint-step", type=int, default=600)
    ap.add_argument("--checkpoint-interval", type=int, default=None)
    ap.add_argument("--ref-records", default=None)
    ap.add_argument("--ref-final-ckpt", default=None)
    ap.add_argument("--fields-out", default=None)
    ap.add_argument("--keep-fields-from", type=int, default=None)
    ap.add_argument("--project-steps", type=int, default=700)
    ap.add_argument("--out", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.phase == "inseat":
        arms = tuple(x.strip() for x in a.arms.split(",") if x.strip())
        payload = run_inseat(
            arms,
            L=a.L,
            pre_steps=a.pre_steps,
            post_steps=a.post_steps,
            threads=a.threads,
            out=a.out,
        )
        print(json.dumps({"phase": "inseat", "arms": list(payload["arms"])}))
        return 0
    if a.phase == "probe":
        payload = phase_probe(a)
    elif a.phase == "main":
        if not a.ckpt or not a.checkpoint_out:
            raise SystemExit("--phase main requires --ckpt and --ckpt-out")
        payload = phase_main(a)
    elif a.phase == "resume":
        if not a.ckpt:
            raise SystemExit("--phase resume requires --ckpt")
        payload = phase_resume(a)
    else:
        if not a.ckpt:
            raise SystemExit("--phase resume-repeat requires --ckpt")
        payload = phase_resume_repeat(a)
    if a.out:
        _write_json(a.out, payload)
    print(json.dumps({k: payload.get(k) for k in ("phase", "arm", "L", "timing")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
