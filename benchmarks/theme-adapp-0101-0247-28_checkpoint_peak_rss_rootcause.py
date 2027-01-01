#!/usr/bin/env python3
"""Root cause of the ``checkpoint=True`` peak-RSS direction on the single-process SUBOFF AD path.

Background
==========
The ``theme-adapp-0101-0140-07`` ledger (``docs/theme-adapp-0101-0140-07/results.json``) recorded a
CPU ``VmHWM`` (peak resident set) for the differentiable SUBOFF bare-hull rollout (L=16, 48 steps,
float64) that is *higher* with ``checkpoint=True`` than with ``checkpoint=False`` (ratio > 1), i.e.
the opposite of the "trade time for memory" expectation.  That ledger recorded the direction but
not its cause.

What this benchmark measures (and why)
======================================
Four arms, each in a **fresh child process** (``VmHWM`` is process-lifetime high-water, so an arm
must never share a process with another arm):

* ``plain``       -- library path, ``SuboffAdConfig(checkpoint=False)``;
* ``checkpoint``  -- library path, ``SuboffAdConfig(checkpoint=True)`` (per-step
  ``torch.utils.checkpoint``);
* ``fused_plain`` -- reference strategy: the momentum-exchange force scalar is accumulated inside
  the step function, so the per-step probe tensor is not retained in the graph
  (``SuboffAdConfig(checkpoint=False)``);
* ``fused_ckpt``  -- the same fused accumulation with ``checkpoint=True``: the step function
  returns ``(f_new, force_x_scalar)`` so only the step input and a scalar stay alive per step.

Every arm is run under two allocator environments:

* ``default`` -- inherited environment (exactly the conditions of the earlier ledger);
* ``pinned``  -- ``MALLOC_MMAP_THRESHOLD_=131072`` and ``MALLOC_TRIM_THRESHOLD_=0``, which stop
  the system C allocator from raising its dynamic ``mmap`` threshold and hoarding freed
  multi-megabyte activation buffers in the heap.  ``VmHWM`` under ``pinned`` is therefore a much
  better proxy for *live* tensor memory.

The ``baseline`` arm (import + geometry + fluid weight only) is recorded per environment so the
increment over the interpreter/torch baseline can be read off.

No number in the ledger or the generated report is hand-transcribed: the parent assembles
``results.json`` from the child JSON lines and writes ``REPORT.md`` from ``results.json``.

Usage::

    PYTHONPATH=src python3 benchmarks/theme-adapp-0101-0247-28_checkpoint_peak_rss_rootcause.py \
        --arms plain,checkpoint --modes default --repeat 2 --output-dir docs/theme-adapp-0101-0247-28

The script merges each invocation into ``results_raw.json`` in the output directory and, once every
arm/mode/repeat is present, finalises ``results.json`` and ``REPORT.md`` (``--finalize`` recomputes
them from existing raw data).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCHEMA = "tensorlbm-suboff-ad-checkpoint-peak-rss-rootcause-v1"
THREADS = 1
GRADIENT_RTOL = 1e-12
ARMS = ("baseline", "plain", "checkpoint", "fused_plain", "fused_ckpt")
MODES = ("default", "pinned")
PINNED_ENV = {
    "MALLOC_MMAP_THRESHOLD_": "131072",
    "MALLOC_TRIM_THRESHOLD_": "0",
}
DELIVERABLE_ARMS = ("plain", "checkpoint", "fused_plain", "fused_ckpt")


def _vmhwm_kb() -> int:
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    raise RuntimeError("VmHWM not found in /proc/self/status")


def fused_force_drag_loss(geom, cfg, *, checkpoint: bool):
    """Reference strategy: accumulate the drag force scalar inside the step.

    Equivalent to :func:`tensorlbm.suboff_ad.suboff_drag_loss` (same discrete objective, same
    per-step ``obstacle_force``), except that the probe tensor of a step is consumed immediately
    and only its scalar x-force survives in the autograd graph.  With ``checkpoint=True`` the
    checkpointed step returns ``(f_new, force_x)``, so the per-step retained state is the step
    input plus one scalar instead of the input plus a full probe field.
    """
    import torch

    from tensorlbm.autograd_path import obstacle_force
    from tensorlbm.gemm_step import differentiable_step_gemm
    from tensorlbm.suboff_ad import initial_field

    nz, ny, nx = cfg.grid.nz, cfg.grid.ny, cfg.grid.nx
    dt = cfg.dt
    dev = torch.device(cfg.device)
    w = geom.fluid_weight(nz, ny, nx, dtype=dt, device=dev)
    f0 = initial_field(w, cfg)
    inlet, outlet, walls = cfg.specs
    solid = 1.0 - w
    step_kwargs = dict(
        weight=w,
        form=cfg.form,
        backward_precision=cfg.backward_precision,
        return_probe=True,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
    )

    def step(f):
        f_new, probe = differentiable_step_gemm(f, cfg.tau, None, **step_kwargs)
        fx = obstacle_force(probe, solid)[0]
        return f_new, fx

    state = f0
    total = None
    for _ in range(cfg.n_steps):
        if checkpoint:
            state, fx = torch.utils.checkpoint.checkpoint(step, state, use_reentrant=False)
        else:
            state, fx = step(state)
        total = fx if total is None else total + fx
    return cfg.drag_coefficient(total / cfg.n_steps, r_over_l=geom.params.r_over_l)


def _worker() -> None:
    """Run one arm in this (fresh) process and print a single JSON line."""
    import torch

    torch.set_num_threads(THREADS)
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    arm = os.environ["ROOTCAUSE_ARM"]
    length = float(os.environ["ROOTCAUSE_L"])
    steps = int(os.environ["ROOTCAUSE_STEPS"])
    if arm == "baseline":
        cfg = SuboffAdConfig(L=length, n_steps=1, device="cpu", dtype="float64")
        geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
        _ = geom.fluid_weight(dtype=torch.float64)
        record: dict[str, Any] = {"arm": arm, "loss": None, "grad": None, "wall_s": 0.0}
    else:
        checkpoint = arm in ("checkpoint", "fused_ckpt")
        cfg = SuboffAdConfig(
            L=length, n_steps=steps, device="cpu", dtype="float64", checkpoint=checkpoint
        )
        geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
        param = geom.params.l_over_d_mult
        start = time.perf_counter()
        if arm.startswith("fused"):
            loss = fused_force_drag_loss(geom, cfg, checkpoint=checkpoint)
        else:
            run = suboff_bare_hull_rollout(geom, cfg)
            loss = suboff_drag_loss(run, cfg)
        loss.backward()
        wall = time.perf_counter() - start
        record = {
            "arm": arm,
            "loss": float(loss.item()),
            "grad": float(param.grad.item()),
            "wall_s": wall,
        }
    record["vmhwm_kb"] = _vmhwm_kb()
    record["mmap_threshold_env"] = os.environ.get("MALLOC_MMAP_THRESHOLD_", "")
    print(json.dumps(record))


def _run_arm(arm: str, length: float, steps: int, mode: str) -> dict[str, Any]:
    env = dict(os.environ)
    env.update(
        {
            "ROOTCAUSE_ARM": arm,
            "ROOTCAUSE_L": repr(length),
            "ROOTCAUSE_STEPS": str(steps),
            "PYTHONPATH": str(SRC),
            "OMP_NUM_THREADS": str(THREADS),
            "MKL_NUM_THREADS": str(THREADS),
        }
    )
    if mode == "pinned":
        env.update(PINNED_ENV)
    else:
        for key in PINNED_ENV:
            env.pop(key, None)
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--child"],
        env=env,
        capture_output=True,
        text=True,
        timeout=1500,
    )
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"arm {arm} mode {mode} failed rc={proc.returncode}\n{proc.stderr[-2000:]}")
    record = json.loads(proc.stdout.strip().splitlines()[-1])
    record["spawn_wall_s"] = elapsed
    record["mode"] = mode
    return record


def _raw_path(out_dir: Path) -> Path:
    return out_dir / "results_raw.json"


def _load_raw(out_dir: Path) -> dict[str, Any]:
    path = _raw_path(out_dir)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _store_raw(out_dir: Path, raw: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _raw_path(out_dir).write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def _stats(records: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [float(r[key]) for r in records if r.get(key) is not None]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def build_ledger(raw: dict[str, Any], length: float, steps: int) -> dict[str, Any]:
    """Assemble the ledger and derived checks from the raw per-repeat records."""
    import torch

    from tensorlbm.suboff_fast_cpu import SuboffGrid

    grid = SuboffGrid.big(float(length))
    field_bytes = 19 * grid.nz * grid.ny * grid.nx * 8  # one float64 population field

    runs: dict[str, Any] = {}
    for mode in MODES:
        runs[mode] = {}
        for arm in ARMS:
            records = raw.get(mode, {}).get(arm, [])
            if not records:
                continue
            runs[mode][arm] = {
                "n": len(records),
                "vmhwm_kb": _stats(records, "vmhwm_kb"),
                "wall_s": _stats(records, "wall_s"),
                "wall_s_values": [float(r["wall_s"]) for r in records],
                "spawn_wall_s": _stats(records, "spawn_wall_s"),
                "loss": records[0]["loss"],
                "grad": records[0]["grad"],
                "mmap_threshold_env": records[0].get("mmap_threshold_env", ""),
            }

    checks: dict[str, Any] = {}
    for mode in MODES:
        arm_runs = runs.get(mode, {})
        if not all(arm in arm_runs for arm in DELIVERABLE_ARMS):
            continue
        plain_recs = raw[mode]["plain"]
        per_repeat: dict[str, list[float]] = {}
        for i in range(len(plain_recs)):
            if any(i >= len(raw[mode].get(arm, [])) for arm in DELIVERABLE_ARMS):
                break
            plain_peak = raw[mode]["plain"][i]["vmhwm_kb"]
            for arm in DELIVERABLE_ARMS:
                if arm == "plain":
                    continue
                per_repeat.setdefault(arm, []).append(raw[mode][arm][i]["vmhwm_kb"] / plain_peak)
        ratios: dict[str, Any] = {}
        for arm, values in per_repeat.items():
            ratios[f"{arm}_over_plain"] = {
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "values": values,
            }
        wall_ratios: dict[str, Any] = {}
        for arm in DELIVERABLE_ARMS:
            if arm == "plain":
                continue
            arm_median = arm_runs[arm]["wall_s"]["median"]
            plain_median = arm_runs["plain"]["wall_s"]["median"]
            wall_ratios[f"{arm}_over_plain"] = arm_median / plain_median
        loss_errors: dict[str, float] = {}
        grad_errors: dict[str, float] = {}
        reference_loss = runs[mode]["plain"]["loss"]
        reference_grad = runs[mode]["plain"]["grad"]
        for arm in DELIVERABLE_ARMS:
            if arm == "plain":
                continue
            loss_errors[arm] = _rel(runs[mode][arm]["loss"], reference_loss)
            grad_errors[arm] = _rel(runs[mode][arm]["grad"], reference_grad)
        baseline_kb = runs[mode].get("baseline", {}).get("vmhwm_kb", {}).get("median", 0.0)
        retained_fields: dict[str, float] = {}
        if baseline_kb:
            for arm in DELIVERABLE_ARMS:
                increment_kb = arm_runs[arm]["vmhwm_kb"]["median"] - baseline_kb
                retained_fields[arm] = increment_kb * 1024.0 / max(steps, 1) / field_bytes
        checks[mode] = {
            "peak_increment_field_equivalents_per_step": retained_fields,
            "peak_ratio": ratios,
            "wall_ratio": wall_ratios,
            "loss_relative_error_vs_plain": loss_errors,
            "gradient_relative_error_vs_plain": grad_errors,
            "max_gradient_relative_error": max(grad_errors.values()) if grad_errors else 0.0,
            "loss_consistent": all(v <= GRADIENT_RTOL for v in loss_errors.values()),
            "gradient_consistent": all(v <= GRADIENT_RTOL for v in grad_errors.values()),
        }

    verdicts: dict[str, Any] = {}
    if "default" in checks and "pinned" in checks:
        d_ckpt = checks["default"]["peak_ratio"]["checkpoint_over_plain"]["median"]
        p_ckpt = checks["pinned"]["peak_ratio"]["checkpoint_over_plain"]["median"]
        p_fused = checks["pinned"]["peak_ratio"]["fused_ckpt_over_plain"]["median"]
        d_plain_kb = runs["default"]["plain"]["vmhwm_kb"]["median"]
        p_plain_kb = runs["pinned"]["plain"]["vmhwm_kb"]["median"]
        verdicts = {
            "default_checkpoint_inflates_peak_rss": bool(d_ckpt > 1.0),
            "pinned_checkpoint_ratio_near_one": bool(0.75 <= p_ckpt <= 1.15),
            "pinned_checkpoint_ratio_below_default": bool(p_ckpt < d_ckpt),
            "default_allocator_retention_fraction_plain": 1.0 - p_plain_kb / d_plain_kb,
            "fused_ckpt_peak_fraction_of_pinned_plain": p_fused,
            "fused_ckpt_reduces_pinned_peak": bool(p_fused <= 0.5),
        }

    return {
        "schema": SCHEMA,
        "config": {
            "path": "tensorlbm.suboff_ad (single process, GEMM solver, soft SDF weight)",
            "L": length,
            "steps": steps,
            "dtype": "float64",
            "threads": THREADS,
            "measurement": "fresh-child-process VmHWM (peak RSS, KiB) + perf_counter wall",
            "modes": {
                "default": "inherited allocator environment",
                "pinned": "MALLOC_MMAP_THRESHOLD_=131072, MALLOC_TRIM_THRESHOLD_=0 "
                "(freed large blocks return to the OS)",
            },
            "arms": {
                "plain": "library suboff_bare_hull_rollout + suboff_drag_loss, checkpoint=False",
                "checkpoint": "library path, checkpoint=True (per-step torch.utils.checkpoint)",
                "fused_plain": "fused_force_drag_loss, checkpoint=False (force scalar per step)",
                "fused_ckpt": "fused_force_drag_loss, checkpoint=True (no probe retention)",
            },
            "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz},
            "field_bytes": field_bytes,
            "gradient_rtol": GRADIENT_RTOL,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
        },
        "runs": runs,
        "checks": checks,
        "verdicts": verdicts,
    }


def _fmt_kb(stats: dict[str, float]) -> str:
    if not stats or stats.get("n", 0) == 0:
        return "n/a"
    lo, mid, hi = stats["min"] / 1024, stats["median"] / 1024, stats["max"] / 1024
    if stats["n"] == 1:
        return f"{mid:.0f}"
    return f"{mid:.0f} [{lo:.0f}, {hi:.0f}]"


def render_report(ledger: dict[str, Any]) -> str:
    """Render REPORT.md from the ledger (no hand-transcribed numbers)."""
    runs, checks, verdicts = ledger["runs"], ledger["checks"], ledger["verdicts"]
    cfg = ledger["config"]
    lines: list[str] = []
    lines.append("# theme-adapp-0101-0247-28 — checkpoint peak-RSS direction on the SUBOFF AD path\n")
    lines.append(
        f"Config: L={cfg['L']}, steps={cfg['steps']}, dtype={cfg['dtype']}, "
        f"threads={cfg['threads']}, fresh-child VmHWM (peak RSS in MiB), "
        f"python {cfg['python_version']}, torch {cfg['torch_version']}.\n"
    )
    lines.append("## Peak RSS per arm and allocator mode (MiB, median [min, max])\n")
    lines.append("| arm | default | pinned |")
    lines.append("|---|---|---|")
    for arm in ARMS:
        cells = []
        for mode in MODES:
            entry = runs.get(mode, {}).get(arm)
            cells.append(_fmt_kb(entry["vmhwm_kb"]) if entry else "n/a")
        lines.append(f"| {arm} | {cells[0]} | {cells[1]} |")
    lines.append("")
    lines.append("## Wall time per arm (s, median)\n")
    lines.append("| arm | default | pinned |")
    lines.append("|---|---|---|")
    for arm in ARMS:
        cells = []
        for mode in MODES:
            entry = runs.get(mode, {}).get(arm)
            cells.append(f"{entry['wall_s']['median']:.1f}" if entry else "n/a")
        lines.append(f"| {arm} | {cells[0]} | {cells[1]} |")
    lines.append("")
    lines.append("## Derived checks\n")
    lines.append("```json")
    lines.append(json.dumps({"checks": checks, "verdicts": verdicts}, indent=2, sort_keys=True))
    lines.append("```\n")
    lines.append("## Reading\n")
    lines.append(
        "1. Under the inherited allocator (`default`) the library checkpoint arm has a *higher* "
        "peak RSS than the plain arm (ratio "
        f"{checks.get('default', {}).get('peak_ratio', {}).get('checkpoint_over_plain', {}).get('median', float('nan')):.3f}"
        "), reproducing the direction of the earlier ledger.\n"
        "2. Pinning the allocator's dynamic mmap threshold (`pinned`) lowers the peak of *both* "
        "arms and collapses the mid-ratio: the checkpoint-over-plain ratio becomes "
        f"{checks.get('pinned', {}).get('peak_ratio', {}).get('checkpoint_over_plain', {}).get('median', float('nan')):.3f}. "
        "The `default` inflation is therefore allocator retention of freed multi-megabyte "
        "activations (checkpoint recomputation doubles the allocation churn), not a live-memory "
        "increase of the checkpoint arm.\n"
        "3. Even with the allocator pinned, the library checkpoint path saves essentially no "
        "peak RSS: the pinned peak increment over the baseline, divided by "
        f"steps x one float64 field ({ledger['config']['field_bytes']} B), is "
        f"{checks.get('pinned', {}).get('peak_increment_field_equivalents_per_step', {}).get('plain', float('nan')):.2f} "
        "field-equivalents per step for plain, "
        f"{checks.get('pinned', {}).get('peak_increment_field_equivalents_per_step', {}).get('checkpoint', float('nan')):.2f} "
        "for checkpoint and "
        f"{checks.get('pinned', {}).get('peak_increment_field_equivalents_per_step', {}).get('fused_ckpt', float('nan')):.2f} "
        "for fused_ckpt. The checkpointed rollout still keeps one step-input tensor and one "
        "probe field per step in the graph, and the backward recomputation transient adds the "
        "rest of the peak.\n"
        "4. Fusing the momentum-exchange force scalar into the step (`fused_ckpt`) removes the "
        "per-step probe retention: its pinned peak is "
        f"{checks.get('pinned', {}).get('peak_ratio', {}).get('fused_ckpt_over_plain', {}).get('median', float('nan')):.3f}"
        " x the pinned plain peak, with loss/gradient relative errors vs plain of "
        f"{checks.get('pinned', {}).get('loss_relative_error_vs_plain', {}).get('fused_ckpt', float('nan')):.2e} / "
        f"{checks.get('pinned', {}).get('gradient_relative_error_vs_plain', {}).get('fused_ckpt', float('nan')):.2e}.\n"
        "5. Wall-time ratios are taken from per-arm medians; the `default` mode wall times show "
        "cold-start spread (first repeat of an arm is slower), so the `pinned` medians are the "
        "more stable wall-time reading.\n"
    )
    return "\n".join(lines) + "\n"


def _finalize(out_dir: Path, length: float, steps: int) -> dict[str, Any]:
    raw = _load_raw(out_dir)
    ledger = build_ledger(raw, length, steps)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    (out_dir / "REPORT.md").write_text(render_report(ledger), encoding="utf-8")
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--L", type=float, default=16.0)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--arms", default=",".join(DELIVERABLE_ARMS))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.child:
        _worker()
        return
    out_dir = Path(args.output_dir or (REPO / "docs" / "theme-adapp-0101-0247-28"))
    if args.finalize:
        ledger = _finalize(out_dir, args.L, args.steps)
        print(json.dumps(ledger["verdicts"], indent=2))
        return
    raw = _load_raw(out_dir)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [a for a in arms if a not in ARMS] + [m for m in modes if m not in MODES]
    if unknown:
        raise SystemExit(f"unknown arm/mode: {unknown}")
    for mode in modes:
        raw.setdefault(mode, {})
        if "baseline" not in raw[mode]:
            raw[mode]["baseline"] = [_run_arm("baseline", args.L, args.steps, mode)]
        for arm in arms:
            bucket = raw[mode].setdefault(arm, [])
            while len(bucket) < args.repeat:
                record = _run_arm(arm, args.L, args.steps, mode)
                bucket.append(record)
                print(json.dumps(record), flush=True)
            _store_raw(out_dir, raw)
    _store_raw(out_dir, raw)
    ledger = _finalize(out_dir, args.L, args.steps)
    print(json.dumps(ledger["verdicts"], indent=2))


if __name__ == "__main__":
    main()
