#!/usr/bin/env python3
"""Fresh-process peak-RSS ledger for the single-process SUBOFF AD rollout.

Task: theme-adapp-0101-0140-07 (AD_APP T07 extension).

The production SUBOFF geometry-optimization path is
``tensorlbm.suboff_ad.suboff_bare_hull_rollout`` + ``suboff_drag_loss`` +
``backward`` (GEMM solver, soft SDF weight).  The checkpoint strategy
(``SuboffAdConfig.checkpoint``) is documented as trading time for memory,
but the *measured* peak-memory ledger for this single-process CPU path did
not exist: the profiler-event ledger (``benchmarks/theme_adapp_1229_2219_60_peak_memory.py``)
covers the low-level ``diff3d`` path, ``examples/differentiable_lbm.py
--measure-memory`` requires CUDA, and ``suboff_ad_shard.py`` only records
``ru_maxrss`` for the sharded path.

Method: each arm (``checkpoint=False`` / ``checkpoint=True``) and a null
baseline arm run in a **fresh child process**; the child reports its peak
resident set size (``VmHWM`` from ``/proc/self/status``), the wall time of
forward+backward, the drag loss value and the geometry-parameter gradient.
The parent assembles the ledger (ratios included) and writes it to JSON —
no number in the ledger is hand-transcribed.

Usage:
    PYTHONPATH=src python3 benchmarks/theme-adapp-0101-0140-07_suboff_ad_peak_memory.py \
        --L 16 --steps 48 --output-dir docs/theme-adapp-0101-0140-07
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCHEMA = "tensorlbm-suboff-ad-cpu-peak-rss-ledger-v1"
THREADS = 1
GRADIENT_RTOL = 1e-12


def _vmhwm_kb() -> int:
    """Peak resident set size of this process, in KiB (high-water mark)."""
    with open("/proc/self/status", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    raise RuntimeError("VmHWM not found in /proc/self/status")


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

    arm = os.environ["PEAKMEM_ARM"]
    length = float(os.environ["PEAKMEM_L"])
    steps = int(os.environ["PEAKMEM_STEPS"])
    if arm == "baseline":
        # import + geometry + weight only: the process baseline both arms share
        cfg = SuboffAdConfig(L=length, n_steps=1, device="cpu", dtype="float64")
        geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
        _ = geom.fluid_weight(dtype=torch.float64)
        record = {"arm": arm, "loss": None, "grad": None, "wall_s": 0.0}
    else:
        checkpoint = arm == "checkpoint"
        cfg = SuboffAdConfig(
            L=length, n_steps=steps, device="cpu", dtype="float64", checkpoint=checkpoint
        )
        geom = SuboffAdGeometry(cfg.grid, {}, device="cpu", dtype=torch.float64)
        param = geom.params.l_over_d_mult
        start = time.perf_counter()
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
    print(json.dumps(record))


def _run_arm(arm: str, length: float, steps: int) -> dict:
    env = dict(os.environ)
    env.update(
        {
            "PEAKMEM_ARM": arm,
            "PEAKMEM_L": repr(length),
            "PEAKMEM_STEPS": str(steps),
            "PYTHONPATH": str(SRC),
            "OMP_NUM_THREADS": str(THREADS),
            "MKL_NUM_THREADS": str(THREADS),
        }
    )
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
        raise RuntimeError(f"arm {arm} failed rc={proc.returncode}\n{proc.stderr[-2000:]}")
    record = json.loads(proc.stdout.strip().splitlines()[-1])
    record["spawn_wall_s"] = elapsed
    return record


def build_ledger(length: float, steps: int) -> dict:
    baseline = _run_arm("baseline", length, steps)
    plain = _run_arm("plain", length, steps)
    checkpoint = _run_arm("checkpoint", length, steps)

    def _rel(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-300)

    loss_rel = _rel(checkpoint["loss"], plain["loss"])
    grad_rel = _rel(checkpoint["grad"], plain["grad"])
    ledger = {
        "schema": SCHEMA,
        "config": {
            "path": "tensorlbm.suboff_ad (single process, GEMM solver, soft SDF weight)",
            "L": length,
            "steps": steps,
            "dtype": "float64",
            "threads": THREADS,
            "measurement": "fresh-child-process VmHWM (peak RSS, KiB) + perf_counter wall",
            "gradient_rtol": GRADIENT_RTOL,
            "python_version": sys.version.split()[0],
            "torch_version": __import__("torch").__version__,
        },
        "arms": {
            "baseline": baseline,
            "plain": plain,
            "checkpoint": checkpoint,
        },
        "checks": {
            "loss_relative_error": loss_rel,
            "gradient_relative_error": grad_rel,
            "gradient_equivalent": grad_rel <= GRADIENT_RTOL,
            "peak_rss_ratio_ckpt_over_plain": checkpoint["vmhwm_kb"] / plain["vmhwm_kb"],
            "peak_rss_increment_over_baseline_kb": {
                "plain": plain["vmhwm_kb"] - baseline["vmhwm_kb"],
                "checkpoint": checkpoint["vmhwm_kb"] - baseline["vmhwm_kb"],
            },
            "wall_ratio_ckpt_over_plain": checkpoint["wall_s"] / plain["wall_s"],
        },
    }
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--L", type=float, default=16.0)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    if args.child:
        _worker()
        return
    ledger = build_ledger(args.L, args.steps)
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        target = out / "results.json"
        target.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(f"-> {target}")
    print(json.dumps(ledger["checks"], indent=2))


if __name__ == "__main__":
    main()
