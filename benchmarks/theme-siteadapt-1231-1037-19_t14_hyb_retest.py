#!/usr/bin/env python3
"""T14 fast-batch retest harness: node-agnostic hybrid-scale micro retest.

Runs a small item list (SUBOFF fast-path + GEMM micro-benchmark) on the current
node **without pinning any node**, self-classifies the node batch from total
memory, records per-item wall/cpu, and writes a three-column ledger
(utilisation / effective efficiency / waste) using the exact definitions from
``examples/hybrid_compute_demo/analyze_scale.py``:

  utilisation          = busy domain-seconds / allocated domain-seconds
                         (busy = item CPU time; allocated = domains x cores x window)
  effective efficiency = (T_serial_list / wall) / domains
                         (T_serial_list = single-domain cost of the same list)
  waste                = domains x wall - T_serial_list   (domain-seconds)

Checkpoint / resume: after each completed item a ``checkpoint.json`` is written;
re-running with the same ``--out`` skips already-completed items, so a killed
retest resumes instead of restarting.

No node is ever pinned: the script has no node-selection argument and reads the
current node's CPU affinity to bound the submission form (cores <= affinity),
i.e. the job form is always <= whole-machine exclusive.

Usage (container micro smoke):
  PYTHONPATH=src python3 benchmarks/theme-siteadapt-1231-1037-19_t14_hyb_retest.py \
      --out work/t14_retest --items micro --threads 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
TOOLS = REPO / "tools"
for _p in (str(SRC), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA = "tensorlbm.siteadapt.t14-hyb-retest/1"
LEDGER_KEYS = ("utilisation", "effective_efficiency", "waste_domain_s")


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def affinity_cpus() -> int:
    """Number of CPUs the current job is allowed to use (0 if unknown)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return 0


def node_class_record() -> dict:
    """Self-classify the node batch from total memory (generic labels only)."""
    from siteadapt_node_class import node_class_record as _ncr

    return _ncr()


# --------------------------------------------------------------------------- items
def build_micro_items() -> list[dict]:
    """The container-smoke item list: one SUBOFF fast-path item + one GEMM item."""
    return [
        {
            "id": "suboff_L24_P1_s100",
            "type": "suboff",
            "cls": "suboff",
            "params": {"L": 24.0, "P": 1, "steps": 100, "warm": 10, "re": 1000.0,
                       "u_in": 0.06, "eps": 0.5, "threads": 4, "pin": "none"},
        },
        {
            "id": "gemm_fp64_1024",
            "type": "gemm",
            "cls": "gemm",
            "params": {"n": 1024, "iters": 50, "dtype": "float64"},
        },
    ]


def _child_cpu_s() -> float:
    """CPU seconds consumed by reaped child processes (utime + stime)."""
    import resource

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def _run_suboff(params: dict) -> dict:
    import torch

    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    torch.set_num_threads(int(params.get("threads", 1)))
    cfg = SuboffFastConfig(
        L=float(params["L"]),
        re=float(params.get("re", 1000.0)),
        u_in=float(params.get("u_in", 0.06)),
        eps=float(params.get("eps", 0.5)),
        rho0=1.0,
        P=int(params.get("P", 1)),
        threads=int(params.get("threads", 1)),
        pin=str(params.get("pin", "none")),
        stream="slice",
        init="uniform",
        steps=int(params.get("steps", 100)),
        warm=int(params.get("warm", 0)),
        log_every=max(1, int(params.get("steps", 100)) // 10),
    )
    t0 = time.perf_counter()
    c0 = _child_cpu_s()
    summary = run_suboff_fast(cfg)
    wall = time.perf_counter() - t0
    # the solver runs in a spawned worker: parent process_time() sees ~0, so the
    # busy time is the reaped-child CPU delta (same accounting as analyze_scale.py)
    cpu = _child_cpu_s() - c0
    if isinstance(summary, dict) and summary.get("error"):
        raise RuntimeError("suboff worker error: %r" % (summary.get("error"),))
    ms_per_step = summary.get("ms_per_step") if isinstance(summary, dict) else None
    return {
        "wall_s": wall,
        "cpu_s": cpu,
        "ms_per_step": float(ms_per_step) if _finite(ms_per_step) else None,
        "mlups": float(summary["mlups"]) if isinstance(summary, dict) and _finite(summary.get("mlups")) else None,
        "finite": bool(summary.get("finite")) if isinstance(summary, dict) else False,
    }


def _run_gemm(params: dict) -> dict:
    import torch

    n = int(params.get("n", 1024))
    iters = int(params.get("iters", 50))
    dtype = torch.float64 if params.get("dtype", "float64") == "float64" else torch.float32
    torch.set_num_threads(1)
    a = torch.randn(n, n, dtype=dtype)
    b = torch.randn(n, n, dtype=dtype)
    # warm-up (allocator + kernel selection) outside the timed window
    _ = a @ b
    t0 = time.perf_counter()
    c0 = time.process_time()
    for _ in range(iters):
        _ = a @ b
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    flops = 2.0 * n ** 3 * iters
    return {
        "wall_s": wall,
        "cpu_s": cpu,
        "gflops": flops / wall / 1e9 if wall > 0 else None,
        "iters": iters,
        "n": n,
    }


_RUNNERS = {"suboff": _run_suboff, "gemm": _run_gemm}


def run_item(item: dict) -> dict:
    runner = _RUNNERS.get(item["type"])
    if runner is None:
        raise ValueError("unknown item type %r" % (item.get("type"),))
    out = runner(item.get("params", {}))
    out["id"] = item["id"]
    out["type"] = item["type"]
    out["cls"] = item.get("cls", item["type"])
    return out


# --------------------------------------------------------------------------- ledger
def three_column_ledger(
    item_summaries: list[dict],
    *,
    domains: int,
    cores: int,
    window_s: float,
) -> dict:
    """Three-column ledger with the analyze_scale.py definitions.

    ``item_summaries``: per-item records with ``wall_s`` and ``cpu_s``.
    ``window_s``: wall of the orchestrated round (sum of item walls + overhead).
    """
    if domains < 1 or cores < 1 or window_s <= 0:
        raise ValueError("domains>=1, cores>=1, window_s>0 required")
    busy = sum(float(s["cpu_s"]) for s in item_summaries)
    allocated = float(domains) * float(cores) * float(window_s)
    t_serial = sum(float(s["wall_s"]) for s in item_summaries)
    utilisation = busy / allocated if allocated > 0 else None
    effective = (t_serial / window_s) / float(domains) if window_s > 0 else None
    waste = float(domains) * float(window_s) - t_serial
    return {
        "utilisation": utilisation,
        "effective_efficiency": effective,
        "waste_domain_s": waste,
        "busy_domain_s": busy,
        "allocated_domain_s": allocated,
        "t_serial_s": t_serial,
        "window_s": window_s,
        "domains": domains,
        "cores": cores,
    }


# --------------------------------------------------------------------------- checkpoint
def _ckpt_path(out_dir: Path) -> Path:
    return out_dir / "checkpoint.json"


def load_checkpoint(out_dir: Path) -> dict:
    p = _ckpt_path(out_dir)
    if not p.exists():
        return {"completed": {}, "items": []}
    with open(p) as fh:
        data = json.load(fh)
    data.setdefault("completed", {})
    data.setdefault("items", [])
    return data


def save_checkpoint(out_dir: Path, items: list[dict], completed: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = _ckpt_path(out_dir).with_suffix(".json.tmp")
    with open(tmp, "w") as fh:
        json.dump({"completed": completed, "items": items}, fh, indent=2, sort_keys=True)
    os.replace(tmp, _ckpt_path(out_dir))


# --------------------------------------------------------------------------- driver
def run_retest(
    items: list[dict],
    out_dir: Path,
    *,
    threads: int,
    domains: int = 1,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = load_checkpoint(out_dir)
    completed = dict(ckpt["completed"])
    # resume only if the item list identity matches
    if ckpt["items"] and [i["id"] for i in ckpt["items"]] != [i["id"] for i in items]:
        completed = {}
    resumed = bool(completed)

    aff = affinity_cpus()
    cores = max(1, min(threads, aff)) if aff > 0 else max(1, threads)

    round_t0 = time.perf_counter()
    for item in items:
        if item["id"] in completed:
            continue
        summary = run_item(item)
        completed[item["id"]] = summary
        save_checkpoint(out_dir, items, completed)
    window_s = time.perf_counter() - round_t0

    summaries = [completed[i["id"]] for i in items]
    ledger = three_column_ledger(summaries, domains=domains, cores=cores, window_s=window_s)
    ncr = node_class_record()
    # node_class is a memory-only heuristic; pair it with the instruction-set
    # family so a non-supercomputer host (e.g. a 1 TB loongarch64 container) is
    # never misread as the supercomputer's slow batch.
    import platform

    result = {
        "schema": SCHEMA,
        "arch": platform.machine(),
        "node_class": ncr.get("node_class"),
        "node_class_record": ncr,
        "affinity_cpus": aff,
        "cores": cores,
        "domains": domains,
        "items": [
            {k: v for k, v in i.items() if k != "params"} | {"params": i.get("params", {})}
            for i in items
        ],
        "item_summaries": summaries,
        "ledger": ledger,
        "resumed_from_checkpoint": resumed,
    }
    out = out_dir / "retest_result.json"
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--items", default="micro", choices=["micro"], help="item list")
    ap.add_argument("--threads", type=int, default=4, help="torch threads per item")
    ap.add_argument("--domains", type=int, default=1, help="ledger domain count (1 for container)")
    a = ap.parse_args(argv)

    items = build_micro_items() if a.items == "micro" else []
    result = run_retest(items, Path(a.out), threads=a.threads, domains=a.domains)
    led = result["ledger"]
    print(
        "T14 retest: node_class=%s cores=%d utilisation=%s effective_efficiency=%s "
        "waste_domain_s=%s"
        % (
            result["node_class"],
            result["cores"],
            "%.4f" % led["utilisation"] if _finite(led["utilisation"]) else "n/a",
            "%.4f" % led["effective_efficiency"] if _finite(led["effective_efficiency"]) else "n/a",
            "%.4f" % led["waste_domain_s"] if _finite(led["waste_domain_s"]) else "n/a",
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
