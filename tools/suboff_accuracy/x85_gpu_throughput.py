#!/usr/bin/env python3
"""X85 — single-GPU SUBOFF throughput ledger (L=120/240).

Runs the production single-GPU SUBOFF solver (D3Q19 MRT, the CUDA port in
``examples/dg_suboff_mrt_d3q19_cuda``) at two hull resolutions on one GPU,
records peak GPU memory and per-step throughput, and writes a ledger-schema
JSON (shared protocol §5).  This is a *throughput* diagnostic: it feeds the
H8 throughput table and does not claim main-anchor C_T accuracy.

Usage (GPU node)::

    PYTHONPATH=src python tools/suboff_accuracy/x85_gpu_throughput.py \
        --L 120 240 --steps 200 --warmup 50 --device cuda:0 \
        --out work/x85_gpu.json

Usage (container CPU smoke, tiny grid)::

    PYTHONPATH=src python tools/suboff_accuracy/x85_gpu_throughput.py \
        --L 20 --steps 20 --warmup 5 --device cpu --out /tmp/x85_smoke.json

The grid follows the solver's own default aspect (``nx = 2L``,
``ny = nz = 0.75L``); ``hull_length`` is the SUBOFF hull length in cells.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "src"), str(REPO / "examples")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dg_suboff_mrt_d3q19_cuda import run as _suboff_run  # noqa: E402

LEDGER_KEYS = (
    "lane", "run_id", "source_path", "hull_cells_L", "cells_total", "levels",
    "Re", "Ma", "collision", "wall_treatment", "domain_Lf", "viscosity_floor",
    "steps", "flow_through", "C_T", "C_T_ref", "rel_err", "stationary",
    "ci95_pct", "batch", "hardware", "procs", "s_per_step", "wall_s", "job_id",
    "prereg_before_run", "date", "note",
)


def grid_for_L(L: int) -> tuple[int, int, int]:
    """Solver-default aspect: nx = 2L, ny = nz = 0.75L."""
    nx = int(round(2.0 * L))
    ny = int(round(0.75 * L))
    return nx, ny, ny


def measure_one(
    *,
    L: int,
    steps: int,
    warmup: int,
    device: str,
    lattice: str,
    re: float,
    u_in: float,
    out_path: Path,
) -> dict:
    """Run the solver once at hull length ``L`` and return the throughput record."""
    nx, ny, nz = grid_for_L(L)
    cells = nx * ny * nz
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = _suboff_run(
        nx=nx, ny=ny, nz=nz, n_steps=steps, warmup=warmup,
        hull_length=float(L), device=device, lattice=lattice,
        re=re, u_in=u_in, y_val=0.5, output_json=str(out_path),
    )
    wall_s = time.perf_counter() - t0
    peak_gb = None
    if device.startswith("cuda"):
        peak_gb = float(torch.cuda.max_memory_allocated()) / 1e9
    ms_per_step = result.get("ms_per_step")
    s_per_step = (ms_per_step / 1000.0) if ms_per_step is not None else (wall_s / steps)
    ct_total = result.get("Ct_total")
    finite = bool(ct_total is not None and ct_total == ct_total)  # NaN -> False
    flow_through = float(nx) / u_in if u_in > 0 else None
    return {
        "L": L,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "cells_total": cells,
        "steps": steps,
        "warmup": warmup,
        "flow_through": flow_through,
        "s_per_step": s_per_step,
        "mlups": result.get("MLUPS"),
        "wall_s": wall_s,
        "peak_gpu_gb": peak_gb,
        "Ct_total": ct_total,
        "Ct_fric": result.get("Ct_fric"),
        "Ct_pres": result.get("Ct_pres"),
        "finite": finite,
        "device": device,
        "lattice": lattice,
        "re": re,
        "u_in": u_in,
        "note": (
            "throughput diagnostic; flow_through << 5 so no stationarity claim; "
            "C_T reported as diagnostic only, not a main-anchor accuracy claim"
        ),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--L", type=int, nargs="+", required=True,
                   help="hull length(s) in cells, e.g. 120 240")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lattice", default="d3q19", choices=["d3q19", "d3q27"])
    p.add_argument("--re", type=float, default=1000.0)
    p.add_argument("--u_in", type=float, default=0.06)
    p.add_argument("--out", type=str, default="x85_gpu.json")
    p.add_argument("--job-id", type=str, default=None)
    a = p.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for L in a.L:
        runs.append(measure_one(
            L=L, steps=a.steps, warmup=a.warmup, device=a.device,
            lattice=a.lattice, re=a.re, u_in=a.u_in,
            out_path=out.with_name(f"x85_L{L}_solver.json"),
        ))

    doc = {
        "schema": "suboff-accuracy/x85-gpu-throughput/v1",
        "prereg": "prereg/X85.json",
        "prereg_before_run": True,
        "job_id": a.job_id,
        "device": a.device,
        "lattice": a.lattice,
        "re": a.re,
        "u_in": a.u_in,
        "steps": a.steps,
        "warmup": a.warmup,
        "runs": runs,
        "ledger_keys": list(LEDGER_KEYS),
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    print(f"X85 throughput ledger written to {out}")
    for r in runs:
        print(
            f"  L={r['L']:3d} grid={r['nx']}x{r['ny']}x{r['nz']} "
            f"cells={r['cells_total']:,} s/step={r['s_per_step']:.4f} "
            f"mlups={r['mlups']} wall={r['wall_s']:.1f}s "
            f"peak_gpu={r['peak_gpu_gb']} Ct={r['Ct_total']} finite={r['finite']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
