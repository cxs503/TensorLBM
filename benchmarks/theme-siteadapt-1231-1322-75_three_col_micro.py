#!/usr/bin/env python3
"""Container-runnable micro three-column ledger for the SUBOFF fast path.

Runs a small SUBOFF case (default L=20, Re=1000, 50 steps) as a subprocess,
measures the external wall time and CPU time of the child, parses the solver's
own ``SRES`` summary, and produces the three-column ledger
(utilization / effective_efficiency / waste) with the same semantics as the
full-node benchmark (``benchmarks/suboff_fast_cpu_node.py``):

* ``utilization``          = (sres.wall_s - sres.setup_s_max) / sres.wall_s
  -- fraction of the solver's own wall time spent on stepping (not setup).
* ``effective_efficiency`` = cpu_s / (n_cores * wall_external_s)
  -- fraction of the core-time actually used, where ``n_cores`` is the number
  of cores the solver reports in its SRES summary.
* ``waste``                = 1 - effective_efficiency.

Fail-closed checks (mirroring ``ledger_violations`` in the full-node harness):
a ledger that violates its own contract is marked instead of being quoted.

This is the container-scale version of the three-column ledger that currently
only exists in the full-node benchmark (L=240/2000 steps) and the remote
retest harness (m37423).  It lets CI and container smoke tests verify the
ledger arithmetic without remote compute.

Zero site information: no site / CPU / node / account / path / queue names.

Usage::

    python benchmarks/theme-siteadapt-1231-1322-75_three_col_micro.py \
        --L 20 --re 1000 --steps 50 --warm 5 --out results.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

SCHEMA = "tensorlbm.siteadapt.three-col-micro/1"
TASK_KEY = "theme-siteadapt-1231-1322-75"


def _parse_sres(stdout: str) -> dict:
    """Parse the ``SRES {...}`` summary line from the solver stdout."""
    for line in stdout.splitlines():
        if line.startswith("SRES "):
            return json.loads(line[len("SRES "):])
    raise ValueError("no SRES line found in solver stdout")


def _sres_n_cores(sres: dict) -> int:
    """Extract the number of cores the solver reports in its SRES summary."""
    threads = sres.get("threads")
    if isinstance(threads, list) and threads:
        return int(threads[0])
    if isinstance(threads, int):
        return threads
    cpus = sres.get("cpus")
    if isinstance(cpus, list) and cpus:
        return int(cpus[0])
    if isinstance(cpus, int):
        return cpus
    return 1


def ledger_violations(
    *,
    utilization: float,
    effective_efficiency: float,
    waste: float,
    sres_wall_s: float,
    sres_setup_s: float,
) -> list[str]:
    """Fail-closed flags for the three-column ledger of one run.

    An empty list means the stored columns are internally consistent.
    """
    out: list[str] = []
    if not (0.0 <= effective_efficiency <= 1.0):
        out.append("EFFECTIVE_EFFICIENCY_OUT_OF_UNIT_INTERVAL")
    if not (0.0 <= waste <= 1.0):
        out.append("WASTE_OUT_OF_UNIT_INTERVAL")
    if not (0.0 <= utilization <= 1.0):
        out.append("UTILIZATION_OUT_OF_UNIT_INTERVAL")
    if abs((effective_efficiency + waste) - 1.0) > 2e-4:
        out.append("CLOSURE_BROKEN")
    if not (sres_wall_s > 0.0):
        out.append("NON_POSITIVE_SOLVER_WALL")
    elif sres_setup_s > sres_wall_s:
        out.append("NEGATIVE_USEFUL_WINDOW")
    return out


def run_micro(
    L: int,
    re: float,
    steps: int,
    warm: int,
    u_in: float = 0.06,
    rho0: float = 1.0,
    P: int = 1,
) -> dict:
    """Run a small SUBOFF case and produce the three-column ledger."""
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L", str(L),
        "--re", str(re),
        "--u-in", str(u_in),
        "--rho0", str(rho0),
        "--P", str(P),
        "--steps", str(steps),
        "--warm", str(warm),
        "--pin", "none",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    # Measure the CPU time of the child process tree by taking the difference
    # of RUSAGE_CHILDREN before and after the run (so repeated calls in the
    # same process do not accumulate).
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_before = ru_before.ru_utime + ru_before.ru_stime
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    wall_external_s = time.perf_counter() - t0

    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_after = ru_after.ru_utime + ru_after.ru_stime
    cpu_s = max(0.0, cpu_after - cpu_before)

    if proc.returncode != 0:
        raise RuntimeError(
            f"suboff_fast_cpu exited with {proc.returncode}: {proc.stderr[-500:]}"
        )

    sres = _parse_sres(proc.stdout)
    sres_wall_s = float(sres.get("wall_s", 0.0) or 0.0)
    sres_setup_s = float(sres.get("setup_s_max", 0.0) or 0.0)
    useful_s = max(0.0, sres_wall_s - sres_setup_s)
    n_cores = _sres_n_cores(sres)

    utilization = round(useful_s / sres_wall_s if sres_wall_s > 0 else 0.0, 6)
    effective_efficiency = round(
        cpu_s / (n_cores * wall_external_s) if wall_external_s > 0 else 0.0, 6
    )
    waste = round(1.0 - effective_efficiency, 6)

    violations = ledger_violations(
        utilization=utilization,
        effective_efficiency=effective_efficiency,
        waste=waste,
        sres_wall_s=sres_wall_s,
        sres_setup_s=sres_setup_s,
    )

    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "L": L,
        "re": re,
        "steps": steps,
        "warm": warm,
        "u_in": u_in,
        "rho0": rho0,
        "P": P,
        "n_cores": n_cores,
        "waited_s": 0.0,
        "wall_external_s": wall_external_s,
        "cpu_s": cpu_s,
        "sres_wall_s": sres_wall_s,
        "sres_setup_s": sres_setup_s,
        "useful_s": useful_s,
        "finite": bool(sres.get("finite", False)),
        "ms_per_step": sres.get("ms_per_step"),
        "mlups": sres.get("mlups"),
        "utilization": utilization,
        "effective_efficiency": effective_efficiency,
        "waste": waste,
        "ledger_violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--rho0", type=float, default=1.0)
    ap.add_argument("--P", type=int, default=1)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args(argv)

    result = run_micro(
        L=args.L,
        re=args.re,
        steps=args.steps,
        warm=args.warm,
        u_in=args.u_in,
        rho0=args.rho0,
        P=args.P,
    )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"results written to {out_path}")
    print(
        f"utilization={result['utilization']:.4f} "
        f"effective_efficiency={result['effective_efficiency']:.4f} "
        f"waste={result['waste']:.4f} "
        f"violations={result['ledger_violations']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
