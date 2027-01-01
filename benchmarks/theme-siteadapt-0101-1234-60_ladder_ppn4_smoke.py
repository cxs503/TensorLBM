#!/usr/bin/env python3
"""Container verification of the reworked one-rank-per-node ladder launcher.

The SUBOFF multi-node fast-path campaign (#3974 / m35917) reworked the ladder
launcher to the one-rank-per-node pattern (the scheduler sees one rank per
node; each rank spawns the ``p_local`` NUMA-domain processes).  That fix was
merged but only validated on the cluster at PPN<=2 (contract test) and via a
torchrun-direct smoke that does not exercise the ladder launcher path.

This script closes part of that verification debt in the container: it runs
the ladder launcher in local mode at PPN=1 (single-rank reference) and PPN=4
(candidate) on the same tiny case (L=12, a few steps) and checks

* every rank produced a finite SRES record with the expected ``steps_done``;
* the z-slab decomposition is balanced (distinct, ordered ``z0`` per rank);
* the fx force history of the PPN=4 run matches the PPN=1 reference within a
  predeclared relative tolerance (default 1e-5).

It is deliberately site-neutral: it only invokes the in-repo launcher and the
in-repo solver, and it records the node memory batch the launcher self-detects
(recorded, never used to re-pin a node).  Pure standard library plus a
subprocess call; no torch import at module level.

Exit codes: ``0`` all acceptance checks passed, ``1`` a check failed,
``2`` a run did not complete (launcher/solver error).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_FX_PATTERN = re.compile(r"^\s*(\d+)\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)\s*$", re.M)
SCHEMA = "tensorlbm.siteadapt.t04.ladder-ppn4-smoke/v1"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_ladder(
    root: Path,
    out_dir: Path,
    p_local: int,
    L: int,
    steps: int,
    warm: int,
    tag: str,
    timeout_s: int,
) -> subprocess.CompletedProcess[str]:
    ladder = root / "examples" / "suboff_multinode_ladder.sh"
    command = [
        "bash",
        str(ladder),
        "--nodes", "1",
        "--p-local", str(p_local),
        "--threads", "1",
        "--L", str(L),
        "--steps", str(steps),
        "--warm", str(warm),
        "--tag", tag,
        "--out-dir", str(out_dir),
        "--",
        sys.executable, "-u", "-m", "tensorlbm.suboff_fast_dist",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "src"), str(root), environment.get("PYTHONPATH", "")])
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    return subprocess.run(
        command,
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _load_sres(out_dir: Path, tag: str) -> dict[str, Any]:
    path = out_dir / f"sres_{tag}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_fx(out_dir: Path, tag: str) -> list[dict[str, float]]:
    path = out_dir / f"fx_{tag}.txt"
    text = path.read_text(encoding="utf-8")
    return [
        {"step": int(m.group(1)), "fx": float(m.group(2)),
         "fy": float(m.group(3)), "fz": float(m.group(4))}
        for m in _FX_PATTERN.finditer(text)
    ]


def _summarise(
    name: str,
    p_local: int,
    completed: subprocess.CompletedProcess[str],
    sres: dict[str, Any],
    forces: list[dict[str, float]],
    expected_steps: int,
) -> dict[str, Any]:
    ranks = sres.get("ranks", [])
    return {
        "name": name,
        "p_local": p_local,
        "returncode": completed.returncode,
        "n_ranks": len(ranks),
        "expected_ranks": p_local,
        "n_fx": len(forces),
        "expected_steps": expected_steps,
        "finite_all": bool(ranks) and all(r.get("finite") is True for r in ranks),
        "steps_complete": bool(ranks)
        and all(r.get("steps_done") == expected_steps for r in ranks),
        "ranks": [
            {
                "rank": r.get("rank"),
                "node": r.get("node"),
                "local_rank": r.get("local_rank"),
                "finite": r.get("finite"),
                "steps_done": r.get("steps_done"),
                "z0": r.get("z0"),
                "lo_kind": r.get("lo_kind"),
                "hi_kind": r.get("hi_kind"),
            }
            for r in ranks
        ],
        "batch": sres.get("batch"),
        "memtotal_gb": sres.get("memtotal_gb"),
        "stderr_tail": completed.stderr.splitlines()[-6:]
        if completed.returncode != 0 else [],
    }


def _max_relative_fx_deviation(
    reference: list[dict[str, float]], candidate: list[dict[str, float]]
) -> float:
    if len(reference) != len(candidate) or not reference:
        return math.inf
    # Only fx is compared: fy/fz are near-zero numerical noise on this case and
    # their relative deviation is not a meaningful metric (matches the in-repo
    # multinode_smoke convention).
    worst = 0.0
    for left, right in zip(reference, candidate):
        if left["step"] != right["step"]:
            return math.inf
        denominator = max(1e-12, abs(left["fx"]))
        worst = max(worst, abs(right["fx"] - left["fx"]) / denominator)
    return worst


def _zslab_balanced(ranks: list[dict[str, Any]]) -> bool:
    if not ranks:
        return False
    z0 = [r.get("z0") for r in ranks]
    if any(z is None for z in z0):
        return False
    # distinct and strictly increasing: a proper, non-overlapping z-slab split
    return all(a < b for a, b in zip(z0, z0[1:]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--L", type=int, default=12)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--ppn-candidate", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--timeout", type=int, default=110)
    args = parser.parse_args(argv)
    if args.L < 8 or args.steps < 1 or args.warm < 0 or args.ppn_candidate < 2:
        parser.error("L>=8, steps>=1, warm>=0, ppn_candidate>=2")

    root = _repo_root()
    work = Path(tempfile.mkdtemp(prefix="ladder_ppn4_"))
    out_ref = work / "ref"
    out_cand = work / "cand"

    completed_ref = _run_ladder(root, out_ref, 1, args.L, args.steps, args.warm, "ref", args.timeout)
    completed_cand = _run_ladder(
        root, out_cand, args.ppn_candidate, args.L, args.steps, args.warm, "cand", args.timeout
    )

    if completed_ref.returncode != 0 or completed_cand.returncode != 0:
        result = {
            "schema": SCHEMA,
            "case": {"L": args.L, "steps": args.steps, "warm": args.warm,
                     "ppn_candidate": args.ppn_candidate},
            "status": "run_failed",
            "ref_returncode": completed_ref.returncode,
            "cand_returncode": completed_cand.returncode,
            "ref_stderr_tail": completed_ref.stderr.splitlines()[-8:],
            "cand_stderr_tail": completed_cand.stderr.splitlines()[-8:],
            "passed": False,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"passed": False, "status": "run_failed"}))
        return 2

    sres_ref = _load_sres(out_ref, "ref")
    sres_cand = _load_sres(out_cand, "cand")
    forces_ref = _load_fx(out_ref, "ref")
    forces_cand = _load_fx(out_cand, "cand")

    run_ref = _summarise("ppn1_reference", 1, completed_ref, sres_ref, forces_ref, args.steps)
    run_cand = _summarise(
        "ppn4_candidate", args.ppn_candidate, completed_cand, sres_cand, forces_cand, args.steps
    )
    deviation = _max_relative_fx_deviation(forces_ref, forces_cand)
    zslab_ok = _zslab_balanced(sres_cand.get("ranks", []))

    checks = {
        "ref_returncode_zero": run_ref["returncode"] == 0,
        "cand_returncode_zero": run_cand["returncode"] == 0,
        "ref_single_rank": run_ref["n_ranks"] == 1,
        "cand_rank_count": run_cand["n_ranks"] == args.ppn_candidate,
        "ref_finite_all": run_ref["finite_all"],
        "cand_finite_all": run_cand["finite_all"],
        "ref_steps_complete": run_ref["steps_complete"],
        "cand_steps_complete": run_cand["steps_complete"],
        "cand_fx_length": run_cand["n_fx"] == args.steps,
        "cand_zslab_balanced": zslab_ok,
        "fx_deviation_within_tolerance": math.isfinite(deviation)
        and deviation <= args.tolerance,
    }
    passed = all(checks.values())
    result = {
        "schema": SCHEMA,
        "case": {
            "L": args.L,
            "steps": args.steps,
            "warm": args.warm,
            "threads": 1,
            "ppn_reference": 1,
            "ppn_candidate": args.ppn_candidate,
        },
        "runs": [run_ref, run_cand],
        "max_relative_fx_deviation": deviation if math.isfinite(deviation) else None,
        "fx_tolerance": args.tolerance,
        "checks": checks,
        "passed": passed,
        "work_dir": str(work),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": passed,
        "max_relative_fx_deviation": result["max_relative_fx_deviation"],
        "checks": checks,
    }))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
