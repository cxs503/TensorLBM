#!/usr/bin/env python3
"""Reproduce the SUBOFF fast-path common-GEMM route comparison.

The script runs the production CLI twice in fresh subprocesses, once with the
default ``torch`` dispatcher and once with the opt-in ``smallk`` dispatcher.
It keeps only derived JSON evidence: population-field digests, drag histories,
and the maximum relative drag-coefficient difference.  Temporary population
files are removed automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODULE = "tensorlbm.suboff_fast_cpu"
SOURCES = ("src/tensorlbm/suboff_fast_cpu.py", "src/tensorlbm/gemm_step.py")


def _source_digests(root: Path) -> dict:
    return {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in SOURCES
    }


def _field_digest(path: Path) -> dict:
    array = np.load(path, allow_pickle=False)
    contiguous = np.ascontiguousarray(array)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        "finite": bool(np.isfinite(array).all()),
    }


def _drag_history(path: Path, rec: dict) -> np.ndarray:
    rows = np.loadtxt(path, ndmin=2)
    L = float(rec["L"])
    u_in = float(rec["u_in"])
    rho0 = float(rec.get("rho0", 1.0))
    r_over_l = float(rec["r_over_l"])
    area = math.pi * 2.0 * r_over_l * L * L
    ct = rows[:, 1] / (0.5 * rho0 * u_in * u_in * area)
    return np.column_stack((rows[:, 0], ct))


def _run_arm(root: Path, work: Path, args: argparse.Namespace, backend: str) -> dict:
    tag = "theme_siteadapt_1229_1722_25_" + backend
    final_path = work / (tag + "_final.npy")
    fx_path = work / (tag + "_fx.txt")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["TENSORLBM_GEMM_MM"] = backend
    cmd = [
        sys.executable,
        "-m",
        MODULE,
        "--L",
        str(args.L),
        "--P",
        "1",
        "--threads",
        str(args.threads),
        "--pin",
        "none",
        "--steps",
        str(args.steps),
        "--warm",
        str(args.warm),
        "--log-every",
        "1",
        "--dump-final",
        str(final_path),
        "--fx-file",
        str(fx_path),
        "--tag",
        tag,
    ]
    proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, timeout=120)
    sres = [json.loads(line[5:]) for line in proc.stdout.splitlines() if line.startswith("SRES ")]
    if proc.returncode != 0 or len(sres) != 1 or "error" in sres[0]:
        return {
            "backend": backend,
            "returncode": proc.returncode,
            "error": sres[0].get("error") if sres else proc.stderr[-1000:],
        }
    rec = sres[0]
    ct = _drag_history(fx_path, rec)
    return {
        "backend": backend,
        "returncode": proc.returncode,
        "summary": rec,
        "field": _field_digest(final_path),
        "ct": ct.tolist(),
        "ct_sha256": hashlib.sha256(np.ascontiguousarray(ct).tobytes()).hexdigest(),
    }


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("drag histories have different shapes")
    denominator = np.maximum(np.abs(a), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(a - b) / denominator))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--L", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.warm < 0 or args.threads < 1:
        parser.error("steps >= 1, warm >= 0, and threads >= 1 are required")

    with tempfile.TemporaryDirectory(prefix="theme_siteadapt_1229_1722_25_") as tmp:
        work = Path(tmp)
        torch_arm = _run_arm(REPO, work, args, "torch")
        smallk_arm = _run_arm(REPO, work, args, "smallk")
    if "error" in torch_arm or "error" in smallk_arm:
        result = {"schema": "theme-siteadapt-suboff-gemm-route/1", "arms": [torch_arm, smallk_arm]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "FAIL", "out": str(args.out)}))
        return 1

    ct_torch = np.asarray(torch_arm["ct"], dtype=np.float64)
    ct_smallk = np.asarray(smallk_arm["ct"], dtype=np.float64)
    result = {
        "schema": "theme-siteadapt-suboff-gemm-route/1",
        "source_sha256": _source_digests(REPO),
        "config": {
            "L": args.L,
            "steps": args.steps,
            "warm": args.warm,
            "threads": args.threads,
            "P": 1,
        },
        "arms": [torch_arm, smallk_arm],
        "comparison": {
            "field_sha256_equal": torch_arm["field"]["sha256"] == smallk_arm["field"]["sha256"],
            "ct_sha256_equal": torch_arm["ct_sha256"] == smallk_arm["ct_sha256"],
            "ct_max_rel_diff": _max_rel_diff(ct_torch[:, 1], ct_smallk[:, 1]),
        },
    }
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        base_torch = next(arm for arm in baseline["arms"] if arm["backend"] == "torch")
        base_ct = np.asarray(base_torch["ct"], dtype=np.float64)
        result["baseline"] = {
            "path": args.baseline.name,
            "field_sha256_equal": base_torch["field"]["sha256"] == torch_arm["field"]["sha256"],
            "ct_sha256_equal": base_torch["ct_sha256"] == torch_arm["ct_sha256"],
            "ct_max_rel_diff": _max_rel_diff(base_ct[:, 1], ct_torch[:, 1]),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "ct_max_rel_diff": result["comparison"]["ct_max_rel_diff"],
                "field_sha256_equal": result["comparison"]["field_sha256_equal"],
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
