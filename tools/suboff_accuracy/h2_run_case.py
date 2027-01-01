#!/usr/bin/env python3
"""Run one H2 SUBOFF case with the existing executor and analyze its evidence."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .h2_analyze import analyze_case
else:
    from h2_analyze import analyze_case


def detect_batch() -> dict[str, object]:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
        mem_kb = int(next(line for line in lines if line.startswith("MemTotal:")).split()[1])
    except Exception:
        return {"class": "unknown", "mem_total_kb": None}
    if 580_000 <= mem_kb <= 610_000:
        cls = "slow"
    elif 510_000 <= mem_kb <= 540_000:
        cls = "fast"
    else:
        cls = "unknown"
    return {"class": cls, "mem_total_kb": mem_kb}


def parse_sres(text: str) -> dict:
    records = []
    for line in text.splitlines():
        if line.startswith("SRES "):
            records.append(json.loads(line[5:]))
    if not records:
        raise ValueError("no SRES record in executor output")
    return records[-1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--threads", type=int, default=35)
    ap.add_argument("--nu-floor", type=float, required=True)
    ap.add_argument("--wall-treatment", choices=("wall_model", "pure_bounceback"), required=True)
    ap.add_argument("--warm", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--re", type=float, default=1.2e7)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--keep-field", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fx_path = out_dir / "fx.txt"
    field_path = out_dir / "final.npy"
    out_path = out_dir / "out.txt"
    summary_path = out_dir / "summary.json"
    result_path = out_dir / "result.json"
    batch = detect_batch()
    (out_dir / "batch.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "tensorlbm.suboff_wallmodel_cpu",
        "--stream",
        "slice",
        "--log-every",
        str(args.log_every),
        "--fx-file",
        str(fx_path),
        "--dump-final",
        str(field_path),
        "--tag",
        args.run_id,
        "--L",
        str(args.L),
        "--P",
        str(args.P),
        "--threads",
        str(args.threads),
        "--pin",
        "numa",
        "--re",
        str(args.re),
        "--u-in",
        str(args.u_in),
        "--nu-floor",
        str(args.nu_floor),
        "--warm",
        str(args.warm),
        "--steps",
        str(args.steps),
    ]
    if args.wall_treatment == "pure_bounceback":
        cmd += ["--no-slip", "--nut-max", "0"]
    else:
        cmd += ["--uw-ema", "50"]

    started = time.time()
    with out_path.open("w", encoding="utf-8") as fh:
        completed = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - started
    if completed.returncode != 0:
        result = {
            "run_id": args.run_id,
            "status": "solver_failed",
            "returncode": completed.returncode,
            "wall_s": elapsed,
            "batch": batch,
            "command": cmd,
        }
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"run_id": args.run_id, "status": "solver_failed", "returncode": completed.returncode}))
        return completed.returncode

    try:
        summary = parse_sres(out_path.read_text(encoding="utf-8", errors="replace"))
        summary.setdefault("rho0", 1.0)
        summary["h2_wall_treatment"] = args.wall_treatment
        summary["h2_warm_steps"] = args.warm
        summary["h2_batch"] = batch
        summary["h2_wall_s"] = elapsed
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        result = analyze_case(fx_path, summary, warm_steps=args.warm, npy_path=field_path)
        result["status"] = "ok"
        result["returncode"] = 0
        result["wall_s"] = elapsed
        result["batch"] = batch
        result["command"] = cmd
    except Exception as exc:
        result = {
            "run_id": args.run_id,
            "status": "analysis_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "returncode": 0,
            "wall_s": elapsed,
            "batch": batch,
            "command": cmd,
        }
    finally:
        if field_path.exists() and not args.keep_field:
            field_path.unlink()

    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "status": result["status"],
                "C_T": result.get("C_T"),
                "stationary": result.get("stationarity", {}).get("stationary"),
                "wall_s": result.get("wall_s"),
                "batch": batch,
            }
        )
    )
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
