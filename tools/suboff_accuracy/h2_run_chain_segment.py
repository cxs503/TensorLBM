#!/usr/bin/env python3
"""Run one exact-checkpoint segment of an H2 case in a shared chain directory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from h2_analyze import analyze_case
from h2_run_case import detect_batch, parse_sres
from h2_run_checkpoint_case import _cleanup_dir, _concat_fx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--chain-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--segment-index", type=int, required=True)
    ap.add_argument("--segment-steps", type=int, required=True)
    ap.add_argument("--previous-sample-steps", type=int, default=0)
    ap.add_argument("--total-sample-steps", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--L", type=float, required=True)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--nu-floor", type=float, required=True)
    ap.add_argument("--wall-treatment", choices=("wall_model", "pure_bounceback"), required=True)
    ap.add_argument("--warm", type=int, required=True)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--re", type=float, default=1.2e7)
    ap.add_argument("--u-in", type=float, default=0.06)
    args = ap.parse_args(argv)

    chain = Path(args.chain_dir)
    seg_dir = chain / f"seg{args.segment_index:02d}"
    seg_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = detect_batch()
    (out_dir / "batch.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
    runner = Path(__file__).with_name("h2_checkpoint_runner.py")
    fx_path = seg_dir / "fx.txt"
    field_path = seg_dir / "final.npy"
    state_dir = seg_dir / "state"
    out_path = seg_dir / "out.txt"
    cmd = [
        sys.executable,
        "-u",
        str(runner),
        "--stream",
        "slice",
        "--log-every",
        str(args.log_every),
        "--fx-file",
        str(fx_path),
        "--dump-final",
        str(field_path),
        "--save-state-dir",
        str(state_dir),
        "--tag",
        f"{args.run_id}_seg{args.segment_index:02d}",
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
        str(args.warm if args.segment_index == 0 else 0),
        "--step-offset",
        str(0 if args.segment_index == 0 else args.warm + args.previous_sample_steps),
        "--steps",
        str(args.segment_steps),
    ]
    if args.segment_index > 0:
        prev = chain / f"seg{args.segment_index - 1:02d}"
        cmd += ["--init-field", str(prev / "final.npy"), "--load-state-dir", str(prev / "state")]
    if args.wall_treatment == "pure_bounceback":
        cmd += ["--no-slip", "--nut-max", "0"]
    else:
        cmd += ["--uw-ema", "50"]

    started = time.time()
    with out_path.open("w", encoding="utf-8") as fh:
        completed = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    wall_s = time.time() - started
    if completed.returncode != 0:
        result = {
            "run_id": args.run_id,
            "status": "solver_failed",
            "segment": args.segment_index,
            "returncode": completed.returncode,
            "wall_s": wall_s,
            "batch": batch,
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"run_id": args.run_id, "segment": args.segment_index, "status": "solver_failed", "returncode": completed.returncode}))
        return completed.returncode

    summary = parse_sres(out_path.read_text(encoding="utf-8", errors="replace"))
    summary.setdefault("rho0", 1.0)
    summary["h2_wall_treatment"] = args.wall_treatment
    summary["h2_warm_steps"] = args.warm
    summary["h2_batch"] = batch
    summary["h2_segment"] = args.segment_index
    summary["h2_segment_wall_s"] = wall_s
    (seg_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.final:
        print(json.dumps({"run_id": args.run_id, "segment": args.segment_index, "status": "checkpoint_ready", "wall_s": wall_s, "batch": batch}))
        return 0

    fx_paths = [chain / f"seg{i:02d}" / "fx.txt" for i in range(args.segment_index + 1)]
    combined_fx = out_dir / "fx.txt"
    _concat_fx(fx_paths, combined_fx)
    segment_summaries = [_load_json(chain / f"seg{i:02d}" / "summary.json") for i in range(args.segment_index + 1)]
    summary = dict(segment_summaries[-1])
    summary["tag"] = args.run_id
    summary["steps"] = args.total_sample_steps
    summary["wall_s"] = sum(float(s.get("h2_segment_wall_s", s.get("wall_s", 0.0))) for s in segment_summaries)
    summary["h2_warm_steps"] = args.warm
    summary["h2_wall_treatment"] = args.wall_treatment
    summary["h2_batch"] = batch
    summary["h2_segments"] = [
        {
            "segment": i,
            "steps": int(s.get("steps", 0)),
            "step_offset": int(s.get("step_offset", 0)),
            "wall_s": s.get("h2_segment_wall_s", s.get("wall_s")),
            "batch": s.get("h2_batch"),
            "returncode": 0,
        }
        for i, s in enumerate(segment_summaries)
    ]
    summary["h2_wall_s"] = sum(float(s.get("h2_segment_wall_s", s.get("wall_s", 0.0))) for s in segment_summaries)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    try:
        result = analyze_case(combined_fx, summary, warm_steps=args.warm, npy_path=field_path)
        result["status"] = "ok"
        result["returncode"] = 0
        result["wall_s"] = summary["h2_wall_s"]
        result["batch"] = batch
        result["segments"] = summary["h2_segments"]
    except Exception as exc:
        result = {
            "run_id": args.run_id,
            "status": "analysis_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "returncode": 0,
            "wall_s": summary["h2_wall_s"],
            "batch": batch,
            "segments": summary["h2_segments"],
        }
    finally:
        if field_path.exists():
            field_path.unlink()
        if state_dir.exists():
            _cleanup_dir(state_dir)
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "status": result["status"], "C_T": result.get("C_T"), "stationary": result.get("stationarity", {}).get("stationary"), "wall_s": result.get("wall_s"), "batch": batch}))
    return 0 if result["status"] == "ok" else 2


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
