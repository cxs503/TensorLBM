#!/usr/bin/env python3
"""Run an H2 case in exact checkpoint/restart segments within the job wall cap."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from h2_analyze import analyze_case
from h2_run_case import detect_batch, parse_sres


def _parse_steps(text: str) -> list[int]:
    values = [int(x) for x in text.split(",") if x.strip()]
    if not values or any(x <= 0 for x in values):
        raise ValueError("segment-steps must be positive integers")
    return values


def _cleanup_dir(path: Path) -> None:
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_file():
            child.unlink()
    path.rmdir()


def _concat_fx(paths: list[Path], out_path: Path) -> None:
    offset = 0
    with out_path.open("w", encoding="utf-8") as out:
        out.write("# step fx fy fz ffx ffy ffz fpx fpy fpz\n")
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                fields[0] = str(int(fields[0]) + offset)
                out.write(" ".join(fields) + "\n")
            offset += max((int(line.split()[0]) for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")), default=0)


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
    ap.add_argument("--segment-steps", required=True, help="comma-separated sample steps per segment")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--re", type=float, default=1.2e7)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--keep-field", action="store_true")
    args = ap.parse_args(argv)

    segments = _parse_steps(args.segment_steps)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = detect_batch()
    (out_dir / "batch.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
    runner = Path(__file__).with_name("h2_checkpoint_runner.py")
    fx_paths: list[Path] = []
    segment_records = []
    previous_field: Path | None = None
    previous_state: Path | None = None
    sample_offset = 0
    started = time.time()

    for i, seg_steps in enumerate(segments):
        seg_dir = out_dir / f"seg{i:02d}"
        seg_dir.mkdir(parents=True, exist_ok=True)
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
            f"{args.run_id}_seg{i:02d}",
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
            str(args.warm if i == 0 else 0),
            "--step-offset",
            str(0 if i == 0 else args.warm + sample_offset),
            "--steps",
            str(seg_steps),
        ]
        if i > 0:
            if previous_field is None or previous_state is None:
                raise RuntimeError("missing checkpoint for restart")
            cmd += ["--init-field", str(previous_field), "--load-state-dir", str(previous_state)]
        if args.wall_treatment == "pure_bounceback":
            cmd += ["--no-slip", "--nut-max", "0"]
        else:
            cmd += ["--uw-ema", "50"]

        seg_started = time.time()
        with out_path.open("w", encoding="utf-8") as fh:
            completed = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
        seg_wall = time.time() - seg_started
        if completed.returncode != 0:
            result = {
                "run_id": args.run_id,
                "status": "solver_failed",
                "failed_segment": i,
                "returncode": completed.returncode,
                "wall_s": time.time() - started,
                "batch": batch,
                "segments": segment_records,
            }
            (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"run_id": args.run_id, "status": "solver_failed", "failed_segment": i, "returncode": completed.returncode}))
            return completed.returncode
        summary = parse_sres(out_path.read_text(encoding="utf-8", errors="replace"))
        summary.setdefault("rho0", 1.0)
        summary["h2_wall_treatment"] = args.wall_treatment
        summary["h2_warm_steps"] = args.warm
        summary["h2_batch"] = batch
        summary["h2_segment"] = i
        summary["h2_segment_wall_s"] = seg_wall
        (seg_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        segment_records.append(
            {
                "segment": i,
                "steps": seg_steps,
                "step_offset": 0 if i == 0 else args.warm + sample_offset,
                "wall_s": seg_wall,
                "returncode": completed.returncode,
                "solver_wall_s": summary.get("wall_s"),
                "ms_per_step": summary.get("ms_per_step"),
            }
        )
        fx_paths.append(fx_path)
        if previous_field is not None and previous_field.exists():
            previous_field.unlink()
        if previous_state is not None and previous_state.exists():
            _cleanup_dir(previous_state)
        previous_field = field_path
        previous_state = state_dir
        sample_offset += seg_steps

    combined_fx = out_dir / "fx.txt"
    _concat_fx(fx_paths, combined_fx)
    total_steps = sum(segments)
    summary = dict(summary)
    summary["tag"] = args.run_id
    summary["steps"] = total_steps
    summary["wall_s"] = sum(r["wall_s"] for r in segment_records)
    summary["h2_warm_steps"] = args.warm
    summary["h2_wall_treatment"] = args.wall_treatment
    summary["h2_batch"] = batch
    summary["h2_segments"] = segment_records
    summary["h2_wall_s"] = time.time() - started
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    try:
        result = analyze_case(combined_fx, summary, warm_steps=args.warm, npy_path=previous_field)
        result["status"] = "ok"
        result["returncode"] = 0
        result["wall_s"] = time.time() - started
        result["batch"] = batch
        result["segments"] = segment_records
    except Exception as exc:
        result = {
            "run_id": args.run_id,
            "status": "analysis_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "returncode": 0,
            "wall_s": time.time() - started,
            "batch": batch,
            "segments": segment_records,
        }
    finally:
        if previous_field is not None and previous_field.exists() and not args.keep_field:
            previous_field.unlink()
        if previous_state is not None and previous_state.exists():
            _cleanup_dir(previous_state)

    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
