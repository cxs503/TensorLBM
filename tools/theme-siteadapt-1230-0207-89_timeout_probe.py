#!/usr/bin/env python3
"""Reproduce and gate wall-clock deadlines for the CPU fast-path driver."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _config(max_wall: float, tag: str, dump_dir: Path | None = None):
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig

    kwargs = {
        "L": 4.0,
        "P": 2,
        "steps": 1,
        "threads": 1,
        "pin": "none",
        "log_every": 1,
        "tag": tag,
    }
    if "max_wall" in SuboffFastConfig.__dataclass_fields__:
        kwargs["max_wall"] = max_wall
    if dump_dir is not None:
        kwargs.update(
            dump_final=str(dump_dir / f"{tag}_final.npy"),
            fx_file=str(dump_dir / f"{tag}_fx.txt"),
        )
    return SuboffFastConfig(**kwargs)


def _hung_worker(rank, cfg, barrier, q, names) -> None:
    time.sleep(60.0)


def _report_then_hung_worker(rank, cfg, barrier, q, names) -> None:
    if rank == 0:
        q.put((0, 1.0, 1.0, 1, 1, 1, 0, 0.0, 0, True, "probe", 1.0, None))
    time.sleep(60.0)


def _child(mode: str, max_wall: float, output: Path) -> int:
    import numpy as np
    import tensorlbm.suboff_fast_cpu as fast

    created: list[str] = []
    real_shared_memory = fast.shared_memory.SharedMemory

    def tracked_shared_memory(*args, **kwargs):
        shm = real_shared_memory(*args, **kwargs)
        if kwargs.get("create"):
            created.append(shm.name)
        return shm

    fast.shared_memory.SharedMemory = tracked_shared_memory
    if mode == "hang-all":
        fast._worker = _hung_worker
    elif mode == "hang-after-report":
        fast._worker = _report_then_hung_worker
    elif mode != "legal":
        raise ValueError(f"unknown child mode: {mode}")

    cfg = _config(max_wall, f"probe_{mode}")
    started = time.perf_counter()
    rec = fast.run_suboff_fast(cfg)
    elapsed = time.perf_counter() - started
    leaks = []
    for name in created:
        try:
            shm = real_shared_memory(name=name)
        except FileNotFoundError:
            continue
        shm.close()
        leaks.append(name)
    payload = {
        "mode": mode,
        "max_wall_s": max_wall,
        "elapsed_s": elapsed,
        "returncode": 1 if "error" in rec else 0,
        "record": rec,
        "active_children": len(multiprocessing.active_children()),
        "shared_memory_created": len(created),
        "shared_memory_leaks": leaks,
        "numpy_version": np.__version__,
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload["returncode"]


def _run_probe(mode: str, max_wall: float, output: Path, timeout_s: float) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    child_output = output.with_suffix(".child.json")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        mode,
        "--max-wall",
        str(max_wall),
        "--output",
        str(child_output),
    ]
    started = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate(timeout=2.0)
        returncode = None
        stderr = "wrapper timeout\n" + stderr[-1000:]
    elapsed = time.perf_counter() - started
    payload = {
        "mode": mode,
        "max_wall_s": max_wall,
        "wrapper_timeout_s": timeout_s,
        "timed_out": timed_out,
        "returncode": returncode,
        "elapsed_s": elapsed,
        "stderr_tail": stderr,
    }
    if child_output.exists():
        payload["child"] = json.loads(child_output.read_text(encoding="utf-8"))
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def _legal_comparison(output: Path) -> dict:
    import numpy as np
    import tensorlbm.suboff_fast_cpu as fast

    dump_dir = output.parent / (output.stem + "_legal")
    dump_dir.mkdir(parents=True, exist_ok=True)
    default = fast.run_suboff_fast(_config(0.0, "legal_default", dump_dir))
    bounded = fast.run_suboff_fast(_config(30.0, "legal_bounded", dump_dir))
    if "error" in default or "error" in bounded:
        raise RuntimeError(f"legal probe failed: default={default!r}, bounded={bounded!r}")
    for tag, rec in (("legal_default", default), ("legal_bounded", bounded)):
        if "final" in rec:
            np.save(dump_dir / f"{tag}_final.npy", rec.pop("final"))
        if "w" in rec:
            np.save(dump_dir / f"{tag}_w.npy", rec.pop("w"))
    timing_keys = {"ms_per_step", "ms_min", "mlups", "setup_s_max", "wall_s"}
    default_det = {k: v for k, v in default.items() if k not in timing_keys and k != "tag"}
    bounded_det = {k: v for k, v in bounded.items() if k not in timing_keys and k != "tag"}
    arrays = {}
    for suffix in ("final",):
        left = np.load(dump_dir / f"legal_default_{suffix}.npy")
        right = np.load(dump_dir / f"legal_bounded_{suffix}.npy")
        arrays[suffix] = {
            "shape": list(left.shape),
            "dtype": str(left.dtype),
            "bitwise_equal": bool(np.array_equal(left, right)),
        }
    payload = {
        "default": default,
        "bounded": bounded,
        "deterministic_summary_equal": default_det == bounded_det,
        "timing_fields_excluded": sorted(timing_keys),
        "arrays": arrays,
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def validate(report: dict) -> list[str]:
    errors: list[str] = []
    probes = report.get("probes", {})
    for mode, expected_nerr in (("hang-all", 2), ("hang-after-report", 1)):
        probe = probes.get(mode)
        if not isinstance(probe, dict):
            errors.append(f"missing probe {mode}")
            continue
        if probe.get("timed_out") is not False:
            errors.append(f"{mode}: wrapper timed out")
        if probe.get("returncode") != 1:
            errors.append(f"{mode}: returncode is not 1")
        if probe.get("elapsed_s", float("inf")) >= 5.0:
            errors.append(f"{mode}: elapsed is not below 5 s")
        child = probe.get("child", {})
        rec = child.get("record", {})
        if "wall timeout" not in str(rec.get("error", "")):
            errors.append(f"{mode}: missing wall-timeout error")
        if rec.get("nerr") != expected_nerr:
            errors.append(f"{mode}: nerr is not {expected_nerr}")
        if child.get("active_children") != 0:
            errors.append(f"{mode}: active children remain")
        if child.get("shared_memory_leaks") != []:
            errors.append(f"{mode}: shared-memory leak")
    legal = report.get("legal", {})
    if legal.get("deterministic_summary_equal") is not True:
        errors.append("legal: deterministic summary differs")
    for suffix in ("final",):
        if legal.get("arrays", {}).get(suffix, {}).get("bitwise_equal") is not True:
            errors.append(f"legal: {suffix} dump differs")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=("hang-all", "hang-after-report", "legal"))
    parser.add_argument("--max-wall", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wrapper-timeout", type=float, default=3.0)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.child:
        return _child(args.child, args.max_wall, args.output)
    if args.check:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        errors = validate(report)
        print(json.dumps({"errors": errors, "passed": not errors}, sort_keys=True))
        return 1 if errors else 0
    report = {
        "probes": {
            mode: _run_probe(mode, 0.5, args.output.parent / f"{args.output.stem}_{mode}.json", args.wrapper_timeout)
            for mode in ("hang-all", "hang-after-report")
        },
        "legal": _legal_comparison(args.output.parent / f"{args.output.stem}_legal.json"),
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    errors = validate(report)
    print(json.dumps({"errors": errors, "passed": not errors}, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
