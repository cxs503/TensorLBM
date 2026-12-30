#!/usr/bin/env python3
"""Adversarial timed-output witness audit for the T12 thread-scaling benchmark.

The pre-fix benchmark times calls but discards their results.  This probe
replays twelve predeclared no-write, wrong-value, and cached-output faults
against the immutable pre-fix source and the current source.  A correct
benchmark must reject every fault while accepting the four unmodified
workloads.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Callable, Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"
BASE_COMMIT = "f84a02f01"
SCHEMA = "tensorlbm.siteadapt.t12.output-witness-audit.v1"
TASK_KEY = "theme-siteadapt-1230-1755-35"
REPEATS = 2
WARMUP = 1
SEED = 20261230
THREADS = 1
GEMM_SHAPES = ((19, 19, 4096), (19, 19, 65536))
STEP_GRIDS = (8, 32)
GEMM_FAULTS = ("none", "zeros", "cached")
STEP_FAULTS = ("collision_identity", "stream_identity", "stream_cached")
FAULT_COUNT = len(GEMM_SHAPES) * len(GEMM_FAULTS) + len(STEP_GRIDS) * len(STEP_FAULTS)
CONTROL_COUNT = len(GEMM_SHAPES) + len(STEP_GRIDS)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_bytes(mode: str) -> bytes:
    if mode == "after":
        return BENCHMARK.read_bytes()
    if mode == "before":
        proc = subprocess.run(
            ["git", "show", f"{BASE_COMMIT}:benchmarks/theme_siteadapt_t12_thread_scale.py"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError("unable to load the immutable pre-fix benchmark source")
        return proc.stdout
    raise ValueError("mode must be 'before' or 'after'")


def _load_module(mode: str) -> types.ModuleType:
    name = f"_t12_output_witness_{mode}"
    module = types.ModuleType(name)
    module.__file__ = str(BENCHMARK)
    module.__package__ = None
    sys.modules[name] = module
    source = _source_bytes(mode)
    exec(compile(source, str(BENCHMARK), "exec"), module.__dict__)
    return module


@contextlib.contextmanager
def _gemm_fault(fault: str | None) -> Iterator[dict[str, object]]:
    original = torch.mm
    state: dict[str, object] = {"calls": 0, "cached": None}

    def wrapped(a: torch.Tensor, x: torch.Tensor, *args, **kwargs):  # type: ignore[no-untyped-def]
        state["calls"] = int(state["calls"]) + 1
        if fault == "none":
            return None
        if fault == "zeros":
            return torch.zeros((a.shape[0], x.shape[1]), dtype=a.dtype, device=a.device)
        result = original(a, x, *args, **kwargs)
        if fault == "cached":
            if state["cached"] is None:
                state["cached"] = result.clone()
            return state["cached"]
        return result

    torch.mm = wrapped
    try:
        yield state
    finally:
        torch.mm = original


@contextlib.contextmanager
def _step_fault(fault: str | None) -> Iterator[dict[str, object]]:
    from tensorlbm import solver3d

    original_collide = solver3d.collide_bgk3d
    original_stream = solver3d.stream3d
    state: dict[str, object] = {"collide_calls": 0, "stream_calls": 0, "cached": None}

    def collide(f: torch.Tensor, tau: float):  # type: ignore[no-untyped-def]
        state["collide_calls"] = int(state["collide_calls"]) + 1
        if fault == "collision_identity":
            return f
        return original_collide(f, tau)

    def stream(f: torch.Tensor):  # type: ignore[no-untyped-def]
        state["stream_calls"] = int(state["stream_calls"]) + 1
        if fault == "stream_identity":
            return f
        result = original_stream(f)
        if fault == "stream_cached":
            if state["cached"] is None:
                state["cached"] = result.clone()
            return state["cached"]
        return result

    solver3d.collide_bgk3d = collide
    solver3d.stream3d = stream
    try:
        yield state
    finally:
        solver3d.collide_bgk3d = original_collide
        solver3d.stream3d = original_stream


def _run_gemm_case(module: types.ModuleType, shape: tuple[int, int, int], fault: str | None, mode: str) -> dict[str, object]:
    del mode
    record: dict[str, object] = {"kind": "gemm", "shape": list(shape), "fault": fault or "none"}
    with _gemm_fault(fault) as state:
        try:
            row = module._run_gemm_shape(shape, THREADS, REPEATS, WARMUP, SEED)
            record.update({"accepted": True, "rejected": False, "median_ms": row["median_ms"]})
        except AssertionError as exc:
            record.update({"accepted": False, "rejected": True, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - diagnostic path
            record.update({"accepted": False, "rejected": False, "crashed": True, "error": f"{type(exc).__name__}: {exc}"})
    record["calls"] = state.get("calls", 0)
    return record


def _run_step_case(module: types.ModuleType, grid: int, fault: str | None, mode: str) -> dict[str, object]:
    del mode
    record: dict[str, object] = {"kind": "step", "grid": grid, "fault": fault or "none"}
    with _step_fault(fault) as state:
        try:
            row = module._run_step_grid(grid, THREADS, REPEATS, WARMUP, SEED)
            record.update({"accepted": True, "rejected": False, "median_ms": row["median_ms"]})
        except AssertionError as exc:
            record.update({"accepted": False, "rejected": True, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - diagnostic path
            record.update({"accepted": False, "rejected": False, "crashed": True, "error": f"{type(exc).__name__}: {exc}"})
    record["collide_calls"] = state.get("collide_calls", 0)
    record["stream_calls"] = state.get("stream_calls", 0)
    return record


def run_mode(mode: str) -> dict[str, object]:
    module = _load_module(mode)
    faults: list[dict[str, object]] = []
    for shape in GEMM_SHAPES:
        for fault in GEMM_FAULTS:
            faults.append(_run_gemm_case(module, shape, fault, mode))
    for grid in STEP_GRIDS:
        for fault in STEP_FAULTS:
            faults.append(_run_step_case(module, grid, fault, mode))
    controls = [
        _run_gemm_case(module, shape, None, mode) for shape in GEMM_SHAPES
    ] + [_run_step_case(module, grid, None, mode) for grid in STEP_GRIDS]
    false_accepts = sum(bool(case.get("accepted")) for case in faults)
    rejected = sum(bool(case.get("rejected")) for case in faults)
    crashed = sum(bool(case.get("crashed")) for case in faults)
    controls_accepted = sum(bool(case.get("accepted")) for case in controls)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "mode": mode,
        "benchmark": {
            "path": str(BENCHMARK.relative_to(ROOT)),
            "sha256": _sha256(_source_bytes(mode)),
            "base_commit": BASE_COMMIT if mode == "before" else None,
        },
        "probe": {
            "path": str(Path(__file__).resolve().relative_to(ROOT)),
            "sha256": _sha256(Path(__file__).read_bytes()),
        },
        "config": {
            "threads": THREADS,
            "repeats": REPEATS,
            "warmup": WARMUP,
            "seed": SEED,
            "gemm_shapes": [list(shape) for shape in GEMM_SHAPES],
            "step_grids": list(STEP_GRIDS),
            "gemm_faults": list(GEMM_FAULTS),
            "step_faults": list(STEP_FAULTS),
        },
        "fault_cases": faults,
        "legal_controls": controls,
        "summary": {
            "fault_count": FAULT_COUNT,
            "false_accepts": false_accepts,
            "rejected": rejected,
            "crashed": crashed,
            "control_count": CONTROL_COUNT,
            "controls_accepted": controls_accepted,
        },
    }


def run_audit() -> dict[str, object]:
    before = run_mode("before")
    after = run_mode("after")
    expected_before = {
        "fault_count": FAULT_COUNT,
        "false_accepts": FAULT_COUNT,
        "rejected": 0,
        "crashed": 0,
        "control_count": CONTROL_COUNT,
        "controls_accepted": CONTROL_COUNT,
    }
    expected_after = {
        "fault_count": FAULT_COUNT,
        "false_accepts": 0,
        "rejected": FAULT_COUNT,
        "crashed": 0,
        "control_count": CONTROL_COUNT,
        "controls_accepted": CONTROL_COUNT,
    }
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "probe": {
            "path": str(Path(__file__).resolve().relative_to(ROOT)),
            "sha256": _sha256(Path(__file__).read_bytes()),
        },
        "before": before,
        "after": after,
        "summary": {
            "before_false_accepts": before["summary"]["false_accepts"],
            "after_rejected": after["summary"]["rejected"],
            "after_crashed": after["summary"]["crashed"],
            "legal_controls_accepted": after["summary"]["controls_accepted"],
            "status": "PASS" if before["summary"] == expected_before and after["summary"] == expected_after else "FAIL",
        },
    }


def validate_report(report: object) -> None:
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("invalid audit schema")
    if report.get("task_key") != TASK_KEY:
        raise ValueError("invalid task key")
    summary = report.get("summary")
    expected = {
        "before_false_accepts": FAULT_COUNT,
        "after_rejected": FAULT_COUNT,
        "after_crashed": 0,
        "legal_controls_accepted": CONTROL_COUNT,
        "status": "PASS",
    }
    if summary != expected:
        raise ValueError("audit summary does not match the predeclared contract")
    before = report.get("before")
    after = report.get("after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("missing before/after evidence")
    expected_before = {
        "fault_count": FAULT_COUNT,
        "false_accepts": FAULT_COUNT,
        "rejected": 0,
        "crashed": 0,
        "control_count": CONTROL_COUNT,
        "controls_accepted": CONTROL_COUNT,
    }
    expected_after = {
        "fault_count": FAULT_COUNT,
        "false_accepts": 0,
        "rejected": FAULT_COUNT,
        "crashed": 0,
        "control_count": CONTROL_COUNT,
        "controls_accepted": CONTROL_COUNT,
    }
    if before.get("summary") != expected_before:
        raise ValueError("pre-fix summary is incorrect")
    if after.get("summary") != expected_after:
        raise ValueError("post-fix summary is incorrect")
    if len(before.get("fault_cases", [])) != FAULT_COUNT or len(after.get("fault_cases", [])) != FAULT_COUNT:
        raise ValueError("fault case lists do not match the predeclared catalogue")
    if len(before.get("legal_controls", [])) != CONTROL_COUNT or len(after.get("legal_controls", [])) != CONTROL_COUNT:
        raise ValueError("legal control lists do not match the predeclared catalogue")
    if not all(case.get("accepted") is True for case in before["fault_cases"]):
        raise ValueError("pre-fix evidence contains a non-false-accept case")
    if not all(case.get("rejected") is True and case.get("accepted") is False for case in after["fault_cases"]):
        raise ValueError("post-fix evidence contains an unrejected fault")
    if not all(case.get("accepted") is True for case in after["legal_controls"]):
        raise ValueError("legal controls were not all accepted")
    probe_sha = _sha256(Path(__file__).read_bytes())
    if report.get("probe", {}).get("sha256") != probe_sha:
        raise ValueError("audit probe source hash does not match the worktree")
    if before.get("probe", {}).get("sha256") != probe_sha or after.get("probe", {}).get("sha256") != probe_sha:
        raise ValueError("mode evidence probe source hash does not match the worktree")
    if before.get("benchmark", {}).get("sha256") != _sha256(_source_bytes("before")):
        raise ValueError("pre-fix benchmark source hash does not match the immutable source")
    if after.get("benchmark", {}).get("sha256") != _sha256(BENCHMARK.read_bytes()):
        raise ValueError("post-fix benchmark source hash does not match the worktree")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="run both pre-fix and post-fix probes")
    parser.add_argument("--mode", choices=("before", "after"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        validate_report(json.loads(args.check.read_text(encoding="utf-8")))
        print(json.dumps({"ok": True, "summary": json.loads(args.check.read_text(encoding="utf-8"))["summary"]}))
        return 0
    if args.audit:
        report = run_audit()
    elif args.mode is not None:
        report = run_mode(args.mode)
    else:
        parser.error("--audit or --mode is required unless --check is used")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"].get("status", "PASS") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
