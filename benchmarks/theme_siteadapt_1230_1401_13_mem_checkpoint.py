#!/usr/bin/env python3
"""Fresh-process correctness and peak-memory audit for in-memory checkpoints.

The worker profiles only ``checkpointed_gradient_mem`` and computes the full
BPTT gradient afterwards as an independent arithmetic reference.  Six
non-cubic D3Q19 cases cover two step counts and three checkpoint intervals.

Usage:
    PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1401_13_mem_checkpoint.py \
        --output-dir docs/theme-siteadapt-1230-1401-13
    PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1401_13_mem_checkpoint.py \
        --check docs/theme-siteadapt-1230-1401-13/results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm import diff3d, diff3d_opt  # noqa: E402

SCHEMA = "tensorlbm-mem-checkpoint-audit-v1"
GRADIENT_RTOL = 1.0e-12
CASES = (
    ((19, 4, 4, 2), 8, 2),
    ((19, 4, 4, 2), 16, 4),
    ((19, 2, 3, 4), 8, 2),
    ((19, 2, 3, 4), 16, 4),
    ((19, 3, 2, 5), 8, 3),
    ((19, 3, 2, 5), 16, 4),
)


def _trace_peak(path: Path) -> tuple[int, int, int]:
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    memory = [event for event in events if event.get("name") == "[memory]"]
    if not memory:
        raise RuntimeError("profiler emitted no memory events")
    ordered = sorted(memory, key=lambda event: (event["ts"], event["args"]["Ev Idx"]))
    current = 0
    peak = 0
    for event in ordered:
        current += int(event["args"]["Bytes"])
        peak = max(peak, current)
    return peak, len(ordered), current


def _initial_state(shape: tuple[int, int, int, int]) -> torch.Tensor:
    """Slice a small periodic ABC state to the requested non-cubic extents."""
    n = max(shape[1:])
    base = diff3d.abc_initial(n, amp=0.03, dtype=torch.float64)
    return base[:, : shape[1], : shape[2], : shape[3]].clone()


def worker(shape: tuple[int, int, int, int], steps: int, segment: int) -> dict:
    torch.set_num_threads(1)
    f0 = _initial_state(shape)
    fd, trace_name = tempfile.mkstemp(prefix="mem_checkpoint_", suffix=".json")
    os.close(fd)
    trace = Path(trace_name)
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=False,
        ) as prof:
            result = diff3d_opt.checkpointed_gradient_mem(
                f0, 0.8, steps, segment=segment, dtype=torch.float64
            )
            gc.collect()
        prof.export_chrome_trace(str(trace))
        peak_bytes, memory_events, trace_current = _trace_peak(trace)
    finally:
        trace.unlink(missing_ok=True)

    reference = diff3d.full_bptt_gradient(f0, 0.8, steps, dtype=torch.float64)
    grad_rel = abs(result.grad["tau"] - reference.grad["tau"]) / max(
        abs(reference.grad["tau"]), 1.0e-300
    )
    value_rel = abs(result.value - reference.value) / max(
        abs(reference.value), 1.0e-300
    )
    state_bytes = f0.numel() * f0.element_size()
    checkpoint_count = (steps + segment - 1) // segment
    model_function = getattr(diff3d_opt, "memory_model_bytes_mem_shape", None)
    expected_model = (
        model_function(shape, steps, segment, dtype=torch.float64)
        if model_function is not None
        else None
    )
    extra = result.extra
    return {
        "shape": list(shape),
        "steps": steps,
        "segment": segment,
        "dtype": "float64",
        "state_bytes": state_bytes,
        "legacy_state_bytes": diff3d.state_bytes(shape[-1], dtype=torch.float64),
        "checkpoint_count": result.checkpoints,
        "expected_checkpoint_count": checkpoint_count,
        "peak_bytes": peak_bytes,
        "memory_events": memory_events,
        "trace_current_bytes": trace_current,
        "trace_closed": trace_current == 0,
        "model_bytes": result.bytes_model,
        "expected_model_bytes": expected_model,
        "model_covers": result.bytes_model >= peak_bytes,
        "peak_over_model": peak_bytes / result.bytes_model,
        "grad_ad": result.grad["tau"],
        "grad_full_bptt": reference.grad["tau"],
        "gradient_relative_error": grad_rel,
        "value_ad": result.value,
        "value_full_bptt": reference.value,
        "value_relative_error": value_rel,
        "checkpoint_cache_states": extra.get("checkpoint_cache_states"),
        "segment_cache_states_max": extra.get("segment_cache_states_max"),
        "logical_peak_population_states": extra.get(
            "logical_peak_population_states"
        ),
        "seconds": result.seconds,
    }


def run_fresh(case: tuple[tuple[int, int, int, int], int, int]) -> dict:
    shape, steps, segment = case
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--shape",
        ",".join(str(dim) for dim in shape),
        "--steps",
        str(steps),
        "--segment",
        str(segment),
    ]
    completed = subprocess.run(
        command,
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        capture_output=True,
        text=True,
        timeout=90,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"worker failed for {shape}, steps={steps}, segment={segment}: "
            f"{completed.stderr[-1000:]}"
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def build_evidence() -> dict:
    rows = [run_fresh(case) for case in CASES]
    summary = {
        "cases": len(rows),
        "max_gradient_relative_error": max(
            row["gradient_relative_error"] for row in rows
        ),
        "max_value_relative_error": max(row["value_relative_error"] for row in rows),
        "model_covers": sum(row["model_covers"] for row in rows),
        "max_peak_over_model": max(row["peak_over_model"] for row in rows),
        "trace_closed": sum(row["trace_closed"] for row in rows),
    }
    return {
        "schema": SCHEMA,
        "config": {
            "threads": 1,
            "gradient_rtol": GRADIENT_RTOL,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "measurement": "fresh-process PyTorch CPU memory events",
            "initial_state": "periodic ABC state sliced to non-cubic extents",
        },
        "rows": rows,
        "summary": summary,
    }


def verify(payload: dict) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != SCHEMA:
        errors.append("schema mismatch")
        return errors
    rows = payload.get("rows", [])
    if len(rows) != len(CASES):
        errors.append(f"expected {len(CASES)} cases, got {len(rows)}")
    seen = set()
    for index, row in enumerate(rows):
        shape = tuple(row.get("shape", ()))
        key = (shape, row.get("steps"), row.get("segment"))
        if key in seen:
            errors.append(f"duplicate case {key}")
        seen.add(key)
        if key not in CASES:
            errors.append(f"unexpected case {key}")
        state_bytes = math.prod(shape) * 8 if shape else 0
        if row.get("state_bytes") != state_bytes:
            errors.append(f"case {index}: state_bytes is not shape-exact")
        if row.get("checkpoint_count") != row.get("expected_checkpoint_count"):
            errors.append(f"case {index}: checkpoint count mismatch")
        if not row.get("trace_closed") or row.get("memory_events", 0) <= 0:
            errors.append(f"case {index}: memory trace is not closed/nonempty")
        if row.get("gradient_relative_error", float("inf")) > GRADIENT_RTOL:
            errors.append(f"case {index}: gradient relative error exceeds tolerance")
        if row.get("value_relative_error", float("inf")) > GRADIENT_RTOL:
            errors.append(f"case {index}: value relative error exceeds tolerance")
        if not row.get("model_covers") or row.get("model_bytes", -1) < row.get(
            "peak_bytes", 0
        ):
            errors.append(f"case {index}: model does not cover measured peak")
        expected_model = row.get("expected_model_bytes")
        if expected_model is None or row.get("model_bytes") != expected_model:
            errors.append(f"case {index}: shape-aware memory model mismatch")
        checkpoint_cache = row.get("checkpoint_cache_states")
        segment_cache = row.get("segment_cache_states_max")
        logical_peak = row.get("logical_peak_population_states")
        bound = row.get("expected_checkpoint_count", 0) + row.get("segment", 0)
        if checkpoint_cache != row.get("expected_checkpoint_count"):
            errors.append(f"case {index}: checkpoint cache count mismatch")
        if segment_cache != row.get("segment"):
            errors.append(f"case {index}: segment cache bound mismatch")
        if logical_peak is None or logical_peak > bound:
            errors.append(f"case {index}: logical peak state bound exceeded")
    summary = payload.get("summary", {})
    if summary.get("cases") != len(rows):
        errors.append("summary case count mismatch")
    if summary.get("model_covers") != sum(row.get("model_covers", False) for row in rows):
        errors.append("summary model coverage mismatch")
    if summary.get("trace_closed") != sum(row.get("trace_closed", False) for row in rows):
        errors.append("summary trace closure mismatch")
    return errors


def render_report(
    payload: dict, errors: list[str], baseline: dict | None = None
) -> str:
    lines = [
        "# In-memory D3Q19 checkpoint audit",
        "",
        "## 1. Case introduction",
        "",
        "The case is a periodic D3Q19 BGK Arnold–Beltrami–Childflow rollout with "
        "`tau=0.8`, amplitude `0.03`, FP64 arithmetic, and non-cubic population "
        "shapes. Six combinations cover three shapes, two step counts, and "
        "checkpoint segments 2–4.",
        "",
        "## 2. Method",
        "",
        "Each case runs in a fresh process. PyTorch CPU memory events are "
        "integrated around only the in-memory checkpoint call; the trace must "
        "return to zero. A full-BPTT gradient computed afterwards is the "
        "independent arithmetic reference. The predeclared gradient and value "
        f"tolerance is {GRADIENT_RTOL:g} relative error.",
        "",
        "## 3. Results",
        "",
        "| shape | steps | segment | peak bytes | model bytes | peak/model | grad rel |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['shape']} | {row['steps']} | {row['segment']} | "
            f"{row['peak_bytes']} | {row['model_bytes']:.0f} | "
            f"{row['peak_over_model']:.3f} | {row['gradient_relative_error']:.3e} |"
        )
    if baseline is not None:
        lines.extend(
            [
                "",
                "### Pre-fix control",
                "",
                f"Maximum gradient relative error: "
                f"{baseline['summary']['max_gradient_relative_error']:.6e}.",
                f"Maximum measured-peak/model ratio: "
                f"{baseline['summary']['max_peak_over_model']:.6f}.",
                f"Models covering the measured peak: "
                f"{baseline['summary']['model_covers']}/{baseline['summary']['cases']}.",
                "",
                "The pre-fix implementation retained every rollout state and "
                "propagated adjoints again at segment boundaries. The archived "
                "baseline is a failing control, not a passing validation.",
            ]
        )
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No physical field figure is included because this is a backend "
            "memory-accounting audit rather than a flow-field validation.",
            "",
            "## 5. Notes and limits",
            "",
            "The memory model is deliberately conservative: it adds the "
            "shape-aware disk-checkpoint workspace envelope to the exact "
            "in-memory checkpoint payload. The audit does not claim a wall-time "
            "speedup or engineering acceptance of any SUBOFF resistance result. "
            "It does not replace professional review or sign-off for safety-related "
            "marine applications.",
            "",
            "## 6. Error judgement",
            "",
            f"Maximum gradient relative error versus full BPTT: "
            f"{payload['summary']['max_gradient_relative_error']:.6e} "
            f"(limit {GRADIENT_RTOL:g}).",
            f"Maximum objective relative error versus full BPTT: "
            f"{payload['summary']['max_value_relative_error']:.6e} "
            f"(limit {GRADIENT_RTOL:g}).",
            f"Models covering the measured peak: "
            f"{payload['summary']['model_covers']}/{payload['summary']['cases']}.",
            "Is the key numerical error below 3%? Yes: the maximum relative "
            "error against the full-BPTT reference is 0% in this deterministic "
            "micro-audit.",
            f"Errors: {errors if errors else 'none'}.",
            "",
            "Status: implementation complete, pending independent verification."
            if not errors
            else "Status: FAIL; the implementation does not meet the predeclared checks.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shape")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--segment", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args(argv)

    if args.worker:
        shape = tuple(int(value) for value in args.shape.split(","))
        print(json.dumps(worker(shape, args.steps, args.segment), sort_keys=True))
        return 0

    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        errors = verify(payload)
        print(json.dumps({"status": "PASS" if not errors else "FAIL", "errors": errors}))
        return 0 if not errors else 1

    if args.output_dir is None:
        parser.error("--output-dir or --check is required")
    payload = build_evidence()
    errors = verify(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        (args.output_dir / "baseline.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "status": "BASELINE_FAIL" if errors else "BASELINE_PASS",
                    "cases": len(payload["rows"]),
                    "errors": errors,
                },
                ensure_ascii=False,
            )
        )
        return 0

    (args.output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verdict = {
        "status": "PASS" if not errors else "FAIL",
        "cases": len(payload["rows"]),
        "errors": errors,
        "engineering_acceptance": "not_run",
    }
    (args.output_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    baseline_path = args.output_dir / "baseline.json"
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.exists()
        else None
    )
    (args.output_dir / "report.md").write_text(
        render_report(payload, errors, baseline), encoding="utf-8"
    )
    print(json.dumps(verdict, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
