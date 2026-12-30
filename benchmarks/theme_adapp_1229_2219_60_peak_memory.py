#!/usr/bin/env python3
"""Fresh-process peak-memory audit for the D3Q19 checkpointed VJP.

Each measured case runs in a new process.  The worker records PyTorch CPU
memory events only around ``checkpointed_gradient`` and reports the peak
incremental allocated bytes.  A full-BPTT gradient is computed afterwards as
an independent arithmetic reference; it cannot contaminate the memory window.

Usage:
    PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2219_60_peak_memory.py \
        --output-dir docs/theme_adapp_1229_2219_60
    PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2219_60_peak_memory.py \
        --output-dir docs/theme_adapp_1229_2219_60 --check
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm import diff3d  # noqa: E402

SCHEMA = "tensorlbm-checkpoint-peak-memory-v1"
THREADS = 1
GRADIENT_RTOL = 1e-12
STEP_GROWTH_RTOL = 1.5


def _trace_peak(path: Path) -> tuple[int, int]:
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
    if current != 0:
        raise RuntimeError(f"memory trace did not close at zero: {current}")
    return peak, len(ordered)


def worker(grid: int, steps: int, segment: int, dtype_name: str) -> dict:
    torch.set_num_threads(THREADS)
    dtype = getattr(torch, dtype_name)
    f0 = diff3d.abc_initial(grid, amp=0.03, dtype=dtype)
    fd, trace_name = tempfile.mkstemp(prefix="checkpoint_peak_", suffix=".json")
    os.close(fd)
    trace = Path(trace_name)
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=False,
        ) as prof:
            result = diff3d.checkpointed_gradient(
                f0, 0.8, steps, segment=segment, dtype=dtype
            )
        prof.export_chrome_trace(str(trace))
        peak_bytes, memory_events = _trace_peak(trace)
    finally:
        trace.unlink(missing_ok=True)

    reference = diff3d.full_bptt_gradient(f0, 0.8, steps, dtype=dtype)
    grad_ref = reference.grad["tau"]
    grad_rel = abs(result.grad["tau"] - grad_ref) / max(abs(grad_ref), 1e-300)
    value_rel = abs(result.value - reference.value) / max(abs(reference.value), 1e-300)
    per = diff3d.state_bytes(grid, dtype=dtype)
    old_model_bytes = 5 * per
    new_model_bytes = diff3d.memory_model_bytes(grid, segment, dtype=dtype)
    return {
        "grid": grid,
        "steps": steps,
        "segment": segment,
        "dtype": dtype_name,
        "state_bytes": per,
        "peak_bytes": peak_bytes,
        "peak_states": peak_bytes / per,
        "memory_events": memory_events,
        "old_model_bytes": old_model_bytes,
        "new_model_bytes": new_model_bytes,
        "new_model_states": new_model_bytes / per,
        "old_model_covers": old_model_bytes >= peak_bytes,
        "new_model_covers": new_model_bytes >= peak_bytes,
        "grad_ad": result.grad["tau"],
        "grad_full_bptt": grad_ref,
        "gradient_relative_error": grad_rel,
        "value_ad": result.value,
        "value_full_bptt": reference.value,
        "value_relative_error": value_rel,
        "checkpoint_count": result.checkpoints,
        "n_forward_steps": result.n_forward_steps,
        "seconds": result.seconds,
    }


def declared_cases() -> list[tuple[int, int, int, str]]:
    cases = []
    for dtype_name in ("float32", "float64"):
        for grid in (4, 8, 16):
            for steps, segment in ((16, 1), (32, 16), (32, 32)):
                cases.append((grid, steps, segment, dtype_name))
    cases.extend(((8, 8, 8, "float64"), (8, 64, 8, "float64")))
    return cases



def _fork_worker(case, connection) -> None:
    try:
        connection.send(("ok", worker(*case)))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def run_fresh_case(case: tuple[int, int, int, str]) -> dict:
    """Run one case in a clean child process without re-importing the runtime."""
    if "fork" in mp.get_all_start_methods():
        context = mp.get_context("fork")
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=_fork_worker, args=(case, child))
        process.start()
        child.close()
        if not parent.poll(90):
            process.terminate()
            process.join()
            raise TimeoutError(f"peak-memory worker timed out: {case}")
        status, payload = parent.recv()
        parent.close()
        process.join()
        if status != "ok" or process.exitcode != 0:
            raise RuntimeError(f"peak-memory worker failed for {case}: {payload}")
        return payload

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--grid",
        str(case[0]),
        "--steps",
        str(case[1]),
        "--segment",
        str(case[2]),
        "--dtype",
        case[3],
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
            f"worker failed for {case}: {completed.stderr[-1000:]}"
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def run_parent(output_dir: Path) -> dict:
    torch.set_num_threads(THREADS)
    rows = []
    for case in declared_cases():
        grid, steps, segment, dtype_name = case
        row = run_fresh_case(case)
        rows.append(row)
        print(
            f"[peak] grid={grid:>2} steps={steps:>2} segment={segment:>2} "
            f"{dtype_name}: measured={row['peak_states']:.3f} states, "
            f"model={row['new_model_states']:.3f}, "
            f"grad_rel={row['gradient_relative_error']:.3e}",
            flush=True,
        )

    old_under = sum(not row["old_model_covers"] for row in rows)
    payload = {
        "schema": SCHEMA,
        "config": {
            "threads": THREADS,
            "gradient_rtol": GRADIENT_RTOL,
            "step_growth_rtol": STEP_GROWTH_RTOL,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "measurement": "fresh-child-process PyTorch CPU memory events",
        },
        "rows": rows,
        "summary": {
            "cases": len(rows),
            "new_model_covers": sum(row["new_model_covers"] for row in rows),
            "old_model_underestimates": old_under,
            "max_gradient_relative_error": max(
                row["gradient_relative_error"] for row in rows
            ),
            "max_value_relative_error": max(row["value_relative_error"] for row in rows),
            "max_old_underestimate_factor": max(
                row["peak_bytes"] / row["old_model_bytes"] for row in rows
            ),
            "min_new_model_margin_states": min(
                row["new_model_states"] - row["peak_states"] for row in rows
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "REPORT.md").write_text(render_markdown(payload), encoding="utf-8")
    return payload


def verify(payload: dict) -> dict:
    assert payload["schema"] == SCHEMA
    rows = payload["rows"]
    assert len(rows) >= 12
    assert len({(r["grid"], r["steps"], r["segment"], r["dtype"]) for r in rows}) == len(rows)
    for row in rows:
        assert row["state_bytes"] == diff3d.state_bytes(
            row["grid"], dtype=getattr(torch, row["dtype"])
        )
        assert row["memory_events"] > 0
        assert row["peak_bytes"] > 0
        assert row["new_model_bytes"] == diff3d.memory_model_bytes(
            row["grid"], row["segment"], dtype=getattr(torch, row["dtype"])
        )
        assert row["new_model_covers"] is True
        assert row["new_model_bytes"] >= row["peak_bytes"]
        assert row["gradient_relative_error"] <= GRADIENT_RTOL
        assert row["value_relative_error"] <= GRADIENT_RTOL
        assert row["checkpoint_count"] == (row["steps"] + row["segment"] - 1) // row["segment"]
    assert sum(not row["old_model_covers"] for row in rows) >= 2
    pair = [
        row
        for row in rows
        if row["grid"] == 8
        and row["segment"] == 8
        and row["dtype"] == "float64"
        and row["steps"] in (8, 64)
    ]
    assert len(pair) == 2
    low = next(row for row in pair if row["steps"] == 8)
    high = next(row for row in pair if row["steps"] == 64)
    assert high["peak_bytes"] <= STEP_GROWTH_RTOL * low["peak_bytes"]
    summary = payload["summary"]
    assert summary["cases"] == len(rows)
    assert summary["new_model_covers"] == len(rows)
    assert summary["old_model_underestimates"] == sum(
        not row["old_model_covers"] for row in rows
    )
    assert summary["max_gradient_relative_error"] == max(
        row["gradient_relative_error"] for row in rows
    )
    assert summary["max_old_underestimate_factor"] == max(
        row["peak_bytes"] / row["old_model_bytes"] for row in rows
    )
    assert summary["min_new_model_margin_states"] == min(
        row["new_model_states"] - row["peak_states"] for row in rows
    )
    return {
        "status": "PASS",
        "cases": len(rows),
        "new_model_covers": summary["new_model_covers"],
        "old_model_underestimates": summary["old_model_underestimates"],
        "max_gradient_relative_error": summary["max_gradient_relative_error"],
        "step_growth_ratio": high["peak_bytes"] / low["peak_bytes"],
    }


def render_markdown(payload: dict) -> str:
    rows = payload["rows"]
    summary = payload["summary"]
    lines = [
        "# Segment-dependent checkpoint reverse peak-memory audit",
        "",
        "## 1. Case introduction",
        "",
        "The physical case is a periodic D3Q19 BGK Arnold–Beltrami–Childflow "
        "rollout with `tau=0.8` and amplitude `0.03`. Grids are 4, 8, and 16; "
        "steps are 8, 16, 32, and 64; checkpoint segments are 1, 8, 16, and 32. "
        "FP32 and FP64 are measured. Every row runs in a fresh child process, and "
        "only the checkpointed call is inside the profiler window.",
        "",
        "## 2. Method",
        "",
        "PyTorch CPU `[memory]` events are integrated by timestamp to obtain peak "
        "incremental allocated bytes. The trace must return to zero. The old "
        "five-state model is retained as a falsification control. The corrected "
        "model counts the segment cache, one-step saved tensors, live states, and "
        "a conservative reverse workspace.",
        "",
        "## 3. Calculation results",
        "",
        "| grid | steps | segment | dtype | measured states | old model | new model | grad rel |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['grid']} | {row['steps']} | {row['segment']} | {row['dtype']} | "
            f"{row['peak_states']:.3f} | {row['old_model_bytes'] / row['state_bytes']:.3f} | "
            f"{row['new_model_states']:.3f} | {row['gradient_relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"Cases: **{summary['cases']}**; corrected-model upper-bound coverage: "
            f"**{summary['new_model_covers']}/{summary['cases']}**.",
            "",
            f"Old five-state model underestimates **{summary['old_model_underestimates']}/"
            f"{summary['cases']}** measured peaks; the largest measured/old-model "
            f"ratio is **{summary['max_old_underestimate_factor']:.3f}x**.",
            "",
            f"Minimum corrected-model margin over the measured peak: "
            f"**{summary['min_new_model_margin_states']:.3f} population states**.",
            "",
            f"Maximum AD/full-BPTT gradient relative error: "
            f"**{summary['max_gradient_relative_error']:.3e}** (gate `<=1e-12`).",
            "",
            "## 4. Figures",
            "",
            "No field figure is included: this backend audit is fully represented "
            "by the scalar memory-envelope table and raw JSON, and a field plot "
            "would add no evidence for the peak-memory claim.",
            "",
            "## 5. Notes and limitations",
            "",
            "The audit measures small CPU grids and allocator allocations, not resident "
            "memory or accelerator memory. The corrected constants are a conservative "
            "capacity model for this implementation; they are not a universal allocator "
            "prediction. The 30-state small-segment floor is deliberately conservative; "
            "it should be re-profiled if the one-step kernel or autograd runtime changes.",
            "",
            "## 6. Error judgment",
            "",
            "| quantity | reference | maximum error | <3%? |",
            "|---|---|---:|---|",
            f"| terminal objective | full BPTT | {summary['max_value_relative_error']:.3e} | yes |",
            f"| tau gradient | full BPTT | {summary['max_gradient_relative_error']:.3e} | yes |",
            f"| peak-memory model | profiler allocation peak | upper bound, "
            f"{summary['new_model_covers']}/{summary['cases']} covered | not a percent-error claim |",
            "",
            "The gradient and objective references are exact arithmetic controls, so "
            "both explicit percent-error questions are answered yes. Memory has no "
            "single experimental reference value; the predeclared criterion is conservative "
            "upper-bound coverage rather than a 3% error band.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2219_60_peak_memory.py "
            "--output-dir docs/theme_adapp_1229_2219_60",
            "PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2219_60_peak_memory.py "
            "--output-dir docs/theme_adapp_1229_2219_60 --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs" / "theme_adapp_1229_2219_60")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--segment", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.grid, args.steps, args.segment, args.dtype), sort_keys=True))
        return 0
    if args.check:
        payload = json.loads((args.output_dir / "results.json").read_text(encoding="utf-8"))
        print(json.dumps(verify(payload), sort_keys=True))
        return 0
    payload = run_parent(args.output_dir)
    print(json.dumps(verify(payload), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
