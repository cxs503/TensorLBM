"""Reproduce and verify shape-aware D3Q19 checkpoint resource accounting.

The old implementation sized one population as ``19 * nx**3`` elements.  That
is exact only for cubic grids.  This benchmark runs six non-cubic FP64 cases in
fresh processes, records the legacy underestimate, and checks the corrected
payload, reverse-memory envelope, objective, and gradient against full BPTT.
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

from tensorlbm import diff3d

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
SCHEMA = "tensorlbm-non-cubic-checkpoint-accounting-v1"
GRADIENT_RTOL = 1e-12
BASELINE = REPO / "docs" / "theme_adapp_1230_1315_88" / "baseline.json"
CASES = (
    ((19, 4, 4, 2), 6, 2),
    ((19, 4, 4, 2), 8, 3),
    ((19, 2, 3, 4), 6, 2),
    ((19, 2, 3, 4), 8, 3),
    ((19, 3, 2, 5), 6, 2),
    ((19, 3, 2, 5), 8, 3),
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


def worker(shape: tuple[int, int, int, int], steps: int, segment: int) -> dict:
    torch.set_num_threads(1)
    dtype = torch.float64
    generator = torch.Generator().manual_seed(1729)
    f0 = torch.randn(shape, dtype=dtype, generator=generator)
    fd, trace_name = tempfile.mkstemp(prefix="noncubic_ckpt_", suffix=".json")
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
            gc.collect()
        prof.export_chrome_trace(str(trace))
        peak_bytes, memory_events, trace_current = _trace_peak(trace)
    finally:
        trace.unlink(missing_ok=True)

    reference = diff3d.full_bptt_gradient(f0, 0.8, steps, dtype=dtype)
    grad_rel = abs(result.grad["tau"] - reference.grad["tau"]) / max(
        abs(result.grad["tau"]), abs(reference.grad["tau"]), 1e-300
    )
    value_rel = abs(result.value - reference.value) / max(
        abs(result.value), abs(reference.value), 1e-300
    )
    state_bytes = f0.numel() * f0.element_size()
    payload_bytes = result.checkpoints * state_bytes
    legacy_state_bytes = diff3d.state_bytes(shape[-1], dtype=dtype)
    legacy_payload_bytes = result.checkpoints * legacy_state_bytes
    legacy_model_bytes = diff3d.memory_model_bytes(shape[-1], segment, dtype=dtype)
    return {
        "shape": list(shape),
        "steps": steps,
        "segment": segment,
        "dtype": "float64",
        "state_bytes": state_bytes,
        "checkpoint_count": result.checkpoints,
        "payload_bytes": payload_bytes,
        "recorded_payload_bytes": result.extra["checkpoint_payload_bytes"],
        "payload_exact": result.extra["checkpoint_payload_bytes"] == payload_bytes,
        "legacy_state_bytes": legacy_state_bytes,
        "legacy_payload_bytes": legacy_payload_bytes,
        "payload_underestimate_factor": payload_bytes / legacy_payload_bytes,
        "peak_bytes": peak_bytes,
        "memory_events": memory_events,
        "trace_current_bytes": trace_current,
        "trace_closed": trace_current == 0,
        "model_bytes": result.bytes_model,
        "model_covers": result.bytes_model >= peak_bytes,
        "legacy_model_bytes": legacy_model_bytes,
        "legacy_model_covers": legacy_model_bytes >= peak_bytes,
        "model_underestimate_factor": peak_bytes / legacy_model_bytes,
        "grad_ad": result.grad["tau"],
        "grad_full_bptt": reference.grad["tau"],
        "gradient_relative_error": grad_rel,
        "value_ad": result.value,
        "value_full_bptt": reference.value,
        "value_relative_error": value_rel,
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
        raise RuntimeError(f"worker failed for {case}: {completed.stderr[-1000:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


def run_parent() -> dict:
    rows = [run_fresh(case) for case in CASES]
    payload = {
        "schema": SCHEMA,
        "config": {
            "dtype": "float64",
            "threads": 1,
            "gradient_rtol": GRADIENT_RTOL,
            "measurement": "fresh-process CPU profiler allocation events",
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
        },
        "rows": rows,
        "baseline": json.loads(BASELINE.read_text(encoding="utf-8")),
        "summary": {
            "cases": len(rows),
            "payload_exact": sum(row["payload_exact"] for row in rows),
            "model_covers": sum(row["model_covers"] for row in rows),
            "trace_closed": sum(row["trace_closed"] for row in rows),
            "max_gradient_relative_error": max(
                row["gradient_relative_error"] for row in rows
            ),
            "max_value_relative_error": max(row["value_relative_error"] for row in rows),
            "max_payload_underestimate_factor": max(
                row["payload_underestimate_factor"] for row in rows
            ),
            "max_model_underestimate_factor": max(
                row["model_underestimate_factor"] for row in rows
            ),
        },
    }
    return payload


def verify(payload: dict) -> dict:
    assert payload["schema"] == SCHEMA
    rows = payload["rows"]
    assert len(rows) == len(CASES)
    assert len({(tuple(row["shape"]), row["steps"], row["segment"]) for row in rows}) == len(rows)
    for row in rows:
        shape = tuple(row["shape"])
        assert len(shape) == 4 and shape[0] == 19 and all(dim > 0 for dim in shape)
        assert len(set(shape[1:])) > 1
        assert row["state_bytes"] == math.prod(shape) * 8
        assert row["checkpoint_count"] == math.ceil(row["steps"] / row["segment"])
        assert row["payload_bytes"] == row["checkpoint_count"] * row["state_bytes"]
        assert row["payload_exact"] is True
        assert row["recorded_payload_bytes"] == row["payload_bytes"]
        assert row["memory_events"] > 0
        assert row["trace_closed"] is True
        assert row["model_covers"] is True
        assert row["model_bytes"] >= row["peak_bytes"]
        assert row["gradient_relative_error"] <= GRADIENT_RTOL
        assert row["value_relative_error"] <= GRADIENT_RTOL
    baseline = next(
        row
        for row in rows
        if row["shape"] == [19, 4, 4, 2] and row["steps"] == 6 and row["segment"] == 2
    )
    assert baseline["payload_underestimate_factor"] == 4.0
    assert baseline["legacy_model_covers"] is False
    assert baseline["model_underestimate_factor"] > 2.0
    baseline = payload["baseline"]
    assert baseline["shape"] == [19, 4, 4, 2]
    assert baseline["steps"] == 6 and baseline["segment"] == 2
    assert baseline["recorded_payload_bytes"] * 4 == baseline["payload_bytes"]
    assert baseline["payload_underestimate_factor"] == 4.0
    assert baseline["model_covers"] is False
    assert baseline["model_underestimate_factor"] > 2.0
    summary = payload["summary"]
    assert summary["payload_exact"] == len(rows)
    assert summary["model_covers"] == len(rows)
    assert summary["trace_closed"] == len(rows)
    return {
        "status": "PASS",
        "cases": len(rows),
        "payload_exact": summary["payload_exact"],
        "model_covers": summary["model_covers"],
        "trace_closed": summary["trace_closed"],
        "max_gradient_relative_error": summary["max_gradient_relative_error"],
        "max_value_relative_error": summary["max_value_relative_error"],
        "baseline_payload_underestimate_factor": payload["baseline"]["payload_underestimate_factor"],
        "baseline_model_underestimate_factor": payload["baseline"]["model_underestimate_factor"],
    }


def render_markdown(payload: dict) -> str:
    rows = payload["rows"]
    summary = payload["summary"]
    baseline = payload["baseline"]
    lines = [
        "# Non-cubic D3Q19 checkpoint resource accounting",
        "",
        "## 1. Case introduction",
        "",
        "The case is the differentiable periodic D3Q19 BGK step with `tau=0.8`. "
        "Six FP64 non-cubic population shapes use 6 or 8 steps and checkpoint "
        "segments of 2 or 3. The `(19,4,4,2)`, 6-step, segment-2 row is the "
        "predeclared regression anchor.",
        "",
        "## 2. Method",
        "",
        "Each row runs in a fresh process. PyTorch CPU `[memory]` events are "
        "integrated by timestamp to obtain peak incremental allocated bytes; the "
        "trace must close at zero. The legacy cubic assumption and the corrected "
        "shape-aware payload/model are recorded side by side. Full BPTT is the "
        "arithmetic reference for the objective and tau gradient.",
        "",
        "## 3. Calculation results",
        "",
        "| shape | steps | segment | payload exact | legacy payload factor | peak bytes | model covers | legacy model factor | grad rel |",
        "|---|---:|---:|---|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        shape = "x".join(str(dim) for dim in row["shape"])
        lines.append(
            f"| {shape} | {row['steps']} | {row['segment']} | {row['payload_exact']} | "
            f"{row['payload_underestimate_factor']:.3f} | {row['peak_bytes']} | "
            f"{row['model_covers']} | {row['model_underestimate_factor']:.3f} | "
            f"{row['gradient_relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"Exact payloads: **{summary['payload_exact']}/{summary['cases']}**; "
            f"corrected model coverage: **{summary['model_covers']}/{summary['cases']}**; "
            f"closed traces: **{summary['trace_closed']}/{summary['cases']}**.",
            "",
            f"Maximum gradient relative error: **{summary['max_gradient_relative_error']:.3e}** "
            f"(gate `<=1e-12`). Maximum objective relative error: "
            f"**{summary['max_value_relative_error']:.3e}**.",
            "",
            f"The archived baseline implementation recorded "
            f"**{baseline['recorded_payload_bytes']}** payload bytes versus "
            f"**{baseline['payload_bytes']}** actual tensor bytes "
            f"(**{baseline['payload_underestimate_factor']:.3f}x** underestimate), and "
            f"a **{baseline['model_bytes']:.0f}**-byte model versus a "
            f"**{baseline['peak_bytes']}**-byte measured peak "
            f"(**{baseline['model_underestimate_factor']:.3f}x** underestimate).",
            "",
            "## 4. Figures",
            "",
            "No field figure is included: this backend resource-accounting case is "
            "fully represented by the scalar payload/peak table and raw JSON. A field "
            "cloud map would not test the shape-dependent byte count.",
            "",
            "## 5. Notes and limitations",
            "",
            "The profiler measures incremental allocator events on the CPU runner, not "
            "resident memory or accelerator memory. The corrected model remains the "
            "same conservative implementation-specific envelope, now evaluated with "
            "the actual extents. Serialized file size includes container overhead and "
            "is intentionally not equated with tensor payload bytes.",
            "",
            "## 6. Error judgment",
            "",
            "| quantity | reference | maximum error | <3%? |",
            "|---|---|---:|---|",
            f"| terminal objective | full BPTT | {summary['max_value_relative_error']:.3e} | yes |",
            f"| tau gradient | full BPTT | {summary['max_gradient_relative_error']:.3e} | yes |",
            "| checkpoint payload | exact tensor numel x element size | 0 bytes | yes |",
            "| reverse-memory model | profiler allocation peak | upper bound, "
            f"{summary['model_covers']}/{summary['cases']} covered | not a percent-error claim |",
            "",
            "The numerical references are exact arithmetic controls. The memory "
            "criterion is conservative upper-bound coverage, not a 3% error band.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme_adapp_1230_1315_88_non_cubic_checkpoint_accounting.py "
            "--output-dir docs/theme_adapp_1230_1315_88",
            "PYTHONPATH=src python3 benchmarks/theme_adapp_1230_1315_88_non_cubic_checkpoint_accounting.py "
            "--output-dir docs/theme_adapp_1230_1315_88 --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs" / "theme_adapp_1230_1315_88")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shape", default="19,4,4,2")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--segment", type=int, default=2)
    args = parser.parse_args()
    if args.worker:
        shape = tuple(int(dim) for dim in args.shape.split(","))
        print(json.dumps(worker(shape, args.steps, args.segment), sort_keys=True))
        return 0
    if args.check:
        payload = json.loads((args.output_dir / "results.json").read_text(encoding="utf-8"))
        print(json.dumps(verify(payload), sort_keys=True))
        return 0
    payload = run_parent()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(verify(payload), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
