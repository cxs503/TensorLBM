#!/usr/bin/env python3
"""Reproduce the differentiable-LBM checkpoint disk lifecycle/accounting audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tensorlbm import diff3d  # noqa: E402

SCHEMA = "theme-adapp-checkpoint-accounting/1"


def relative(got: float, ref: float) -> float:
    return abs(got - ref) / max(abs(got), abs(ref), 1e-300)


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def foreign_files() -> dict[str, bytes]:
    return {
        "foreign.txt": b"keep-text",
        "ck_0000000.pt": b"keep-legacy-name",
        "ck_0000000_keep.pt": b"keep-prefix",
        "notes.md": b"keep-notes",
    }


def run_accounting_case(f0, ref_grad: float, segment: int, steps: int):
    with tempfile.TemporaryDirectory() as directory:
        result = diff3d.checkpointed_gradient(
            f0,
            0.8,
            steps,
            segment=segment,
            ckpt_dir=directory,
            cleanup=False,
        )
        names = result.extra["checkpoint_file_names"]
        sizes = [os.path.getsize(os.path.join(directory, name)) for name in names]
        plan = diff3d.checkpoint_disk_plan(
            int(f0.shape[-1]), steps, segment, dtype=torch.float64
        )
        row = {
            "segment": segment,
            "checkpoint_count": result.checkpoints,
            "expected_checkpoint_count": math.ceil(steps / segment),
            "gradient_tau": result.grad["tau"],
            "full_bptt_gradient_tau": ref_grad,
            "gradient_relative_error": relative(result.grad["tau"], ref_grad),
            "file_sizes_bytes": sizes,
            "stat_write_bytes": sum(sizes),
            "recorded_write_bytes": result.extra["checkpoint_write_bytes"],
            "stat_read_bytes": sum(sizes),
            "recorded_read_bytes": result.extra["checkpoint_read_bytes"],
            "recorded_peak_bytes": result.extra["checkpoint_peak_bytes"],
            "recorded_io_bytes": result.extra["checkpoint_io_bytes"],
            "plan_payload_bytes": plan["payload_bytes"],
            "recorded_payload_bytes": result.extra["checkpoint_payload_bytes"],
            "write_seconds": result.extra["checkpoint_write_seconds"],
            "read_seconds": result.extra["checkpoint_read_seconds"],
            "retained": result.extra["checkpoint_retained"],
            "cleanup_errors": result.extra["checkpoint_cleanup_errors"],
        }
    return row


def run_foreign_cleanup(f0, steps: int):
    with tempfile.TemporaryDirectory() as directory:
        before = foreign_files()
        for name, payload in before.items():
            (Path(directory) / name).write_bytes(payload)
        diff3d.checkpointed_gradient(
            f0, 0.8, steps, segment=2, ckpt_dir=directory, cleanup=True
        )
        after = {name: (Path(directory) / name).read_bytes() for name in before}
        remaining = sorted(os.listdir(directory))
    return {
        "foreign_count": len(before),
        "preserved_count": sum(after[name] == before[name] for name in before),
        "before_sha256": {name: digest(payload) for name, payload in before.items()},
        "after_sha256": {name: digest(payload) for name, payload in after.items()},
        "remaining_names": remaining,
        "created_residual_count": len(set(remaining) - set(before)),
    }


def run_exception_cleanup(f0, steps: int):
    with tempfile.TemporaryDirectory() as directory:
        before = foreign_files()
        for name, payload in before.items():
            (Path(directory) / name).write_bytes(payload)

        def broken_loss(_field):
            raise RuntimeError("intentional loss failure")

        try:
            diff3d.checkpointed_gradient(
                f0,
                0.8,
                steps,
                loss_fn=broken_loss,
                segment=2,
                ckpt_dir=directory,
                cleanup=True,
            )
        except RuntimeError as error:
            error_text = str(error)
        else:
            raise AssertionError("broken loss did not raise")
        after = {name: (Path(directory) / name).read_bytes() for name in before}
        remaining = sorted(os.listdir(directory))
    return {
        "error": error_text,
        "foreign_count": len(before),
        "preserved_count": sum(after[name] == before[name] for name in before),
        "remaining_names": remaining,
        "created_residual_count": len(set(remaining) - set(before)),
    }


def verify(payload: dict) -> dict:
    assert payload["schema"] == SCHEMA
    steps = payload["steps"]
    assert len(payload["rows"]) == 6
    for row in payload["rows"]:
        segment = row["segment"]
        assert row["checkpoint_count"] == math.ceil(steps / segment)
        assert row["checkpoint_count"] == row["expected_checkpoint_count"]
        assert row["gradient_relative_error"] <= 1e-12
        assert row["stat_write_bytes"] == row["recorded_write_bytes"]
        assert row["stat_read_bytes"] == row["recorded_read_bytes"]
        assert row["recorded_peak_bytes"] == row["recorded_write_bytes"]
        assert row["recorded_io_bytes"] == (
            row["recorded_write_bytes"] + row["recorded_read_bytes"]
        )
        assert row["plan_payload_bytes"] == row["recorded_payload_bytes"]
        assert row["retained"] is True
        assert row["cleanup_errors"] == []
    normal = payload["lifecycle"]["foreign_cleanup"]
    failure = payload["lifecycle"]["exception_cleanup"]
    assert normal["preserved_count"] == normal["foreign_count"] == 4
    assert normal["created_residual_count"] == 0
    assert failure["preserved_count"] == failure["foreign_count"] == 4
    assert failure["created_residual_count"] == 0
    return {
        "status": "PASS",
        "cases": len(payload["rows"]),
        "max_gradient_relative_error": max(
            row["gradient_relative_error"] for row in payload["rows"]
        ),
        "foreign_files_preserved": normal["preserved_count"] + failure["preserved_count"],
        "created_residuals": normal["created_residual_count"]
        + failure["created_residual_count"],
    }


def render_markdown(payload: dict) -> str:
    rows = payload["rows"]
    max_error = max(row["gradient_relative_error"] for row in rows)
    lines = [
        "# Differentiable LBM checkpoint disk lifecycle and accounting",
        "",
        "## Scope",
        "",
        f"FP64 D3Q19 periodic rollout, grid={payload['grid']}, steps={payload['steps']}; "
        "six checkpoint intervals are compared with full BPTT.",
        "",
        "## Method",
        "",
        "Each case retains its invocation-private checkpoint files, independently stats "
        "them, and compares the recorded write/read bytes with the filesystem. Two "
        "lifecycle probes pre-place four foreign files: one completes normally and one "
        "raises from the loss after checkpoints have been written.",
        "",
        "## Results",
        "",
        "| K | checkpoints | rel grad | stat write B | recorded write B | read B | payload B |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['segment']} | {row['checkpoint_count']} | "
            f"{row['gradient_relative_error']:.3e} | {row['stat_write_bytes']} | "
            f"{row['recorded_write_bytes']} | {row['recorded_read_bytes']} | "
            f"{row['recorded_payload_bytes']} |"
        )
    normal = payload["lifecycle"]["foreign_cleanup"]
    failure = payload["lifecycle"]["exception_cleanup"]
    lines.extend(
        [
            "",
            f"Maximum gradient relative error: **{max_error:.3e}** (gate `<=1e-12`).",
            "",
            f"Normal cleanup preserved **{normal['preserved_count']}/{normal['foreign_count']}** "
            f"foreign files and left **{normal['created_residual_count']}** created residuals.",
            "",
            f"Exception cleanup preserved **{failure['preserved_count']}/{failure['foreign_count']}** "
            f"foreign files and left **{failure['created_residual_count']}** created residuals.",
            "",
            "## Limitations",
            "",
            "The audit uses a small grid and measures serialized file size on the current "
            "filesystem. It does not claim production-scale throughput or capacity.",
            "",
            "No figure is included because this backend audit is fully represented by the "
            "scalar accounting table and raw JSON; a field plot would not add evidence.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme_adapp_1229_1748_49_checkpoint_accounting.py "
            "--output-dir docs/evidence/theme_adapp_1229_1748_49",
            "PYTHONPATH=src python3 benchmarks/theme_adapp_1229_1748_49_checkpoint_accounting.py "
            "--output-dir docs/evidence/theme_adapp_1229_1748_49 --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(REPO / "docs" / "evidence" / "theme_adapp_1229_1748_49"),
    )
    parser.add_argument("--grid", type=int, default=6)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--segments", default="1,2,4,8,16,40")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_dir)
    result_path = output / "results.json"
    if args.check:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        print(json.dumps(verify(payload), sort_keys=True))
        return 0

    torch.set_num_threads(2)
    segments = [int(value) for value in args.segments.split(",")]
    if sorted(segments) != [1, 2, 4, 8, 16, 40]:
        parser.error("--segments must be 1,2,4,8,16,40 for the declared audit")
    f0 = diff3d.abc_initial(args.grid, amp=0.03, dtype=torch.float64)
    ref = diff3d.full_bptt_gradient(f0, 0.8, args.steps)
    started = time.perf_counter()
    rows = [run_accounting_case(f0, ref.grad["tau"], segment, args.steps) for segment in segments]
    payload = {
        "schema": SCHEMA,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "dtype": "float64",
        "grid": args.grid,
        "steps": args.steps,
        "tau": 0.8,
        "amplitude": 0.03,
        "rows": rows,
        "lifecycle": {
            "foreign_cleanup": run_foreign_cleanup(f0, args.steps),
            "exception_cleanup": run_exception_cleanup(f0, args.steps),
        },
        "wall_seconds": time.perf_counter() - started,
    }
    verdict = verify(payload)
    payload["verdict"] = verdict
    output.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(verdict, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
