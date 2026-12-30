#!/usr/bin/env python3
"""Real forward/backward peak-memory audit for SUBOFF differentiable AD windows.

The matrix covers two hull lengths, two dtypes, three solver routes, three
window lengths, and checkpoint on/off (72 real AD windows).  PyTorch memory
events are integrated around the complete forward and backward pass.  The
legacy saved-tensor estimate is compared with the corrected peak precheck, and
checkpoint/plain pairs must match bitwise on the objective and complete
fluid-weight gradient.

Usage:
    PYTHONPATH=src python3 benchmarks/theme-adapp-1230-1724-14_peak_window.py \
        --output-dir docs/theme-adapp-1230-1724-14
    PYTHONPATH=src python3 benchmarks/theme-adapp-1230-1724-14_peak_window.py \
        --output-dir docs/theme-adapp-1230-1724-14 --check
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.utils.checkpoint

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SUBJECT = REPO / "examples" / "suboff_ad_big.py"
MODEL = SRC / "tensorlbm" / "theme_adapp_1230_1724_14_peak_window.py"
BENCHMARK = Path(__file__).resolve()
SCHEMA = "tensorlbm-suboff-ad-peak-window-v1"
THREADS = 1
TRACE_CLOSE_TOLERANCE_BYTES = 4096


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load(SUBJECT, "suboff_ad_big_peak_subject")
model = _load(MODEL, "suboff_ad_big_peak_model")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()


def _loss_bits(loss: torch.Tensor) -> str:
    return struct.pack(">d", float(loss.detach().cpu())).hex()


def _gradient_sha256(gradient: torch.Tensor) -> str:
    array = gradient.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array).hexdigest()


def _gradient_abs_max(gradient: torch.Tensor) -> float:
    return max(abs(float(torch.amax(gradient))), abs(float(torch.amin(gradient))))


def declared_cases() -> list[dict]:
    cases = []
    for L, dtype_name, (solver, form), window, checkpoint in itertools.product(
        (4.0, 8.0),
        ("float32", "float64"),
        (("eager", "split"), ("gemm", "split"), ("gemm", "packed")),
        (4, 8, 16),
        (False, True),
    ):
        cases.append(
            {
                "L": L,
                "dtype": dtype_name,
                "solver": solver,
                "form": form,
                "window": window,
                "checkpoint": checkpoint,
            }
        )
    return cases


def case_key(case: dict) -> str:
    return (
        f"L={case['L']:g}|dtype={case['dtype']}|solver={case['solver']}|"
        f"form={case['form']}|W={case['window']}|checkpoint={int(case['checkpoint'])}"
    )


def _trace_peak(path: Path) -> tuple[int, int, int]:
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    memory = [event for event in events if event.get("name") == "[memory]"]
    if not memory:
        raise RuntimeError("profiler emitted no memory events")
    memory.sort(key=lambda event: (event["ts"], event["args"]["Ev Idx"]))
    current = 0
    peak = 0
    for event in memory:
        current += int(event["args"]["Bytes"])
        peak = max(peak, current)
    return peak, len(memory), current


def _estimates(case: dict, cells: int, itemsize: int) -> tuple[int, int]:
    field_bytes = cells * 19 * itemsize
    old_saved = (
        subject.saved_per_cell(case["solver"], case["form"], case["checkpoint"])
        * cells
        * case["window"]
        * itemsize
        // 4
    )
    old = 4 * field_bytes + old_saved
    new = model.peak_window_bytes(
        torch.empty(1, 1, 1, dtype=torch.float32 if itemsize == 4 else torch.float64),
        case["solver"],
        case["form"],
        case["window"],
        case["checkpoint"],
    )
    # The model is linear in cell count; recover the per-cell bound exactly.
    new = new * cells
    return old, new


def run_window(case: dict, cfg, weight: torch.Tensor) -> dict:
    """Profile one real AD window and return raw peak plus gradient evidence."""
    dtype = weight.dtype
    fd, trace_name = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    trace_path = Path(trace_name)
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=False,
        ) as prof:
            weight_grad = weight.detach().requires_grad_(True)
            state = subject.initial_field(weight_grad, cfg)
            step = subject.make_step(cfg, weight_grad, case["solver"], case["form"])

            def step_force(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                next_value, probe = step(value)
                return next_value, subject.obstacle_force(probe, 1.0 - weight_grad)[0]

            with subject.SavedBytes() as saved:
                forces = []
                for _ in range(case["window"]):
                    if case["checkpoint"]:
                        state, force = torch.utils.checkpoint.checkpoint(
                            step_force, state, use_reentrant=False
                        )
                    else:
                        state, force = step_force(state)
                    forces.append(force)
                loss = cfg.drag_coefficient(torch.stack(forces).mean())
            loss.backward()
            gradient = weight_grad.grad.detach()
            loss_value = float(loss.detach().cpu())
            loss_bits = _loss_bits(loss)
            gradient_abs_max = _gradient_abs_max(gradient)
            gradient_sha256 = _gradient_sha256(gradient)
            saved_bytes = saved.n
            weight_grad.grad = None
            del gradient, loss, forces, state, step, step_force, weight_grad
            gc.collect()
        prof.export_chrome_trace(str(trace_path))
        peak_bytes, memory_events, trace_current = _trace_peak(trace_path)
    finally:
        trace_path.unlink(missing_ok=True)

    cells = weight.numel()
    itemsize = weight.element_size()
    old_estimate, new_estimate = _estimates(case, cells, itemsize)
    if not math.isfinite(loss_value) or not math.isfinite(gradient_abs_max):
        raise RuntimeError(f"nonfinite AD result for {case_key(case)}")
    if peak_bytes <= 0:
        raise RuntimeError(f"invalid peak measurement for {case_key(case)}")
    if abs(trace_current) > TRACE_CLOSE_TOLERANCE_BYTES:
        raise RuntimeError(
            f"unclosed memory trace for {case_key(case)}: {trace_current} bytes"
        )
    return {
        "case": case,
        "key": case_key(case),
        "cells": cells,
        "field_bytes": cells * 19 * itemsize,
        "measured_peak_bytes": peak_bytes,
        "memory_events": memory_events,
        "trace_current_bytes": trace_current,
        "trace_closed": abs(trace_current) <= TRACE_CLOSE_TOLERANCE_BYTES,
        "old_estimate_bytes": old_estimate,
        "new_estimate_bytes": new_estimate,
        "old_covers": old_estimate >= peak_bytes,
        "new_covers": new_estimate >= peak_bytes,
        "measured_excess_over_old": peak_bytes / old_estimate - 1.0,
        "new_model_margin": new_estimate / peak_bytes - 1.0,
        "saved_bytes": saved_bytes,
        "saved_bytes_per_cell_step": saved_bytes / cells / case["window"],
        "loss": loss_value,
        "loss_bits": loss_bits,
        "gradient_abs_max": gradient_abs_max,
        "gradient_sha256": gradient_sha256,
    }


def _pair_rows(rows: list[dict]) -> list[tuple[dict, dict]]:
    plain = {
        (row["case"]["L"], row["case"]["dtype"], row["case"]["solver"], row["case"]["form"], row["case"]["window"]): row
        for row in rows
        if not row["case"]["checkpoint"]
    }
    pairs = []
    for row in rows:
        case = row["case"]
        if not case["checkpoint"]:
            continue
        key = (case["L"], case["dtype"], case["solver"], case["form"], case["window"])
        pairs.append((plain[key], row))
    return pairs


def summarize(rows: list[dict]) -> dict:
    pairs = _pair_rows(rows)
    checkpoint_rows = [row for row in rows if row["case"]["checkpoint"]]
    return {
        "case_count": len(rows),
        "checkpoint_case_count": len(checkpoint_rows),
        "old_checkpoint_covers": sum(row["old_covers"] for row in checkpoint_rows),
        "new_model_covers": sum(row["new_covers"] for row in rows),
        "checkpoint_plain_pairs": len(pairs),
        "loss_bitwise_matches": sum(
            plain["loss_bits"] == checked["loss_bits"] for plain, checked in pairs
        ),
        "gradient_bitwise_matches": sum(
            plain["gradient_sha256"] == checked["gradient_sha256"]
            for plain, checked in pairs
        ),
        "old_checkpoint_min_excess": min(
            row["measured_excess_over_old"] for row in checkpoint_rows
        ),
        "old_checkpoint_max_excess": max(
            row["measured_excess_over_old"] for row in checkpoint_rows
        ),
        "new_model_min_margin": min(row["new_model_margin"] for row in rows),
        "max_abs_trace_current_bytes": max(
            abs(row["trace_current_bytes"]) for row in rows
        ),
        "all_traces_closed": all(row["trace_closed"] for row in rows),
    }


def collect() -> dict:
    torch.set_num_threads(THREADS)
    cache = {}
    rows = []
    cases = declared_cases()
    for index, case in enumerate(cases, start=1):
        cache_key = (case["L"], case["dtype"])
        if cache_key not in cache:
            dtype = getattr(torch, case["dtype"])
            cache[cache_key] = subject.case(case["L"], torch.device("cpu"), dtype)
        cfg, weight, _ = cache[cache_key]
        rows.append(run_window(case, cfg, weight))
        if index % 12 == 0:
            print(f"profiled {index}/{len(cases)} AD windows", file=sys.stderr, flush=True)
    return {
        "schema": SCHEMA,
        "source_commit": _source_commit(),
        "subject_sha256": _sha256_file(SUBJECT),
        "model_sha256": _sha256_file(MODEL),
        "benchmark_sha256": _sha256_file(BENCHMARK),
        "config": {
            "threads": THREADS,
            "measurement": "PyTorch CPU memory events over complete forward and backward",
            "trace_close_tolerance_bytes": TRACE_CLOSE_TOLERANCE_BYTES,
            "torch_version": torch.__version__,
        },
        "scope": {
            "physical_accuracy_claim": False,
            "engineering_acceptance": "pending-independent-review",
            "remote_jobs": 0,
        },
        "rows": rows,
        "summary": summarize(rows),
        "independent_verification": "pending",
    }


def verify(payload: dict) -> dict:
    if payload.get("schema") != SCHEMA:
        raise AssertionError("schema mismatch")
    if payload.get("subject_sha256") != _sha256_file(SUBJECT):
        raise AssertionError("subject file hash mismatch")
    if payload.get("model_sha256") != _sha256_file(MODEL):
        raise AssertionError("model file hash mismatch")
    if payload.get("benchmark_sha256") != _sha256_file(BENCHMARK):
        raise AssertionError("benchmark file hash mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise AssertionError("rows must be a list")
    expected = {case_key(case): case for case in declared_cases()}
    keys = [row.get("key") for row in rows]
    if len(keys) != len(set(keys)):
        raise AssertionError("duplicate case keys")
    if set(keys) != set(expected):
        raise AssertionError("incomplete or unexpected case matrix")
    for row in rows:
        case = expected[row["key"]]
        if row.get("case") != case:
            raise AssertionError(f"case metadata mismatch: {row['key']}")
        itemsize = 4 if case["dtype"] == "float32" else 8
        if row["field_bytes"] != row["cells"] * 19 * itemsize:
            raise AssertionError(f"field-byte mismatch: {row['key']}")
        old_estimate, new_estimate = _estimates(case, row["cells"], itemsize)
        if row["old_estimate_bytes"] != old_estimate:
            raise AssertionError(f"old estimate mismatch: {row['key']}")
        if row["new_estimate_bytes"] != new_estimate:
            raise AssertionError(f"new estimate mismatch: {row['key']}")
        if row["old_covers"] != (old_estimate >= row["measured_peak_bytes"]):
            raise AssertionError(f"old coverage mismatch: {row['key']}")
        if row["new_covers"] != (new_estimate >= row["measured_peak_bytes"]):
            raise AssertionError(f"new coverage mismatch: {row['key']}")
        if row["measured_peak_bytes"] <= 0 or not row["trace_closed"]:
            raise AssertionError(f"invalid peak trace: {row['key']}")
        if len(row["gradient_sha256"]) != 64:
            raise AssertionError(f"invalid gradient hash: {row['key']}")
    summary = summarize(rows)
    if payload.get("summary") != summary:
        raise AssertionError("summary mismatch")
    if summary["new_model_covers"] != 72:
        raise AssertionError("new model does not cover every measured peak")
    if summary["old_checkpoint_covers"] != 0:
        raise AssertionError("legacy checkpoint model unexpectedly covers a case")
    if summary["checkpoint_plain_pairs"] != 36:
        raise AssertionError("checkpoint pair count mismatch")
    if summary["loss_bitwise_matches"] != 36:
        raise AssertionError("checkpoint changed the objective bits")
    if summary["gradient_bitwise_matches"] != 36:
        raise AssertionError("checkpoint changed a complete gradient")
    return {
        "status": "evidence-consistent",
        "cases": summary["case_count"],
        "new_model_covers": summary["new_model_covers"],
        "old_checkpoint_covers": summary["old_checkpoint_covers"],
        "checkpoint_plain_pairs": summary["checkpoint_plain_pairs"],
        "loss_bitwise_matches": summary["loss_bitwise_matches"],
        "gradient_bitwise_matches": summary["gradient_bitwise_matches"],
        "engineering_acceptance": "pending-independent-review",
    }


def compare_reproduction(archived: dict, fresh: dict) -> dict:
    verify(archived)
    verify(fresh)
    old_rows = {row["key"]: row for row in archived["rows"]}
    new_rows = {row["key"]: row for row in fresh["rows"]}
    fields = (
        "case",
        "cells",
        "field_bytes",
        "measured_peak_bytes",
        "trace_current_bytes",
        "old_estimate_bytes",
        "new_estimate_bytes",
        "old_covers",
        "new_covers",
        "saved_bytes",
        "saved_bytes_per_cell_step",
        "loss",
        "loss_bits",
        "gradient_abs_max",
        "gradient_sha256",
    )
    for key in sorted(old_rows):
        for field in fields:
            if old_rows[key][field] != new_rows[key][field]:
                raise AssertionError(f"reproduction mismatch: {key}:{field}")
    return {"reproduced_cases": len(old_rows)}


def _case_spec() -> dict:
    return {
        "schema": "tensorlbm-suboff-ad-peak-window-case/v1",
        "matrix": {
            "L": [4.0, 8.0],
            "dtype": ["float32", "float64"],
            "solver_form": [["eager", "split"], ["gemm", "split"], ["gemm", "packed"]],
            "window": [4, 8, 16],
            "checkpoint": [False, True],
            "expected_cases": 72,
        },
        "acceptance": {
            "new_model_covers": 72,
            "old_checkpoint_covers": 0,
            "checkpoint_plain_pairs": 36,
            "loss_bitwise_matches": 36,
            "gradient_bitwise_matches": 36,
            "trace_close_tolerance_bytes": TRACE_CLOSE_TOLERANCE_BYTES,
            "minimum_new_pytest_cases": 12,
        },
        "reference_qualification": "PyTorch CPU memory events are an allocator peak reference, not experimental resistance data or engineering acceptance.",
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs" / "theme-adapp-1230-1724-14")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.json"
    if args.check:
        archived = json.loads(results_path.read_text(encoding="utf-8"))
        fresh = collect()
        reproduced = compare_reproduction(archived, fresh)
        verdict = {**verify(fresh), **reproduced}
    else:
        fresh = collect()
        verdict = verify(fresh)
        _write_json(results_path, fresh)
        _write_json(args.output_dir / "case.json", _case_spec())
    _write_json(args.output_dir / "verdict.json", verdict)
    print(json.dumps(verdict, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
