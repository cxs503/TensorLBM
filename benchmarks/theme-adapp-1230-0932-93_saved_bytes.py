"""Saved-tensor byte audit for the SUBOFF differentiable GEMM AD window.

The subject is ``examples/suboff_ad_big.py``.  Each case runs the real
``differentiable_step_gemm`` chain on a small CPU grid and counts tensors saved
for backward with autograd hooks.  Checkpointed and plain windows are compared
bitwise on both the drag objective and the complete fluid-weight gradient.

Usage:
    PYTHONPATH=src python3 benchmarks/theme-adapp-1230-0932-93_saved_bytes.py \
        --output-dir docs/theme-adapp-1230-0932-93
    PYTHONPATH=src python3 benchmarks/theme-adapp-1230-0932-93_saved_bytes.py \
        --output-dir docs/theme-adapp-1230-0932-93 --check

The check mode reruns all 72 windows and compares raw measurements, not only
summary flags.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import torch
import torch.utils.checkpoint

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SUBJECT = REPO / "examples" / "suboff_ad_big.py"
BENCHMARK = Path(__file__).resolve()
SCHEMA = "tensorlbm-suboff-ad-saved-bytes-v1"
THREADS = 1
OLD_CHECKPOINT_FP32 = 76
OLD_EAGER_FP32 = 756
OLD_GEMM_FP32 = 259
OLD_GEMM_MIN_EXCESS = 0.34


def _load_subject():
    spec = importlib.util.spec_from_file_location("suboff_ad_big_subject", SUBJECT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the saved-byte model subject")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load_subject()


class SavedBytes:
    """Count bytes of tensors saved for backward inside the context."""

    def __enter__(self):
        self.n = 0
        self._cm = torch.autograd.graph.saved_tensors_hooks(self._pack, lambda tensor: tensor)
        self._cm.__enter__()
        return self

    def _pack(self, tensor: torch.Tensor) -> torch.Tensor:
        self.n += tensor.numel() * tensor.element_size()
        return tensor

    def __exit__(self, *args):
        return self._cm.__exit__(*args)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def _gradient_sha256(gradient: torch.Tensor) -> str:
    raw = gradient.detach().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _loss_bits(loss: torch.Tensor) -> str:
    return struct.pack(">d", float(loss.detach().cpu())).hex()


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


def run_window(case: dict, cfg, weight: torch.Tensor) -> dict:
    """Run one real AD window and return saved bytes plus full-gradient evidence."""
    dtype = weight.dtype
    weight_grad = weight.detach().requires_grad_(True)
    state = subject.initial_field(weight_grad, cfg)
    step = subject.make_step(cfg, weight_grad, case["solver"], case["form"])

    def step_force(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        next_value, probe = step(value)
        return next_value, subject.obstacle_force(probe, 1.0 - weight_grad)[0]

    with SavedBytes() as saved:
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
    gradient = weight_grad.grad.detach().clone()
    cells = weight.numel()
    saved_per_cell_step = saved.n / cells / case["window"]
    if not math.isfinite(saved_per_cell_step) or saved_per_cell_step <= 0:
        raise RuntimeError(f"invalid saved-byte measurement for {case_key(case)}")
    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
        raise RuntimeError(f"nonfinite AD result for {case_key(case)}")
    return {
        "cells": cells,
        "saved_bytes": saved.n,
        "saved_bytes_per_cell_step": saved_per_cell_step,
        "loss": float(loss.detach().cpu()),
        "loss_bits": _loss_bits(loss),
        "gradient_abs_max": float(gradient.abs().max()),
        "gradient_sha256": _gradient_sha256(gradient),
    }


def model_bytes_per_cell_step(case: dict) -> float:
    element_size = 4 if case["dtype"] == "float32" else 8
    return subject.saved_per_cell(case["solver"], case["form"], case["checkpoint"]) * (
        element_size / 4
    )


def old_model_bytes_per_cell_step(case: dict) -> float:
    element_size = 4 if case["dtype"] == "float32" else 8
    if case["checkpoint"]:
        value = OLD_CHECKPOINT_FP32
    elif case["solver"] == "eager":
        value = OLD_EAGER_FP32
    else:
        value = OLD_GEMM_FP32
    return value * (element_size / 4)


def collect() -> dict:
    torch.set_num_threads(THREADS)
    cache = {}
    rows = []
    for case in declared_cases():
        cache_key = (case["L"], case["dtype"])
        if cache_key not in cache:
            dtype = getattr(torch, case["dtype"])
            cache[cache_key] = subject.case(case["L"], torch.device("cpu"), dtype)
        cfg, weight, _ = cache[cache_key]
        measured = run_window(case, cfg, weight)
        model = model_bytes_per_cell_step(case)
        old_model = old_model_bytes_per_cell_step(case)
        measured_value = measured["saved_bytes_per_cell_step"]
        rows.append(
            {
                "case": case,
                "key": case_key(case),
                **measured,
                "model_bytes_per_cell_step": model,
                "model_covers": model >= measured_value,
                "old_model_bytes_per_cell_step": old_model,
                "old_model_covers": old_model >= measured_value,
                "old_model_shortfall_fraction": 1.0 - old_model / measured_value,
                "measured_excess_over_old_model": measured_value / old_model - 1.0,
            }
        )
    return {
        "schema": SCHEMA,
        "source_commit": _source_commit(),
        "subject_sha256": _sha256_file(SUBJECT),
        "benchmark_sha256": _sha256_file(BENCHMARK),
        "config": {
            "threads": THREADS,
            "measurement": "autograd saved-tensors hooks during the forward window",
            "gradient_comparison": "bitwise complete fluid-weight gradient",
            "old_gemm_min_excess": OLD_GEMM_MIN_EXCESS,
            "torch_version": torch.__version__,
        },
        "rows": rows,
        "summary": summarize(rows),
    }


def _pair_rows(rows: list[dict]) -> list[tuple[dict, dict]]:
    plain = {
        (
            row["case"]["L"],
            row["case"]["dtype"],
            row["case"]["solver"],
            row["case"]["form"],
            row["case"]["window"],
        ): row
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
    old_gemm_fp32 = [
        row
        for row in rows
        if row["case"]["solver"] == "gemm"
        and row["case"]["dtype"] == "float32"
        and not row["case"]["checkpoint"]
    ]
    return {
        "cases": len(rows),
        "new_model_covers": sum(row["model_covers"] for row in rows),
        "old_gemm_fp32_cases": len(old_gemm_fp32),
        "old_gemm_fp32_underestimates": sum(
            not row["old_model_covers"] for row in old_gemm_fp32
        ),
        "min_old_gemm_fp32_shortfall_fraction": min(
            row["old_model_shortfall_fraction"] for row in old_gemm_fp32
        ),
        "max_old_gemm_fp32_shortfall_fraction": max(
            row["old_model_shortfall_fraction"] for row in old_gemm_fp32
        ),
        "min_measured_excess_over_old_gemm_fp32": min(
            row["measured_excess_over_old_model"] for row in old_gemm_fp32
        ),
        "checkpoint_pairs": len(pairs),
        "checkpoint_loss_bitwise_matches": sum(
            plain["loss_bits"] == checked["loss_bits"] for plain, checked in pairs
        ),
        "checkpoint_gradient_bitwise_matches": sum(
            plain["gradient_sha256"] == checked["gradient_sha256"]
            and plain["gradient_abs_max"] == checked["gradient_abs_max"]
            for plain, checked in pairs
        ),
    }


def verify(payload: dict) -> dict:
    if payload.get("schema") != SCHEMA:
        raise AssertionError("unexpected schema")
    if payload.get("subject_sha256") != _sha256_file(SUBJECT):
        raise AssertionError("subject file hash does not match the evidence")
    if payload.get("benchmark_sha256") != _sha256_file(BENCHMARK):
        raise AssertionError("benchmark file hash does not match the evidence")
    rows = payload.get("rows", [])
    expected = {case_key(case): case for case in declared_cases()}
    if len(rows) != len(expected) or {row.get("key") for row in rows} != set(expected):
        raise AssertionError("case matrix is incomplete or contains duplicates")
    for row in rows:
        case = row["case"]
        if case != expected[row["key"]]:
            raise AssertionError(f"case metadata mismatch: {row['key']}")
        measured = row["saved_bytes_per_cell_step"]
        if not math.isfinite(measured) or measured <= 0:
            raise AssertionError(f"invalid saved-byte value: {row['key']}")
        if row["model_bytes_per_cell_step"] != model_bytes_per_cell_step(case):
            raise AssertionError(f"model value mismatch: {row['key']}")
        if row["old_model_bytes_per_cell_step"] != old_model_bytes_per_cell_step(case):
            raise AssertionError(f"old-model value mismatch: {row['key']}")
        if not row["model_covers"] or row["model_bytes_per_cell_step"] < measured:
            raise AssertionError(f"new model does not cover measurement: {row['key']}")
        if row["old_model_covers"] != (
            row["old_model_bytes_per_cell_step"] >= measured
        ):
            raise AssertionError(f"old-model coverage flag mismatch: {row['key']}")
    summary = summarize(rows)
    if payload.get("summary") != summary:
        raise AssertionError("summary does not match raw rows")
    if summary["new_model_covers"] != summary["cases"]:
        raise AssertionError("new model does not cover every case")
    if summary["old_gemm_fp32_underestimates"] != summary["old_gemm_fp32_cases"]:
        raise AssertionError("old GEMM model was not falsified in every FP32 case")
    if summary["min_measured_excess_over_old_gemm_fp32"] < OLD_GEMM_MIN_EXCESS:
        raise AssertionError("old GEMM underestimate is below the predeclared floor")
    if summary["checkpoint_pairs"] != 36:
        raise AssertionError("checkpoint pair count is not 36")
    if summary["checkpoint_loss_bitwise_matches"] != summary["checkpoint_pairs"]:
        raise AssertionError("checkpoint changed a loss value")
    if summary["checkpoint_gradient_bitwise_matches"] != summary["checkpoint_pairs"]:
        raise AssertionError("checkpoint changed a complete weight gradient")
    return {
        "status": "evidence-consistent",
        "cases": summary["cases"],
        "new_model_covers": summary["new_model_covers"],
        "old_gemm_fp32_underestimates": summary["old_gemm_fp32_underestimates"],
        "min_old_gemm_fp32_shortfall_fraction": summary[
            "min_old_gemm_fp32_shortfall_fraction"
        ],
        "min_measured_excess_over_old_gemm_fp32": summary[
            "min_measured_excess_over_old_gemm_fp32"
        ],
        "checkpoint_gradient_bitwise_matches": summary[
            "checkpoint_gradient_bitwise_matches"
        ],
        "independent_verification": "pending",
    }


def compare_reproduction(archived: dict, fresh: dict) -> dict:
    """Compare raw measurements from an archived run and a fresh run."""
    old_rows = {row["key"]: row for row in archived["rows"]}
    new_rows = {row["key"]: row for row in fresh["rows"]}
    if set(old_rows) != set(new_rows):
        raise AssertionError("reproduction case matrix differs from the archive")
    fields = (
        "saved_bytes",
        "saved_bytes_per_cell_step",
        "loss_bits",
        "gradient_abs_max",
        "gradient_sha256",
    )
    for key in old_rows:
        for field in fields:
            if old_rows[key][field] != new_rows[key][field]:
                raise AssertionError(f"reproduction mismatch for {key}: {field}")
    if archived["summary"] != fresh["summary"]:
        raise AssertionError("reproduction summary differs from the archive")
    return {"reproduced_cases": len(old_rows), "raw_measurements_equal": True}


def render_markdown(payload: dict) -> str:
    rows = payload["rows"]
    summary = payload["summary"]
    grouped = {}
    for row in rows:
        case = row["case"]
        key = (case["dtype"], case["solver"], case["form"], case["checkpoint"])
        grouped.setdefault(key, []).append(row)
    lines = [
        "# SUBOFF differentiable GEMM saved-byte model audit",
        "",
        "## 1. Case introduction",
        "",
        "The physical backdrop is the bare-hull SUBOFF drag objective used for geometry "
        "optimization. This audit does not compute a resistance accuracy claim; it tests "
        "the memory precheck that chooses a differentiable AD window. The matrix uses "
        "L=4/8, W=4/8/16, FP32/FP64, eager/GEMM split/GEMM packed, and checkpoint on/off "
        "(72 real AD windows).",
        "",
        "## 2. Method",
        "",
        "Each window starts from the same rest field and differentiates the window-mean "
        "drag with respect to the complete fluid-weight tensor. Autograd saved-tensor "
        "hooks count bytes during the forward window. The subject model is "
        "`saved_per_cell`; FP64 scales the FP32 model by two. Checkpointed and plain "
        "windows are paired, and both the objective bits and SHA-256 of the complete "
        "gradient must match. Raw rows, source commit, and subject/benchmark hashes are "
        "stored in `results.json`. Check mode reruns all 72 windows and requires raw "
        "measurements to match the archive exactly.",
        "",
        "## 3. Calculation results",
        "",
        "| dtype | solver | form | checkpoint | measured min–max B/cell/step | model B/cell/step | covered |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for key in sorted(grouped):
        dtype, solver, form, checkpoint = key
        values = [row["saved_bytes_per_cell_step"] for row in grouped[key]]
        model = grouped[key][0]["model_bytes_per_cell_step"]
        covered = sum(row["model_covers"] for row in grouped[key])
        lines.append(
            f"| {dtype} | {solver} | {form} | {int(checkpoint)} | "
            f"{min(values):.6f}–{max(values):.6f} | {model:.1f} | {covered}/{len(values)} |"
        )
    lines.extend(
        [
            "",
            f"New-model coverage: **{summary['new_model_covers']}/{summary['cases']}**. "
            f"Old GEMM FP32 model underestimates **{summary['old_gemm_fp32_underestimates']}/"
            f"{summary['old_gemm_fp32_cases']}** cases; its shortfall relative to the "
            f"measurement is **{100 * summary['min_old_gemm_fp32_shortfall_fraction']:.3f}%–"
            f"{100 * summary['max_old_gemm_fp32_shortfall_fraction']:.3f}%**. Equivalently, "
            f"the measurement is at least **{100 * summary['min_measured_excess_over_old_gemm_fp32']:.3f}%** "
            "above the old model.",
            "",
            f"Checkpoint/plain objective bitwise matches: **{summary['checkpoint_loss_bitwise_matches']}/"
            f"{summary['checkpoint_pairs']}**; complete-gradient bitwise matches: "
            f"**{summary['checkpoint_gradient_bitwise_matches']}/{summary['checkpoint_pairs']}**.",
            "",
            "## 4. Figures",
            "",
            "No field figure is included. This is a scalar allocator-accounting audit; "
            "the grouped table and raw per-case JSON fully represent the evidence, and "
            "a flow-field cloud plot would not test the saved-byte claim.",
            "",
            "## 5. Notes and limitations",
            "",
            "The measurement is small-grid CPU allocator accounting, not resident memory "
            "or accelerator memory. The constants are conservative for the current "
            "implementation and must be re-profiled after kernel or autograd changes. "
            "The audit does not establish SUBOFF resistance accuracy or engineering "
            "acceptance, and it does not replace professional review or approval.",
            "",
            "## 6. Error judgment",
            "",
            "| quantity | reference | result | <3%? |",
            "|---|---|---|---|",
            f"| saved-byte model | autograd hooks | upper bound {summary['new_model_covers']}/{summary['cases']} | not a percent-error claim |",
            f"| checkpoint objective | plain AD | bitwise {summary['checkpoint_loss_bitwise_matches']}/{summary['checkpoint_pairs']} | yes, 0% |",
            f"| checkpoint gradient | plain AD | bitwise {summary['checkpoint_gradient_bitwise_matches']}/{summary['checkpoint_pairs']} | yes, 0% |",
            "",
            "There is no experimental resistance reference in this task, so no physical "
            "error percentage is claimed. The result supports only the implementation "
            "memory-budget correction and remains pending independent verification.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme-adapp-1230-0932-93_saved_bytes.py "
            "--output-dir docs/theme-adapp-1230-0932-93",
            "PYTHONPATH=src python3 benchmarks/theme-adapp-1230-0932-93_saved_bytes.py "
            "--output-dir docs/theme-adapp-1230-0932-93 --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=REPO / "docs" / "theme-adapp-1230-0932-93"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        payload = json.loads((args.output_dir / "results.json").read_text(encoding="utf-8"))
        verdict = verify(payload)
        verdict.update(compare_reproduction(payload, collect()))
        print(json.dumps(verdict, sort_keys=True))
        return 0
    payload = collect()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(
        render_markdown(payload), encoding="utf-8"
    )
    print(json.dumps(verify(payload), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
