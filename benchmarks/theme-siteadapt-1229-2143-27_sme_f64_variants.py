"""Incremental cache-blocking and affinity variants for the FP64 GEMM benchmark.

The baseline benchmark in :mod:`sme_f64_gemm_benchmark` measures whole-matrix
routes.  This module adds a blocked composition wrapper without changing that
file.  A block route is checked against a whole-matrix ``torch.mm`` reference
before any timing is reported.  The default leaf is the portable small-K/torch
path; ``--leaf sme`` requires the SME leaf to handle every block and fails
closed when it does not.

Only numerical equivalence and harness behaviour are asserted.  Timings are
descriptive microbenchmark samples, not a cross-node performance claim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import torch

from tensorlbm.kernels import small_k_gemm as smallk
from tensorlbm.kernels import sme_f64_gemm as sme

SCHEMA_VERSION = 1
FP64_TOLERANCE = 1e-12
SMOKE_SHAPES = ((19, 19, 257), (27, 19, 257), (64, 64, 64))
BLOCK_CONFIGS = ((8, 8, 32), (16, 16, 64), (32, 32, 128))
Leaf = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _validate_matrices(
    left: torch.Tensor, right: torch.Tensor, out: torch.Tensor
) -> tuple[int, int, int]:
    for name, value in (("left", left), ("right", right), ("out", out)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.dtype != torch.float64:
            raise TypeError(f"{name} must have dtype torch.float64")
        if value.device.type != "cpu":
            raise ValueError(f"{name} must be on the CPU")
        if value.layout != torch.strided:
            raise ValueError(f"{name} must have a strided layout")
        if value.ndim != 2:
            raise ValueError(f"{name} must be two-dimensional")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    rows, inner = left.shape
    right_inner, columns = right.shape
    if inner != right_inner:
        raise ValueError("left and inner dimensions are incompatible")
    if rows < 1 or inner < 1 or columns < 1:
        raise ValueError("matrix dimensions must be non-zero")
    if tuple(out.shape) != (rows, columns):
        raise ValueError("out shape must equal (left rows, right columns)")
    return rows, inner, columns


def _torch_leaf(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> None:
    torch.mm(left, right, out=out)


def _portable_leaf(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> None:
    if not smallk.small_k_mm_out(left, right, out):
        torch.mm(left, right, out=out)


def _sme_leaf(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> None:
    left = left.contiguous()
    right = right.contiguous()
    if out.is_contiguous():
        accepted = sme.try_sme_f64_mm_out(left, right, out)
    else:
        temporary = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        accepted = sme.try_sme_f64_mm_out(left, right, temporary)
        if accepted:
            out.copy_(temporary)
    if not accepted:
        raise RuntimeError(sme.last_error() or "SME leaf rejected a block")


def blocked_mm_out(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    block_m: int,
    block_k: int,
    block_n: int,
    *,
    leaf: Leaf = _portable_leaf,
) -> None:
    """Compute ``left @ right`` into ``out`` using cache-sized blocks.

    The first inner block writes its destination directly.  Later inner blocks
    accumulate into it, so the summation order can differ from a whole-matrix
    GEMM.  Callers must therefore apply an explicit numerical tolerance.
    """

    rows, inner, columns = _validate_matrices(left, right, out)
    block_m = _positive_int(block_m, "block_m")
    block_k = _positive_int(block_k, "block_k")
    block_n = _positive_int(block_n, "block_n")
    if not callable(leaf):
        raise TypeError("leaf must be callable")

    for row0 in range(0, rows, block_m):
        row1 = min(row0 + block_m, rows)
        for inner0 in range(0, inner, block_k):
            inner1 = min(inner0 + block_k, inner)
            for column0 in range(0, columns, block_n):
                column1 = min(column0 + block_n, columns)
                destination = out[row0:row1, column0:column1]
                left_block = left[row0:row1, inner0:inner1]
                right_block = right[inner0:inner1, column0:column1]
                if inner0 == 0:
                    leaf(left_block, right_block, destination)
                else:
                    temporary = torch.empty_like(destination)
                    leaf(left_block, right_block, temporary)
                    destination.add_(temporary)
    if not bool(torch.isfinite(out).all().item()):
        raise FloatingPointError("blocked GEMM produced non-finite output")


def relative_max_error(got: torch.Tensor, reference: torch.Tensor) -> float:
    if got.shape != reference.shape:
        raise ValueError("got and reference shapes must match")
    scale = float(reference.abs().max().item())
    return float((got - reference).abs().max().item()) / max(scale, 1e-300)


def _normalise_cpus(cpus: Iterable[int]) -> frozenset[int]:
    if isinstance(cpus, (str, bytes)):
        raise TypeError("cpus must be an iterable of integers")
    try:
        values = list(cpus)
    except TypeError as exc:
        raise TypeError("cpus must be an iterable of integers") from exc
    if not values:
        raise ValueError("cpus must not be empty")
    normalised: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("each CPU must be an integer")
        if value < 0:
            raise ValueError("CPU indices must be non-negative")
        normalised.append(value)
    if len(set(normalised)) != len(normalised):
        raise ValueError("cpus must not contain duplicates")
    return frozenset(normalised)


def _thread_ids() -> list[int] | None:
    try:
        return sorted(
            int(entry.name) for entry in Path("/proc/self/task").iterdir() if entry.name.isdigit()
        )
    except OSError:
        return None


@contextmanager
def affinity_context(cpus: Iterable[int]) -> Iterator[dict[str, Any]]:
    """Temporarily bind all current threads to ``cpus`` and restore them.

    On Linux, enumerating ``/proc/self/task`` makes the binding apply to worker
    threads created by a numerical runtime as well as the calling thread.  On
    platforms without that procfs view, the calling thread is bound and the
    record states the narrower scope.
    """

    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise NotImplementedError("CPU affinity is unavailable on this platform")
    requested = _normalise_cpus(cpus)
    before_main = frozenset(os.sched_getaffinity(0))
    if not requested.issubset(before_main):
        raise ValueError("requested CPUs must be a subset of the current affinity")
    thread_ids = _thread_ids() or [0]
    original: dict[int, frozenset[int]] = {}
    try:
        for thread_id in thread_ids:
            mask = frozenset(os.sched_getaffinity(thread_id))
            if not requested.issubset(mask):
                raise ValueError("requested CPUs must be a subset of every thread affinity")
            original[thread_id] = mask
            os.sched_setaffinity(thread_id, requested)
        active_masks = [frozenset(os.sched_getaffinity(tid)) for tid in original]
        record = {
            "requested_cpu_count": len(requested),
            "before_cpu_count": len(before_main),
            "active_cpu_count": len(active_masks[0]),
            "bound_thread_count": len(original),
            "scope": "all_threads" if _thread_ids() is not None else "calling_thread",
        }
        try:
            yield record
        finally:
            current_ids = _thread_ids() or list(original)
            for thread_id in current_ids:
                mask = original.get(thread_id, before_main)
                try:
                    os.sched_setaffinity(thread_id, mask)
                except ProcessLookupError:
                    pass
            restored = True
            for thread_id in current_ids:
                try:
                    if frozenset(os.sched_getaffinity(thread_id)) != original.get(
                        thread_id, before_main
                    ):
                        restored = False
                except ProcessLookupError:
                    pass
            record["restored"] = restored
    except Exception:
        for thread_id, mask in original.items():
            try:
                os.sched_setaffinity(thread_id, mask)
            except ProcessLookupError:
                pass
        raise


def _measure(
    function: Callable[[], None],
    repeats: int,
    warmup: int,
    *,
    out: torch.Tensor | None = None,
    reference: torch.Tensor | None = None,
    tolerance: float | None = None,
    route: str = "route",
) -> dict[str, Any]:
    """Time a route and witness every output write outside the timed region.

    Poisoning the output before each call makes a route that stops writing
    observable even when the buffer still contains a stale correct result.
    """

    repeats = _positive_int(repeats, "repeats")
    warmup = _positive_int(warmup, "warmup")
    witness = out is not None
    if witness != (reference is not None) or witness != (tolerance is not None):
        raise ValueError("out, reference, and tolerance must be supplied together")
    if tolerance is not None and (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(float(tolerance))
        or tolerance < 0.0
    ):
        raise ValueError("tolerance must be a finite non-negative number")

    def check_output(phase: str) -> None:
        if not witness:
            return
        assert out is not None and reference is not None and tolerance is not None
        if not bool(torch.isfinite(out).all().item()):
            raise AssertionError(f"{route} produced non-finite output during {phase}")
        error = relative_max_error(out, reference)
        if error > tolerance:
            raise AssertionError(
                f"{route} output parity failed during {phase}: {error} > {tolerance}"
            )

    for _ in range(warmup):
        if witness:
            assert out is not None
            out.fill_(float("nan"))
        if function() is False:
            raise AssertionError(f"{route} became unavailable during warmup")
        check_output("warmup")
    samples: list[float] = []
    for _ in range(repeats):
        if witness:
            assert out is not None
            out.fill_(float("nan"))
        started = time.perf_counter()
        available = function()
        samples.append(time.perf_counter() - started)
        if available is False:
            raise AssertionError(f"{route} became unavailable during timing")
        check_output("timing")
    return {
        "median_s": statistics.median(samples),
        "min_s": min(samples),
        "max_s": max(samples),
        "samples_s": samples,
    }


def _affinity_sets() -> tuple[frozenset[int], ...]:
    current = sorted(os.sched_getaffinity(0))
    if not current:
        raise RuntimeError("current CPU affinity is empty")
    one = frozenset(current[:1])
    two = frozenset(current[: min(2, len(current))])
    return tuple(dict.fromkeys((one, two)))


def run_smoke(
    repeats: int = 3,
    warmup: int = 1,
    threads: int = 1,
    leaf_name: str = "portable",
) -> dict[str, Any]:
    """Run the nine predeclared shape/block cases on the selected leaf."""

    repeats = _positive_int(repeats, "repeats")
    warmup = _positive_int(warmup, "warmup")
    threads = _positive_int(threads, "threads")
    if leaf_name not in {"portable", "sme"}:
        raise ValueError("leaf_name must be 'portable' or 'sme'")
    leaf = _portable_leaf if leaf_name == "portable" else _sme_leaf
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    # Materialize the intra-op worker pool before affinity is changed so the
    # all-thread binding variant includes runtime workers, not only the caller.
    torch.mm(
        torch.ones(2, 2, dtype=torch.float64),
        torch.ones(2, 2, dtype=torch.float64),
    )
    rows: list[dict[str, Any]] = []
    try:
        affinity_sets = _affinity_sets()
        for shape_index, (rows_count, inner, columns) in enumerate(SMOKE_SHAPES):
            torch.manual_seed(1000 * rows_count + 31 * inner + columns)
            left = torch.randn(rows_count, inner, dtype=torch.float64)
            right = torch.randn(inner, columns, dtype=torch.float64)
            out = torch.empty(rows_count, columns, dtype=torch.float64)
            reference = torch.mm(left, right)
            for block_index, blocks in enumerate(BLOCK_CONFIGS):
                cpus = affinity_sets[(shape_index + block_index) % len(affinity_sets)]
                with affinity_context(cpus) as affinity:
                    blocked_mm_out(left, right, out, *blocks, leaf=leaf)
                    error = relative_max_error(out, reference)
                    timing = _measure(
                        lambda: blocked_mm_out(left, right, out, *blocks, leaf=leaf),
                        repeats,
                        warmup,
                        out=out,
                        reference=reference,
                        tolerance=FP64_TOLERANCE,
                        route=f"{(rows_count, inner, columns)}/{blocks}/{leaf_name}",
                    )
                rows.append(
                    {
                        "shape": [rows_count, inner, columns],
                        "block": list(blocks),
                        "leaf": leaf_name,
                        "threads": threads,
                        "affinity_cpu_count": affinity["active_cpu_count"],
                        "affinity_thread_count": affinity["bound_thread_count"],
                        "affinity_restored": affinity["restored"],
                        "relative_max_error": error,
                        "tolerance": FP64_TOLERANCE,
                        "within_tolerance": error <= FP64_TOLERANCE,
                        **timing,
                    }
                )
    finally:
        torch.set_num_threads(previous_threads)

    all_finite = all(
        math.isfinite(float(value))
        for row in rows
        for value in (row["median_s"], row["min_s"], row["max_s"], *row["samples_s"])
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": "sme_f64_blocked_affinity_smoke",
        "leaf": leaf_name,
        "tolerance": FP64_TOLERANCE,
        "repeats": repeats,
        "warmup": warmup,
        "row_count": len(rows),
        "rows": rows,
        "summary": {
            "all_within_tolerance": all(row["within_tolerance"] for row in rows),
            "max_relative_max_error": max(row["relative_max_error"] for row in rows),
            "all_finite_timings": all_finite,
            "all_affinity_restored": all(row["affinity_restored"] for row in rows),
        },
    }
    validate_report(report)
    return report


def validate_report(report: dict[str, Any]) -> None:
    """Validate the smoke report and recompute every summary field."""

    if not isinstance(report, dict):
        raise TypeError("report must be an object")
    required = {
        "schema_version",
        "kind",
        "leaf",
        "tolerance",
        "repeats",
        "warmup",
        "row_count",
        "rows",
        "summary",
    }
    if set(report) != required:
        raise ValueError("report top-level fields do not match the schema")
    if report["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    if report["kind"] != "sme_f64_blocked_affinity_smoke":
        raise ValueError("unexpected report kind")
    if report["leaf"] not in {"portable", "sme"}:
        raise ValueError("unexpected leaf")
    if report["tolerance"] != FP64_TOLERANCE:
        raise ValueError("unexpected tolerance")
    for key in ("repeats", "warmup"):
        if isinstance(report[key], bool) or not isinstance(report[key], int) or report[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    rows = report["rows"]
    if not isinstance(rows, list) or len(rows) != 9 or report["row_count"] != len(rows):
        raise ValueError("exactly nine rows are required")
    expected_rows = {
        (tuple(shape), tuple(block)) for shape in SMOKE_SHAPES for block in BLOCK_CONFIGS
    }
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("each row must be an object")
        row_keys = {
            "shape",
            "block",
            "leaf",
            "threads",
            "affinity_cpu_count",
            "affinity_thread_count",
            "affinity_restored",
            "relative_max_error",
            "tolerance",
            "within_tolerance",
            "median_s",
            "min_s",
            "max_s",
            "samples_s",
        }
        if set(row) != row_keys:
            raise ValueError("row fields do not match the schema")
        shape = tuple(row["shape"])
        block = tuple(row["block"])
        if (shape, block) not in expected_rows or (shape, block) in seen:
            raise ValueError("unexpected or duplicate shape/block row")
        seen.add((shape, block))
        if row["leaf"] != report["leaf"]:
            raise ValueError("row leaf does not match the report leaf")
        if (
            isinstance(row["threads"], bool)
            or not isinstance(row["threads"], int)
            or row["threads"] < 1
        ):
            raise ValueError("threads must be a positive integer")
        if (
            isinstance(row["affinity_thread_count"], bool)
            or not isinstance(row["affinity_thread_count"], int)
            or row["affinity_thread_count"] < 1
        ):
            raise ValueError("affinity_thread_count must be a positive integer")
        if row["affinity_restored"] is not True:
            raise ValueError("affinity was not restored")
        if (
            isinstance(row["affinity_cpu_count"], bool)
            or not isinstance(row["affinity_cpu_count"], int)
            or row["affinity_cpu_count"] < 1
        ):
            raise ValueError("affinity_cpu_count must be a positive integer")
        error = float(row["relative_max_error"])
        if not math.isfinite(error) or error < 0.0 or error > FP64_TOLERANCE:
            raise ValueError("relative_max_error is outside the declared bound")
        if row["tolerance"] != FP64_TOLERANCE or row["within_tolerance"] is not True:
            raise ValueError("row tolerance fields are inconsistent")
        samples = row["samples_s"]
        if not isinstance(samples, list) or len(samples) != report["repeats"]:
            raise ValueError("samples_s length must equal repeats")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in samples):
            raise ValueError("timing samples must be numbers")
        if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in samples):
            raise ValueError("timing samples must be finite and positive")
        if row["min_s"] != min(samples) or row["max_s"] != max(samples):
            raise ValueError("timing extrema do not match samples")
        if row["median_s"] != statistics.median(samples):
            raise ValueError("timing median does not match samples")
    if seen != expected_rows:
        raise ValueError("shape/block coverage is incomplete")
    summary = {
        "all_within_tolerance": all(row["within_tolerance"] for row in rows),
        "max_relative_max_error": max(row["relative_max_error"] for row in rows),
        "all_finite_timings": all(
            math.isfinite(float(value))
            for row in rows
            for value in (row["median_s"], row["min_s"], row["max_s"], *row["samples_s"])
        ),
        "all_affinity_restored": all(row["affinity_restored"] for row in rows),
    }
    if report["summary"] != summary:
        raise ValueError("summary does not match recomputed row values")


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact evidence table directly from a validated report."""

    validate_report(report)
    lines = [
        "# Blocked FP64 GEMM and affinity smoke evidence",
        "",
        f"- Rows: {report['row_count']}",
        f"- Maximum relative error: {report['summary']['max_relative_max_error']:.3e}",
        f"- Leaf: {report['leaf']}",
        f"- Tolerance: {report['tolerance']:.1e}",
        f"- All affinity masks restored: {report['summary']['all_affinity_restored']}",
        "",
        "| Shape | Block | Leaf | Affinity CPUs | Bound threads | Relative max error | Median (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        shape = "x".join(str(value) for value in row["shape"])
        block = "x".join(str(value) for value in row["block"])
        lines.append(
            f"| {shape} | {block} | {row['leaf']} | {row['affinity_cpu_count']} | "
            f"{row['affinity_thread_count']} | {row['relative_max_error']:.3e} | "
            f"{row['median_s']:.6e} |"
        )
    lines.extend(
        [
            "",
            "Timings are descriptive single-process microbenchmark samples. No cross-node",
            "performance claim is made, and no remote job was required for this smoke.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--leaf", choices=("portable", "sme"), default="portable")
    args = parser.parse_args(argv)
    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"ok": True, "row_count": report["row_count"]}))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    report = run_smoke(args.repeats, args.warmup, args.threads, args.leaf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "row_count": report["row_count"],
                "max_relative_max_error": report["summary"]["max_relative_max_error"],
                "output": str(args.output),
            },
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
