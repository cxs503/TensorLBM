#!/usr/bin/env python3
"""Three-scope benchmark for cached differentiable streaming tables.

The scopes are the eager soft-solid step, the GEMM soft-solid step with the
historical per-call slice-table construction, and the production GEMM step with
bounded forward/inverse table caches.  All scopes use the same FP64 state,
geometry, loss and process.  The legacy scope only patches module-local table
helpers for the duration of its measurement; it does not copy or modify the
numerical step.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tensorlbm.gemm_step as gemm_step
from tensorlbm._lattice3d_primitives import (
    _StreamPermute,
    _inverse,
    stream_shift_pieces,
)
from tensorlbm.autograd_path import differentiable_step
from tensorlbm.soft_geometry import SoftGeometry

SCHEMA = "stream-vjp-table-cache/v1"
SCOPES = ("eager_reference", "legacy_gemm", "cached_gemm")
MIN_REDUCTION = 0.03
MAX_FD_REL = 1e-6
TAU = 0.8


def _legacy_stream_permute(f: torch.Tensor, shifts) -> torch.Tensor:
    tables = stream_shift_pieces(tuple(f.shape[1:]), tuple(tuple(s) for s in shifts))
    return _StreamPermute.apply(f, tables, _inverse(tables))


def _legacy_stream_shift_pieces_cached(shape, shifts):
    return stream_shift_pieces(shape, shifts)


@contextlib.contextmanager
def _legacy_gemm_tables():
    original_tables = gemm_step.stream_shift_pieces_cached
    original_stream = gemm_step.stream_permute
    gemm_step.stream_shift_pieces_cached = _legacy_stream_shift_pieces_cached
    gemm_step.stream_permute = _legacy_stream_permute
    try:
        yield
    finally:
        gemm_step.stream_shift_pieces_cached = original_tables
        gemm_step.stream_permute = original_stream


def _case(n: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    f = torch.rand((19, n, n, n), generator=generator, dtype=torch.float64) + 1.0
    center = (n - 1) / 2.0
    geometry = SoftGeometry(
        kind="sphere",
        center=(center, center, center),
        size=(max(0.75, n / 4.0),),
        epsilon=0.5,
    )
    weight = geometry.fluid_weight(n, n, n, dtype=torch.float64, device="cpu").detach()
    return f, geometry, weight


def _forward_backward(f: torch.Tensor, geometry, weight: torch.Tensor, scope: str):
    x = f.clone().requires_grad_(True)
    if scope == "eager_reference":
        f_new, probe = differentiable_step(
            x, TAU, soft=geometry, return_probe=True
        )
    elif scope in ("legacy_gemm", "cached_gemm"):
        f_new, probe = gemm_step.differentiable_step_gemm(
            x, TAU, weight=weight, return_probe=True
        )
    else:
        raise ValueError(f"unknown scope {scope!r}")
    loss = (f_new * probe).sum()
    (gradient,) = torch.autograd.grad(loss, x)
    return f_new, probe, gradient, loss


def _loss_only(f: torch.Tensor, geometry, weight: torch.Tensor) -> float:
    with torch.no_grad():
        f_new, probe = gemm_step.differentiable_step_gemm(
            f, TAU, weight=weight, return_probe=True
        )
        return float((f_new * probe).sum())


def _summary(samples: list[float]) -> dict:
    return {
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
        "samples_us": samples,
    }


def _measure_case(n: int, seed: int, iterations: int, repeats: int) -> dict:
    f, geometry, weight = _case(n, seed)
    for scope in SCOPES:
        for _ in range(5):
            with _legacy_gemm_tables() if scope == "legacy_gemm" else contextlib.nullcontext():
                _forward_backward(f, geometry, weight, scope)

    samples = {scope: [] for scope in SCOPES}
    for repeat in range(repeats):
        offset = repeat % len(SCOPES)
        order = SCOPES[offset:] + SCOPES[:offset]
        for scope in order:
            with _legacy_gemm_tables() if scope == "legacy_gemm" else contextlib.nullcontext():
                start = time.perf_counter()
                for _ in range(iterations):
                    _forward_backward(f, geometry, weight, scope)
                samples[scope].append((time.perf_counter() - start) * 1e6 / iterations)

    with _legacy_gemm_tables():
        legacy = _forward_backward(f, geometry, weight, "legacy_gemm")
    cached = _forward_backward(f, geometry, weight, "cached_gemm")
    eager = _forward_backward(f, geometry, weight, "eager_reference")

    def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).abs().max())

    parity = {
        "forward_bitwise": torch.equal(legacy[0], cached[0]),
        "probe_bitwise": torch.equal(legacy[1], cached[1]),
        "gradient_bitwise": torch.equal(legacy[2], cached[2]),
        "loss_bitwise": legacy[3].item() == cached[3].item(),
        "forward_max_abs_diff": max_abs(legacy[0], cached[0]),
        "probe_max_abs_diff": max_abs(legacy[1], cached[1]),
        "gradient_max_abs_diff": max_abs(legacy[2], cached[2]),
        "eager_forward_max_abs_diff": max_abs(eager[0], cached[0]),
        "eager_gradient_max_abs_diff": max_abs(eager[2], cached[2]),
    }

    x = f.clone().requires_grad_(True)
    f_new, probe = gemm_step.differentiable_step_gemm(
        x, TAU, weight=weight, return_probe=True
    )
    (gradient,) = torch.autograd.grad((f_new * probe).sum(), x)
    generator = torch.Generator().manual_seed(seed + 10000)
    direction = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    ad = float((gradient * direction).sum())
    h = 1e-6
    fd = (_loss_only(f + h * direction, geometry, weight) - _loss_only(f - h * direction, geometry, weight)) / (2.0 * h)
    fd_rel = abs(ad - fd) / max(abs(ad), abs(fd), 1e-30)

    scopes = {scope: _summary(samples[scope]) for scope in SCOPES}
    legacy_us = scopes["legacy_gemm"]["median_us"]
    cached_us = scopes["cached_gemm"]["median_us"]
    reduction = 1.0 - cached_us / legacy_us
    parity_pass = all(
        parity[key]
        for key in (
            "forward_bitwise",
            "probe_bitwise",
            "gradient_bitwise",
            "loss_bitwise",
        )
    )
    return {
        "shape": [n, n, n],
        "seed": seed,
        "scopes": scopes,
        "parity": parity,
        "finite_difference": {
            "step": h,
            "ad_directional": ad,
            "fd_directional": fd,
            "relative_error": fd_rel,
        },
        "gate": {
            "legacy_median_us": legacy_us,
            "cached_median_us": cached_us,
            "observed_reduction": reduction,
            "required_reduction": MIN_REDUCTION,
            "parity_pass": parity_pass,
            "fd_pass": fd_rel <= MAX_FD_REL,
            "pass": parity_pass and fd_rel <= MAX_FD_REL and reduction >= MIN_REDUCTION,
        },
    }


def run_benchmark(iterations: int, repeats: int) -> dict:
    rows = [_measure_case(n, 2035 + n, iterations, repeats) for n in (6, 8)]
    return {
        "schema": SCHEMA,
        "config": {
            "dtype": "float64",
            "device": "cpu",
            "tau": TAU,
            "iterations_per_repeat": iterations,
            "repeats": repeats,
            "warmup_per_scope": 5,
            "measurement_order": "rotating deterministic scope order",
            "min_reduction": MIN_REDUCTION,
            "max_fd_relative_error": MAX_FD_REL,
        },
        "environment": {
            "torch_version": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "rows": rows,
        "summary": {
            "cases": len(rows),
            "passed": sum(row["gate"]["pass"] for row in rows),
            "failed": sum(not row["gate"]["pass"] for row in rows),
            "min_observed_reduction": min(row["gate"]["observed_reduction"] for row in rows),
            "max_fd_relative_error": max(
                row["finite_difference"]["relative_error"] for row in rows
            ),
            "all_pass": all(row["gate"]["pass"] for row in rows),
        },
    }


def verify_payload(payload: dict) -> dict:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    config = payload["config"]
    if config["min_reduction"] != MIN_REDUCTION:
        raise ValueError("unexpected reduction threshold")
    if config["max_fd_relative_error"] != MAX_FD_REL:
        raise ValueError("unexpected finite-difference threshold")
    rows = payload["rows"]
    if [row["shape"] for row in rows] != [[6, 6, 6], [8, 8, 8]]:
        raise ValueError("unexpected case coverage")
    for row in rows:
        gate = row["gate"]
        recomputed = (
            gate["parity_pass"]
            and gate["fd_pass"]
            and gate["observed_reduction"] >= MIN_REDUCTION
        )
        if gate["pass"] is not recomputed:
            raise ValueError("row gate mismatch")
        if row["finite_difference"]["relative_error"] > MAX_FD_REL:
            raise ValueError("finite-difference gate mismatch")
    summary = payload["summary"]
    if summary["cases"] != len(rows) or summary["passed"] != sum(
        row["gate"]["pass"] for row in rows
    ):
        raise ValueError("summary mismatch")
    if summary["all_pass"] is not all(row["gate"]["pass"] for row in rows):
        raise ValueError("summary verdict mismatch")
    return summary


def render_markdown(payload: dict) -> str:
    summary = verify_payload(payload)
    lines = [
        "# Differentiable streaming table-cache benchmark",
        "",
        "## 1. Case",
        "",
        "FP64 D3Q19 soft-solid periodic steps use a fixed sphere weight, `tau=0.8`, "
        "and the scalar loss `sum(f_new * probe)`. The `6^3` and `8^3` grids are "
        "microbenchmarks of Python/autograd overhead, not physical-flow validation.",
        "",
        "## 2. Method",
        "",
        "Three scopes run in one process with rotating deterministic order: the eager "
        "soft-solid step, the GEMM step with historical per-call forward/inverse "
        "slice-table construction, and the production GEMM step with bounded table "
        "caches. Each sample is the mean wall time per forward-plus-backward call. "
        "Cached and legacy outputs and gradients must be bitwise equal; a random "
        "directional derivative is checked against a central difference.",
        "",
        "## 3. Results",
        "",
        f"Cases: {summary['cases']}; passed: {summary['passed']}; failed: {summary['failed']}.",
        "",
        "| grid | eager median (us) | legacy GEMM median (us) | cached GEMM median (us) | reduction | FD relative error | verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        n = row["shape"][0]
        gate = row["gate"]
        lines.append(
            f"| {n}^3 | {row['scopes']['eager_reference']['median_us']:.3f} | "
            f"{gate['legacy_median_us']:.3f} | {gate['cached_median_us']:.3f} | "
            f"{100.0 * gate['observed_reduction']:.3f}% | "
            f"{row['finite_difference']['relative_error']:.3e} | "
            f"{'PASS' if gate['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No field cloud is applicable: this is a backend microbenchmark. The table "
            "above is the primary comparison figure; raw per-repeat samples are in "
            "`results.json`.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The cache stores only Python slice metadata and is bounded to 128 entries.",
            "- The legacy scope patches table helpers, not numerical operators, so the "
            "comparison isolates metadata construction and reuse.",
            "- Both scopes share the direct slice-assignment copy loop; the A/B result "
            "is therefore attributable to table caching rather than a copy-kernel change.",
            "- Timings are specific to the recorded process, thread count and grid; they "
            "do not establish production-scale speedup or physical accuracy.",
            "- Independent review is pending.",
            "",
            "## 6. Error judgment",
            "",
            f"Minimum observed reduction: {100.0 * summary['min_observed_reduction']:.3f}% "
            f"(required {100.0 * MIN_REDUCTION:.3f}%).",
            f"Maximum AD/FD directional relative error: {summary['max_fd_relative_error']:.3e} "
            f"(required <= {MAX_FD_REL:.3e}).",
            "A physical-error `<3%` statement is not applicable because no experimental "
            "or analytical physical reference is used.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        print(json.dumps(verify_payload(payload), sort_keys=True))
        return 0 if payload["summary"]["all_pass"] else 1
    if args.out is None or args.iterations < 1 or args.repeats < 1:
        parser.error("--out is required and iteration/repeat counts must be positive")
    torch.set_num_threads(1)
    payload = run_benchmark(args.iterations, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "summary": payload["summary"],
                "reductions": [row["gate"]["observed_reduction"] for row in payload["rows"]],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
