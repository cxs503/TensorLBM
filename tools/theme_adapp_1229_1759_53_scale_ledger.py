#!/usr/bin/env python3
"""Build a reproducible L=120 sharded-AD scale ledger from archived readings.

The ledger has two parts.  First, it extracts every valid L=120 record from the
archived sharded-run JSON files and recomputes per-rank cells, AD step time,
throughput, RSS, and scaling against the four-rank control.  Second, it runs a
small periodic D3Q19 calibration of the exact FP64 VJP and the split-BF16/FP64
VJP reference.  The calibration supplies a backward-time ratio and a saved-tensor
bytes model used for explicitly labelled extrapolations.

This is a scale-selection tool, not a hardware performance claim.  The BF16 path
is the repository's deterministic host reference.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch

SCHEMA = "tensorlbm.adapp-l120-scale-ledger/v1"
TASK_KEY = "theme_adapp_1229_1759_53"
BF16_TOOL = Path("tools/theme_adapp_1229_1559_63_bf16_vjp.py")
L120_SOURCES = tuple(
    f"docs/evidence/ad_shard1/runs_p1{suffix}.json" for suffix in ("p", "q", "r", "s", "t", "u")
)
GIB = float(2**30)
GRADIENT_LIMIT = 1.0e-3


class SavedBytes:
    """Count bytes of tensors saved for backward inside a context."""

    def __enter__(self) -> "SavedBytes":
        self.n = 0
        self._cm = torch.autograd.graph.saved_tensors_hooks(self._pack, lambda tensor: tensor)
        self._cm.__enter__()
        return self

    def _pack(self, tensor: torch.Tensor) -> torch.Tensor:
        self.n += int(tensor.numel()) * int(tensor.element_size())
        return tensor

    def __exit__(self, *args: Any) -> Any:
        return self._cm.__exit__(*args)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rel(actual: float, expected: float) -> float:
    if actual == expected:
        return 0.0
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _load_bf16_reference(repo_root: Path) -> Any:
    path = repo_root / BF16_TOOL
    spec = importlib.util.spec_from_file_location("theme_adapp_1229_1559_63_bf16_vjp", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load BF16 reference from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record_metrics(raw: dict[str, Any], source: str, index: int) -> dict[str, Any]:
    steps = int(raw["steps"])
    world = int(raw["world_size"])
    grid = [int(value) for value in raw["grid"]]
    total_cells = math.prod(grid)
    if total_cells % world:
        raise ValueError(f"{source}#/{index}: grid is not divisible by world size")
    ad_fwd_s = float(raw["ad_fwd_s"])
    ad_bwd_s = float(raw["ad_bwd_s"])
    ad_s = float(raw["ad_s"])
    if steps <= 0 or ad_s <= 0.0:
        raise ValueError(f"{source}#/{index}: non-positive AD timing")
    peak_rss_mb = float(raw["peak_rss_mb_max"])
    return {
        "source": source,
        "json_pointer": f"/{index}",
        "source_pointer": f"{source}#/{index}",
        "tag": str(raw["tag"]),
        "L": float(raw["L"]),
        "form": str(raw["form"]),
        "steps": steps,
        "world_size": world,
        "threads": int(raw["threads"]),
        "dtype": str(raw["dtype"]),
        "sdf_dtype": str(raw["sdf_dtype"]),
        "checkpoint": bool(raw["checkpoint"]),
        "grid": grid,
        "total_cells": total_cells,
        "cells_per_rank": total_cells // world,
        "ad_fwd_s": ad_fwd_s,
        "ad_bwd_s": ad_bwd_s,
        "ad_s": ad_s,
        "ad_fwd_step_s": ad_fwd_s / steps,
        "ad_bwd_step_s": ad_bwd_s / steps,
        "ad_step_s": ad_s / steps,
        "peak_rss_mb_max": peak_rss_mb,
        "per_rank_rss_gib": peak_rss_mb / 1024.0,
        "aggregate_rss_gib": peak_rss_mb * world / 1024.0,
        "throughput_mlups": total_cells / ad_s * steps / 1.0e6,
        "halo_fraction": float(raw.get("halo_fraction", 0.0)),
    }


def extract_l120_records(repo_root: Path, sources: tuple[str, ...] = L120_SOURCES) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in sources:
        payload = json.loads((repo_root / source).read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"{source}: expected a JSON list")
        for index, raw in enumerate(payload):
            if not isinstance(raw, dict) or float(raw.get("L", 0.0)) != 120.0:
                continue
            if raw.get("error") is not None:
                continue
            records.append(_record_metrics(raw, source, index))
    return records


def _group_key(record: dict[str, Any]) -> str:
    return (
        f"{record['form']}|W{record['steps']}|r{record['world_size']}"
        f"|t{record['threads']}|sdf{record['sdf_dtype']}"
    )


def group_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        buckets.setdefault(_group_key(record), []).append(record)
    groups: list[dict[str, Any]] = []
    for key in sorted(buckets):
        rows = buckets[key]
        first = rows[0]
        group = {
            "key": key,
            "form": first["form"],
            "steps": first["steps"],
            "world_size": first["world_size"],
            "threads": first["threads"],
            "sdf_dtype": first["sdf_dtype"],
            "checkpoint": first["checkpoint"],
            "runs": len(rows),
            "tags": sorted({row["tag"] for row in rows}),
            "source_pointers": [row["source_pointer"] for row in rows],
            "grid": first["grid"],
            "total_cells": first["total_cells"],
            "cells_per_rank": first["cells_per_rank"],
            "ad_fwd_step_s_median": statistics.median(row["ad_fwd_step_s"] for row in rows),
            "ad_bwd_step_s_median": statistics.median(row["ad_bwd_step_s"] for row in rows),
            "ad_step_s_median": statistics.median(row["ad_step_s"] for row in rows),
            "per_rank_rss_gib_median": statistics.median(row["per_rank_rss_gib"] for row in rows),
            "aggregate_rss_gib_median": statistics.median(row["aggregate_rss_gib"] for row in rows),
            "throughput_mlups_median": statistics.median(row["throughput_mlups"] for row in rows),
            "halo_fraction_median": statistics.median(row["halo_fraction"] for row in rows),
        }
        groups.append(group)
    baseline = {
        (group["form"], group["steps"], group["threads"], group["sdf_dtype"]): group
        for group in groups
        if group["world_size"] == 4
    }
    for group in groups:
        control = baseline.get((group["form"], group["steps"], group["threads"], group["sdf_dtype"]))
        if control is None or group["world_size"] < 4:
            group["speedup_vs_world4"] = None
            group["scaling_efficiency_vs_world4"] = None
        else:
            speedup = control["ad_step_s_median"] / group["ad_step_s_median"]
            group["speedup_vs_world4"] = speedup
            group["scaling_efficiency_vs_world4"] = speedup / (group["world_size"] / 4.0)
    return groups


def _run_once(
    reference: Any,
    shape: tuple[int, int, int],
    steps: int,
    backend: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor],
    *,
    backward_precision: str,
    measure_saved: bool,
) -> dict[str, Any]:
    from tensorlbm.gemm_step import differentiable_step_gemm

    f0 = reference._initial_state(shape, 7123).detach().requires_grad_(True)
    generator = torch.Generator().manual_seed(90421)
    probe = torch.randn(f0.shape, generator=generator, dtype=torch.float64)
    saved = SavedBytes() if measure_saved else None
    if saved is not None:
        saved.__enter__()
    try:
        with reference.use_mm_backend(backend):
            start = time.perf_counter()
            field = f0
            for _ in range(steps):
                field = differentiable_step_gemm(
                    field,
                    0.9,
                    None,
                    form="split",
                    backward_precision=backward_precision,
                )
            after_forward = time.perf_counter()
            loss = (field * probe).sum() + 1.0e-3 * field.square().mean()
            before_backward = time.perf_counter()
            (gradient,) = torch.autograd.grad(loss, f0)
            after_backward = time.perf_counter()
    finally:
        if saved is not None:
            saved.__exit__(None, None, None)
    return {
        "forward_s": after_forward - start,
        "backward_s": after_backward - before_backward,
        "total_s": after_backward - start,
        "saved_bytes": 0 if saved is None else int(saved.n),
        "gradient": gradient.detach(),
        "field": field.detach(),
        "loss": float(loss.detach()),
        "gradient_finite": bool(torch.isfinite(gradient).all()),
        "field_finite": bool(torch.isfinite(field).all()),
    }


def _measure_backend(
    reference: Any,
    shape: tuple[int, int, int],
    steps: int,
    backend: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor],
    *,
    backward_precision: str,
    repeats: int,
) -> dict[str, Any]:
    instrumented = _run_once(
        reference,
        shape,
        steps,
        backend,
        backward_precision=backward_precision,
        measure_saved=True,
    )
    timed = [
        _run_once(
            reference,
            shape,
            steps,
            backend,
            backward_precision=backward_precision,
            measure_saved=False,
        )
        for _ in range(repeats)
    ]
    return {
        "forward_s_median": statistics.median(row["forward_s"] for row in timed),
        "backward_s_median": statistics.median(row["backward_s"] for row in timed),
        "total_s_median": statistics.median(row["total_s"] for row in timed),
        "saved_bytes": instrumented["saved_bytes"],
        "saved_bytes_per_cell_step": instrumented["saved_bytes"] / (math.prod(shape) * steps),
        "gradient_finite": instrumented["gradient_finite"],
        "field_finite": instrumented["field_finite"],
        "loss": instrumented["loss"],
        "_gradient": instrumented["gradient"],
        "_field": instrumented["field"],
    }


def run_bf16_calibration(repo_root: Path, repeats: int = 3) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    reference = _load_bf16_reference(repo_root)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cases: list[dict[str, Any]] = []
    try:
        for shape in ((6, 6, 6), (8, 8, 8)):
            for steps in (20, 40):
                exact = _measure_backend(
                    reference,
                    shape,
                    steps,
                    reference._exact_mm,
                    backward_precision="float64",
                    repeats=repeats,
                )
                split = _measure_backend(
                    reference,
                    shape,
                    steps,
                    reference._bf16_split_fp64_mm,
                    backward_precision="bfloat16",
                    repeats=repeats,
                )
                gradient_relative_l2 = reference._relative_l2(split["_gradient"], exact["_gradient"])
                case = {
                    "shape": list(shape),
                    "steps": steps,
                    "exact": {key: value for key, value in exact.items() if not key.startswith("_")},
                    "split_bf16": {key: value for key, value in split.items() if not key.startswith("_")},
                    "forward_bitwise_equal": bool(torch.equal(exact["_field"], split["_field"])),
                    "loss_bitwise_equal": bool(exact["loss"] == split["loss"]),
                    "gradient_relative_l2": gradient_relative_l2,
                    "forward_time_ratio": split["forward_s_median"] / exact["forward_s_median"],
                    "backward_time_ratio": split["backward_s_median"] / exact["backward_s_median"],
                    "total_time_ratio": split["total_s_median"] / exact["total_s_median"],
                    "saved_bytes_equal": bool(exact["saved_bytes"] == split["saved_bytes"]),
                }
                cases.append(case)
    finally:
        torch.set_num_threads(previous_threads)
    return {"cases": cases, "repeats": repeats, "threads": 1}


def fit_saved_bytes_model(calibration: dict[str, Any]) -> dict[str, Any]:
    xs = [math.prod(case["shape"]) for case in calibration["cases"]]
    ys = [
        case["exact"]["saved_bytes"] / case["steps"]
        for case in calibration["cases"]
    ]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    if denominator == 0.0:
        raise ValueError("saved-byte fit requires at least two distinct cell counts")
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    intercept = y_mean - slope * x_mean
    predictions = [intercept + slope * x for x in xs]
    residual = [prediction - y for prediction, y in zip(predictions, ys)]
    total = sum((y - y_mean) ** 2 for y in ys)
    r2 = 1.0 - sum(value * value for value in residual) / total if total > 0.0 else 1.0
    return {
        "fixed_bytes_per_step": intercept,
        "bytes_per_cell_per_step": slope,
        "max_abs_residual_bytes_per_step": max(abs(value) for value in residual),
        "r2": r2,
    }


def calibration_summary(calibration: dict[str, Any]) -> dict[str, Any]:
    cases = calibration["cases"]
    return {
        "cases": len(cases),
        "repeats": calibration["repeats"],
        "threads": calibration["threads"],
        "max_gradient_relative_l2": max(case["gradient_relative_l2"] for case in cases),
        "median_forward_time_ratio": statistics.median(case["forward_time_ratio"] for case in cases),
        "median_backward_time_ratio": statistics.median(case["backward_time_ratio"] for case in cases),
        "median_total_time_ratio": statistics.median(case["total_time_ratio"] for case in cases),
        "all_forward_bitwise_equal": all(case["forward_bitwise_equal"] for case in cases),
        "all_loss_bitwise_equal": all(case["loss_bitwise_equal"] for case in cases),
        "all_gradient_within_limit": all(
            case["gradient_relative_l2"] <= GRADIENT_LIMIT for case in cases
        ),
        "all_saved_bytes_equal": all(case["saved_bytes_equal"] for case in cases),
        "saved_bytes_model": fit_saved_bytes_model(calibration),
    }


def _estimated_saved_bytes(cells_per_rank: int, steps: int, model: dict[str, Any]) -> float:
    per_step = model["fixed_bytes_per_step"] + model["bytes_per_cell_per_step"] * cells_per_rank
    return max(0.0, per_step) * steps


def build_extrapolation(
    groups: list[dict[str, Any]], summary: dict[str, Any], windows: tuple[int, ...]
) -> list[dict[str, Any]]:
    model = summary["saved_bytes_model"]
    rows: list[dict[str, Any]] = []
    for group in groups:
        measured_saved = _estimated_saved_bytes(group["cells_per_rank"], group["steps"], model)
        split_step = (
            group["ad_fwd_step_s_median"]
            + group["ad_bwd_step_s_median"] * summary["median_backward_time_ratio"]
        )
        for window in windows:
            estimated_saved = _estimated_saved_bytes(group["cells_per_rank"], window, model)
            rows.append(
                {
                    "group_key": group["key"],
                    "form": group["form"],
                    "measured_steps": group["steps"],
                    "world_size": group["world_size"],
                    "threads": group["threads"],
                    "window": window,
                    "measured_ad_step_s": group["ad_step_s_median"],
                    "estimated_exact_window_s": group["ad_step_s_median"] * window,
                    "estimated_split_bf16_ad_step_s": split_step,
                    "estimated_split_bf16_window_s": split_step * window,
                    "measured_per_rank_rss_gib": group["per_rank_rss_gib_median"],
                    "estimated_saved_tensor_gib_per_rank": estimated_saved / GIB,
                    "estimated_per_rank_rss_gib": group["per_rank_rss_gib_median"]
                    + (estimated_saved - measured_saved) / GIB,
                    "assumption": "linear window scaling; saved-tensor delta from host calibration",
                }
            )
    return rows


def _best_group(groups: list[dict[str, Any]], cap_gib: float | None, *, split: bool, summary: dict[str, Any]) -> dict[str, Any] | None:
    candidates = []
    for group in groups:
        if cap_gib is not None and group["per_rank_rss_gib_median"] > cap_gib:
            continue
        if split:
            step = group["ad_fwd_step_s_median"] + group["ad_bwd_step_s_median"] * summary[
                "median_backward_time_ratio"
            ]
        else:
            step = group["ad_step_s_median"]
        candidates.append((step, group["per_rank_rss_gib_median"], group["key"], group))
    if not candidates:
        return None
    _, _, _, group = min(candidates)
    result = dict(group)
    if split:
        result["estimated_split_bf16_ad_step_s"] = (
            group["ad_fwd_step_s_median"]
            + group["ad_bwd_step_s_median"] * summary["median_backward_time_ratio"]
        )
    return result


def build_recommendation(
    groups: list[dict[str, Any]], summary: dict[str, Any], caps: tuple[float, ...]
) -> dict[str, Any]:
    cap_rows = []
    for cap in caps:
        exact = _best_group(groups, cap, split=False, summary=summary)
        split = _best_group(groups, cap, split=True, summary=summary)
        cap_rows.append(
            {
                "cap_gib_per_rank": cap,
                "fastest_measured": None if exact is None else exact["key"],
                "fastest_measured_ad_step_s": None if exact is None else exact["ad_step_s_median"],
                "fastest_measured_per_rank_rss_gib": None
                if exact is None
                else exact["per_rank_rss_gib_median"],
                "fastest_split_bf16_estimate": None if split is None else split["key"],
                "fastest_split_bf16_ad_step_s": None
                if split is None
                else split["estimated_split_bf16_ad_step_s"],
            }
        )
    fastest = _best_group(groups, None, split=False, summary=summary)
    lowest = min(groups, key=lambda group: (group["per_rank_rss_gib_median"], group["ad_step_s_median"]))
    split_fastest = _best_group(groups, None, split=True, summary=summary)
    return {
        "caps": cap_rows,
        "fastest_measured": None if fastest is None else fastest["key"],
        "lowest_memory_measured": lowest["key"],
        "fastest_split_bf16_estimate": None
        if split_fastest is None
        else split_fastest["key"],
        "selection_rule": "minimize AD seconds per step; ties break toward lower per-rank RSS",
    }


def build_verdict(records: list[dict[str, Any]], calibration: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "at_least_8_l120_records": len(records) >= 8,
        "4_calibration_cases": len(calibration["cases"]) == 4,
        "all_forward_bitwise_equal": summary["all_forward_bitwise_equal"],
        "all_loss_bitwise_equal": summary["all_loss_bitwise_equal"],
        "all_gradient_within_limit": summary["all_gradient_within_limit"],
        "all_saved_bytes_equal": summary["all_saved_bytes_equal"],
        "positive_saved_bytes_slope": summary["saved_bytes_model"]["bytes_per_cell_per_step"] > 0.0,
        "finite_record_metrics": all(
            math.isfinite(record[key])
            for record in records
            for key in ("ad_step_s", "per_rank_rss_gib", "throughput_mlups")
        ),
    }
    return {"checks": checks, "passed": sum(bool(value) for value in checks.values()), "total": len(checks), "pass": all(checks.values())}


def build_results(repo_root: Path, repeats: int = 3) -> dict[str, Any]:
    records = extract_l120_records(repo_root)
    groups = group_records(records)
    calibration = run_bf16_calibration(repo_root, repeats=repeats)
    summary = calibration_summary(calibration)
    extrapolation = build_extrapolation(groups, summary, (20, 200, 2000))
    recommendation = build_recommendation(groups, summary, (6.0, 8.0, 12.0))
    sources = list(L120_SOURCES) + [str(BF16_TOOL)]
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "l120_sources": list(L120_SOURCES),
            "bf16_reference_tool": str(BF16_TOOL),
            "benchmark": {
                "shapes": [[6, 6, 6], [8, 8, 8]],
                "steps": [20, 40],
                "repeats": repeats,
                "threads": 1,
                "dtype": "float64",
                "tau": 0.9,
                "seed": 7123,
                "probe_seed": 90421,
                "gradient_relative_l2_limit": GRADIENT_LIMIT,
            },
            "memory_caps_gib_per_rank": [6.0, 8.0, 12.0],
            "extrapolation_windows": [20, 200, 2000],
        },
        "source_sha256": {source: _sha256(repo_root / source) for source in sources},
        "l120_record_count": len(records),
        "l120_records": records,
        "l120_groups": groups,
        "bf16_calibration": calibration["cases"],
        "calibration_summary": summary,
        "extrapolation": extrapolation,
        "recommendation": recommendation,
        "verdict": build_verdict(records, calibration, summary),
    }


def _compare(actual: Any, expected: Any, path: str, errors: list[str]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            errors.append(f"{path}: expected object")
            return
        for key, value in expected.items():
            if key not in actual:
                errors.append(f"{path}.{key}: missing")
            else:
                _compare(actual[key], value, f"{path}.{key}", errors)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            errors.append(f"{path}: list length mismatch")
            return
        for index, value in enumerate(expected):
            _compare(actual[index], value, f"{path}[{index}]", errors)
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(actual), expected, rel_tol=1.0e-12, abs_tol=1.0e-15
        ):
            errors.append(f"{path}: {actual!r} != {expected!r}")
    elif actual != expected:
        errors.append(f"{path}: {actual!r} != {expected!r}")


def verify_results(result: dict[str, Any], repo_root: Path) -> list[str]:
    errors: list[str] = []
    if result.get("schema") != SCHEMA:
        errors.append("schema: mismatch")
    for source, expected_hash in result.get("source_sha256", {}).items():
        if _sha256(repo_root / source) != expected_hash:
            errors.append(f"source_sha256.{source}: mismatch")
    records = extract_l120_records(repo_root, tuple(result["config"]["l120_sources"]))
    _compare(result.get("l120_records"), records, "l120_records", errors)
    groups = group_records(records)
    _compare(result.get("l120_groups"), groups, "l120_groups", errors)
    calibration = result.get("bf16_calibration")
    if not isinstance(calibration, list):
        errors.append("bf16_calibration: expected list")
        return errors
    summary = calibration_summary({"cases": calibration, "repeats": result["config"]["benchmark"]["repeats"], "threads": 1})
    _compare(result.get("calibration_summary"), summary, "calibration_summary", errors)
    extrapolation = build_extrapolation(
        groups, summary, tuple(result["config"]["extrapolation_windows"])
    )
    _compare(result.get("extrapolation"), extrapolation, "extrapolation", errors)
    recommendation = build_recommendation(
        groups, summary, tuple(result["config"]["memory_caps_gib_per_rank"])
    )
    _compare(result.get("recommendation"), recommendation, "recommendation", errors)
    verdict = build_verdict(records, {"cases": calibration}, summary)
    _compare(result.get("verdict"), verdict, "verdict", errors)
    return errors


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["calibration_summary"]
    recommendation = result["recommendation"]
    lines = [
        "# L=120 sharded-AD scale ledger",
        "",
        "## 1. Case and decision",
        "",
        f"The ledger uses {result['l120_record_count']} valid archived L=120 records and four fresh "
        "small-lattice exact/split-BF16 calibration cases. The decision is which measured sharded "
        "path minimizes AD seconds per step under a per-rank RSS cap.",
        "",
        "## 2. Method",
        "",
        "Archived records are read directly from JSON; every derived field is recomputed. "
        "The RSS column is the maximum per-rank reading; aggregate RSS is world size times that maximum and is therefore an upper bound. "
        "Groups use the median of repeated readings. Scaling is reported against the four-rank "
        "control with the same form, window, thread count, and SDF precision. The BF16 calibration "
        "uses a periodic D3Q19 GEMM rollout with exact FP64 forward, a fixed probe, and the "
        "repository's split-BF16/FP64 VJP reference.",
        "",
        "## 3. Measured L=120 groups",
        "",
        "| form | W | ranks | threads | SDF | runs | AD s/step | max RSS GiB/rank | speedup vs 4 ranks |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for group in result["l120_groups"]:
        lines.append(
            "| {form} | {steps} | {world_size} | {threads} | {sdf_dtype} | {runs} | {step} | {rss} | {speedup} |".format(
                form=group["form"],
                steps=group["steps"],
                world_size=group["world_size"],
                threads=group["threads"],
                sdf_dtype=group["sdf_dtype"],
                runs=group["runs"],
                step=_fmt(group["ad_step_s_median"]),
                rss=_fmt(group["per_rank_rss_gib_median"]),
                speedup=_fmt(group["speedup_vs_world4"]),
            )
        )
    lines += [
        "",
        "## 4. Small-lattice BF16 calibration",
        "",
        "| shape | steps | exact s/step | split s/step | backward ratio | gradient rel. L2 | saved bytes equal |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for case in result["bf16_calibration"]:
        shape = "x".join(str(value) for value in case["shape"])
        lines.append(
            f"| {shape} | {case['steps']} | {_fmt(case['exact']['total_s_median'] / case['steps'])} "
            f"| {_fmt(case['split_bf16']['total_s_median'] / case['steps'])} "
            f"| {_fmt(case['backward_time_ratio'])} | {_fmt(case['gradient_relative_l2'])} "
            f"| {case['saved_bytes_equal']} |"
        )
    model = summary["saved_bytes_model"]
    lines += [
        "",
        f"Maximum split-BF16 gradient relative L2: **{summary['max_gradient_relative_l2']:.9g}** "
        f"(limit {GRADIENT_LIMIT:g}). Median backward-time ratio: "
        f"**{summary['median_backward_time_ratio']:.9g}**. Saved-byte fit: "
        f"**{model['bytes_per_cell_per_step']:.9g} B/cell/step + "
        f"{model['fixed_bytes_per_step']:.9g} B/step**, R²={model['r2']:.9g}.",
        "",
        "## 5. Selection under memory caps",
        "",
        "| cap GiB/rank | fastest measured | AD s/step | RSS GiB/rank | split-BF16 estimate |",
        "|---:|---|---:|---:|---|",
    ]
    for row in recommendation["caps"]:
        lines.append(
            f"| {_fmt(row['cap_gib_per_rank'])} | {row['fastest_measured']} "
            f"| {_fmt(row['fastest_measured_ad_step_s'])} "
            f"| {_fmt(row['fastest_measured_per_rank_rss_gib'])} "
            f"| {row['fastest_split_bf16_estimate']} |"
        )
    lines += [
        "",
        f"Fastest measured overall: **{recommendation['fastest_measured']}**. "
        f"Lowest-memory measured group: **{recommendation['lowest_memory_measured']}**. "
        f"Fastest split-BF16 estimate: **{recommendation['fastest_split_bf16_estimate']}**.",
        "",
        "## 6. Extrapolation and limits",
        "",
        "Window extrapolations are linear in measured AD seconds per step. RSS extrapolation adds "
        "only the change in saved-tensor bytes predicted by the small-lattice fit; it does not model "
        "allocator growth, fragmentation, checkpointing, or a different boundary condition. The BF16 "
        "timing ratio is from a deterministic host reference and is not an accelerator throughput claim.",
        "",
        "| selected group | window | exact window s | split window s | estimated RSS GiB/rank |",
        "|---|---:|---:|---:|---:|",
    ]
    selected_keys = []
    for cap_row in recommendation["caps"]:
        key = cap_row["fastest_measured"]
        if key is not None and key not in selected_keys:
            selected_keys.append(key)
    for row in result["extrapolation"]:
        if row["group_key"] in selected_keys:
            lines.append(
                f"| {row['group_key']} | {row['window']} "
                f"| {_fmt(row['estimated_exact_window_s'])} "
                f"| {_fmt(row['estimated_split_bf16_window_s'])} "
                f"| {_fmt(row['estimated_per_rank_rss_gib'])} |"
            )
    lines += [
        "",
        "## 7. Error decision",
        "",
        f"All four forward fields are bitwise equal: **{summary['all_forward_bitwise_equal']}**. "
        f"All four split-BF16 gradients satisfy the 1e-3 relative-L2 limit: "
        f"**{summary['all_gradient_within_limit']}**. The maximum error is below 3%: "
        f"**{summary['max_gradient_relative_l2'] < 0.03}**. L=120 performance has no experimental "
        "reference in this ledger, so no physical error percentage is claimed for the extrapolation.",
        "",
        "## 8. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/theme_adapp_1229_1759_53_scale_ledger.py \\",
        "  --output docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json \\",
        "  --table docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.table.md",
        "PYTHONPATH=src python3 tools/theme_adapp_1229_1759_53_scale_ledger.py \\",
        "  --check --results docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json",
        "PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1759_53_scale_ledger.py",
        "```",
        "",
        "Independent review is pending.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write ledger JSON")
    parser.add_argument("--table", type=Path, help="write Markdown table/report")
    parser.add_argument("--results", type=Path, help="read ledger JSON for --check")
    parser.add_argument("--check", action="store_true", help="verify an existing ledger without rerunning benchmarks")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    if args.check:
        if args.results is None:
            parser.error("--check requires --results")
        result = json.loads(args.results.read_text(encoding="utf-8"))
        errors = verify_results(result, repo_root)
        print(json.dumps({"pass": not errors, "errors": errors}, indent=2))
        return 0 if not errors else 1
    result = build_results(repo_root, repeats=args.repeats)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(render_markdown(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "records": result["l120_record_count"],
                "groups": len(result["l120_groups"]),
                "calibration_cases": len(result["bf16_calibration"]),
                "verdict": result["verdict"],
            },
            indent=2,
        )
    )
    return 0 if result["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
