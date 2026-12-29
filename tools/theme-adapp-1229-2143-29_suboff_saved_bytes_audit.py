#!/usr/bin/env python3
"""Independent transfer audit for the L=120 sharded-AD scale ledger.

The archived ledger calibrates saved-tensor bytes on a periodic D3Q19 random
probe loss.  This tool asks a different question: does that calibration
transfer to the real SUBOFF drag graph?  It independently recomputes the
archived L=120 summaries, reruns the deterministic periodic numerical
calibration, measures the actual SUBOFF graph at three small hull lengths,
and checks split-BF16 gradients of the drag objective against exact AD and
central differences.

Only CPU, float64, single-threaded micro cases are used.  Timings are recorded
as diagnostics; saved bytes and gradient checks are the acceptance evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

SCHEMA = "tensorlbm.adapp-suboff-saved-bytes-transfer-audit/v1"
TASK_KEY = "theme-adapp-1229-2143-29"
GIB = 2.0**30
GRADIENT_LIMIT = 1.0e-3
TRANSFER_LIMIT = 0.15
FD_STEP = 1.0e-3
PARAMS = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")
L120_SOURCES = (
    "docs/evidence/ad_shard1/runs_p1p.json",
    "docs/evidence/ad_shard1/runs_p1q.json",
    "docs/evidence/ad_shard1/runs_p1r.json",
    "docs/evidence/ad_shard1/runs_p1s.json",
    "docs/evidence/ad_shard1/runs_p1t.json",
    "docs/evidence/ad_shard1/runs_p1u.json",
)
ARCHIVED_LEDGER = Path(
    "docs/theme_adapp_1229_1759_53/theme_adapp_1229_1759_53_results.json"
)
BF16_REFERENCE = Path("tools/theme_adapp_1229_1559_63_bf16_vjp.py")
SUBOFF_LENGTHS = (12, 16, 20)
SUBOFF_WINDOWS = (2, 4, 8)
EXTRAPOLATION_WINDOWS = (20, 200, 2000)
MEMORY_CAPS_GIB = (6.0, 8.0, 12.0)


class SavedBytes:
    """Count bytes of tensors saved by autograd inside the context."""

    def __enter__(self) -> "SavedBytes":
        self.n = 0
        self._cm = torch.autograd.graph.saved_tensors_hooks(self._pack, lambda value: value)
        self._cm.__enter__()
        return self

    def _pack(self, value: torch.Tensor) -> torch.Tensor:
        self.n += value.numel() * value.element_size()
        return value

    def __exit__(self, *args: Any) -> Any:
        return self._cm.__exit__(*args)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def relative_l2(actual: list[float] | torch.Tensor, reference: list[float] | torch.Tensor) -> float:
    if isinstance(actual, torch.Tensor):
        actual_t = actual.detach().to(torch.float64)
    else:
        actual_t = torch.tensor(actual, dtype=torch.float64)
    if isinstance(reference, torch.Tensor):
        reference_t = reference.detach().to(torch.float64)
    else:
        reference_t = torch.tensor(reference, dtype=torch.float64)
    denominator = torch.linalg.vector_norm(reference_t)
    if float(denominator) == 0.0:
        return 0.0 if float(torch.linalg.vector_norm(actual_t)) == 0.0 else math.inf
    return float(torch.linalg.vector_norm(actual_t - reference_t) / denominator)


def _load_reference(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("theme_adapp_1229_2143_29_bf16_ref", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load reference from {path}")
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


def extract_l120_records(repo_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in L120_SOURCES:
        payload = load_json(repo_root / source)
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
        groups.append(
            {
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
        )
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


def _max_numeric_difference(actual: Any, expected: Any, path: str = "") -> float:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"length mismatch at {path or 'root'}")
        maximum = 0.0
        for index, (left, right) in enumerate(zip(actual, expected)):
            maximum = max(maximum, _max_numeric_difference(left, right, f"{path}[{index}]"))
        return maximum
    if not isinstance(expected, dict):
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            return abs(float(actual) - float(expected))
        if actual != expected:
            raise ValueError(f"value mismatch at {path or 'root'}")
        return 0.0
    maximum = 0.0
    for key, expected_value in expected.items():
        here = f"{path}.{key}" if path else key
        if key not in actual:
            raise ValueError(f"missing field {here}")
        actual_value = actual[key]
        if isinstance(expected_value, dict):
            maximum = max(maximum, _max_numeric_difference(actual_value, expected_value, here))
        elif isinstance(expected_value, list):
            if len(actual_value) != len(expected_value):
                raise ValueError(f"length mismatch at {here}")
            for index, (left, right) in enumerate(zip(actual_value, expected_value)):
                if isinstance(right, (int, float)) and not isinstance(right, bool):
                    maximum = max(maximum, abs(float(left) - float(right)))
                elif left != right:
                    raise ValueError(f"value mismatch at {here}[{index}]")
        elif isinstance(expected_value, (int, float)) and not isinstance(expected_value, bool):
            maximum = max(maximum, abs(float(actual_value) - float(expected_value)))
        elif actual_value != expected_value:
            raise ValueError(f"value mismatch at {here}")
    return maximum



def _json_numeric_close(actual: Any, expected: Any, *, rel_tol: float = 1.0e-12, abs_tol: float = 1.0e-9) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _json_numeric_close(actual[key], expected[key], rel_tol=rel_tol, abs_tol=abs_tol)
            for key in expected
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _json_numeric_close(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
            for left, right in zip(actual, expected)
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isclose(
            float(actual), float(expected), rel_tol=rel_tol, abs_tol=abs_tol
        )
    return actual == expected

def audit_archived_ledger(repo_root: Path) -> dict[str, Any]:
    archived = load_json(repo_root / ARCHIVED_LEDGER)
    records = extract_l120_records(repo_root)
    groups = group_records(records)
    record_difference = _max_numeric_difference(records, archived["l120_records"])
    group_difference = _max_numeric_difference(groups, archived["l120_groups"])
    if len(records) != int(archived["l120_record_count"]):
        raise ValueError("archived L=120 record count mismatch")
    periodic_cases = archived["bf16_calibration"]
    xs = [math.prod(case["shape"]) for case in periodic_cases]
    ys = [case["exact"]["saved_bytes"] / case["steps"] for case in periodic_cases]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    intercept = y_mean - slope * x_mean
    predictions = [intercept + slope * x for x in xs]
    residual = [prediction - observed for prediction, observed in zip(predictions, ys)]
    total = sum((value - y_mean) ** 2 for value in ys)
    model = {
        "fixed_bytes_per_step": intercept,
        "bytes_per_cell_per_step": slope,
        "max_abs_residual_bytes_per_step": max(abs(value) for value in residual),
        "r2": 1.0 - sum(value * value for value in residual) / total if total > 0.0 else 1.0,
    }
    model_difference = _max_numeric_difference(
        model, archived["calibration_summary"]["saved_bytes_model"]
    )
    return {
        "record_count": len(records),
        "group_count": len(groups),
        "record_max_abs_difference": record_difference,
        "group_max_abs_difference": group_difference,
        "periodic_case_count": len(periodic_cases),
        "periodic_model": model,
        "periodic_model_max_abs_difference": model_difference,
        "all_archived_groups_state_dtype_float32": all(
            record["dtype"] == "float32" for record in records
        ),
        "records": records,
        "groups": groups,
    }


def _periodic_initial_state(shape: tuple[int, int, int], seed: int = 7123) -> torch.Tensor:
    from tensorlbm.d3q19 import equilibrium3d

    generator = torch.Generator().manual_seed(seed)
    rho = torch.ones(shape, dtype=torch.float64)
    ux = torch.full(shape, 0.02, dtype=torch.float64)
    zero = torch.zeros(shape, dtype=torch.float64)
    noise = 1.0e-4 * torch.randn((19,) + shape, generator=generator, dtype=torch.float64)
    return (equilibrium3d(rho, ux, zero, zero) + noise).requires_grad_(True)


def _run_periodic(
    reference: Any,
    shape: tuple[int, int, int],
    steps: int,
    backend: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor],
    backward_precision: str,
) -> dict[str, Any]:
    f0 = _periodic_initial_state(shape, 7123).detach().requires_grad_(True)
    generator = torch.Generator().manual_seed(90421)
    probe = torch.randn(f0.shape, generator=generator, dtype=torch.float64)
    with reference.use_mm_backend(backend), SavedBytes() as saved:
        field = f0
        for _ in range(steps):
            field = differentiable_step_gemm(
                field,
                0.9,
                None,
                form="split",
                backward_precision=backward_precision,
            )
        loss = (field * probe).sum() + 1.0e-3 * field.square().mean()
        (gradient,) = torch.autograd.grad(loss, f0)
    return {
        "saved_bytes": saved.n,
        "loss": float(loss.detach()),
        "field": field.detach(),
        "gradient": gradient.detach(),
        "field_finite": bool(torch.isfinite(field).all()),
        "gradient_finite": bool(torch.isfinite(gradient).all()),
    }


def rerun_periodic_numerical(repo_root: Path, archived: dict[str, Any]) -> list[dict[str, Any]]:
    reference = _load_reference(repo_root / BF16_REFERENCE)
    rows: list[dict[str, Any]] = []
    for case in archived["bf16_calibration"]:
        shape = tuple(int(value) for value in case["shape"])
        steps = int(case["steps"])
        exact = _run_periodic(reference, shape, steps, reference._exact_mm, "float64")
        split = _run_periodic(
            reference, shape, steps, reference._bf16_split_fp64_mm, "bfloat16"
        )
        gradient_error = relative_l2(split["gradient"], exact["gradient"])
        row = {
            "shape": list(shape),
            "steps": steps,
            "exact_saved_bytes": exact["saved_bytes"],
            "split_saved_bytes": split["saved_bytes"],
            "saved_bytes_equal": exact["saved_bytes"] == split["saved_bytes"],
            "loss_bitwise_equal": exact["loss"] == split["loss"],
            "forward_bitwise_equal": bool(torch.equal(exact["field"], split["field"])),
            "gradient_relative_l2": gradient_error,
            "gradient_finite": exact["gradient_finite"] and split["gradient_finite"],
            "field_finite": exact["field_finite"] and split["field_finite"],
            "archived_gradient_relative_l2": case["gradient_relative_l2"],
            "archived_gradient_max_abs_difference": abs(
                gradient_error - float(case["gradient_relative_l2"])
            ),
            "archived_saved_bytes_match": exact["saved_bytes"] == case["exact"]["saved_bytes"]
            and split["saved_bytes"] == case["split_bf16"]["saved_bytes"],
            "archived_loss_match": exact["loss"] == case["exact"]["loss"]
            and split["loss"] == case["split_bf16"]["loss"],
        }
        rows.append(row)
    return rows


def _run_suboff(
    reference: Any,
    length: int,
    steps: int,
    *,
    mults: dict[str, float] | None = None,
    backend: Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor] | None = None,
    backward_precision: str = "float64",
    measure_saved: bool = False,
    need_grad: bool = True,
) -> dict[str, Any]:
    config = SuboffAdConfig(
        L=float(length),
        n_steps=steps,
        device="cpu",
        dtype="float64",
        solver="gemm",
        form="split",
        checkpoint=False,
        backward_precision=backward_precision,
    )
    geometry = SuboffAdGeometry(config.grid, mults or {}, device="cpu", dtype=torch.float64)
    backend = backend or reference._exact_mm
    saved = SavedBytes() if measure_saved else None
    if saved is not None:
        saved.__enter__()
    try:
        with reference.use_mm_backend(backend):
            loss = suboff_drag_loss(suboff_bare_hull_rollout(geometry, config), config)
            if need_grad:
                loss.backward()
    finally:
        if saved is not None:
            saved.__exit__(None, None, None)
    cells = int(geometry.fluid_weight().numel())
    gradients = (
        {name: float(getattr(geometry.params, name).grad) for name in PARAMS}
        if need_grad
        else None
    )
    return {
        "L": length,
        "steps": steps,
        "cells": cells,
        "loss": float(loss.detach()),
        "saved_bytes": 0 if saved is None else int(saved.n),
        "gradients": gradients,
        "finite": bool(torch.isfinite(loss.detach())),
    }


def measure_suboff_saved_bytes(repo_root: Path) -> list[dict[str, Any]]:
    reference = _load_reference(repo_root / BF16_REFERENCE)
    rows: list[dict[str, Any]] = []
    for length in SUBOFF_LENGTHS:
        for steps in SUBOFF_WINDOWS:
            row = _run_suboff(
                reference,
                length,
                steps,
                measure_saved=True,
                need_grad=False,
            )
            row["saved_bytes_per_cell_step"] = row["saved_bytes"] / (row["cells"] * steps)
            rows.append(row)
    return rows


def fit_linear(saved_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit saved = steps*(fixed + slope*cells) + one_time*cells + constant."""
    features = []
    observed = []
    for row in saved_rows:
        steps = float(row["steps"])
        cells = float(row["cells"])
        features.append([steps, steps * cells, cells, 1.0])
        observed.append(float(row["saved_bytes"]))
    design = torch.tensor(features, dtype=torch.float64)
    target = torch.tensor(observed, dtype=torch.float64)
    solution = torch.linalg.lstsq(design, target).solution
    prediction = design @ solution
    residual = target - prediction
    total = torch.sum((target - target.mean()) ** 2)
    r2 = 1.0 - torch.sum(residual**2) / total if float(total) > 0.0 else torch.tensor(1.0)
    return {
        "fixed_bytes_per_step": float(solution[0]),
        "bytes_per_cell_per_step": float(solution[1]),
        "one_time_bytes_per_cell": float(solution[2]),
        "one_time_bytes_constant": float(solution[3]),
        "r2": float(r2),
        "max_relative_residual": float(torch.max(torch.abs(residual) / target)),
        "rank": int(torch.linalg.matrix_rank(design)),
        "condition_number": float(torch.linalg.cond(design)),
    }


def fit_per_step_model(saved_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_length: dict[int, list[dict[str, Any]]] = {}
    for row in saved_rows:
        by_length.setdefault(int(row["L"]), []).append(row)
    points = []
    for length, rows in sorted(by_length.items()):
        steps = [float(row["steps"]) for row in rows]
        saved = [float(row["saved_bytes"]) for row in rows]
        design = torch.tensor([[value, 1.0] for value in steps], dtype=torch.float64)
        target = torch.tensor(saved, dtype=torch.float64)
        slope, intercept = torch.linalg.lstsq(design, target).solution
        points.append({"L": length, "cells": rows[0]["cells"], "per_step_bytes": float(slope), "one_time_bytes": float(intercept)})
    design = torch.tensor([[1.0, float(point["cells"])] for point in points], dtype=torch.float64)
    target = torch.tensor([point["per_step_bytes"] for point in points], dtype=torch.float64)
    fixed, slope = torch.linalg.lstsq(design, target).solution
    prediction = design @ torch.tensor([fixed, slope], dtype=torch.float64)
    total = torch.sum((target - target.mean()) ** 2)
    r2 = 1.0 - torch.sum((target - prediction) ** 2) / total if float(total) > 0.0 else torch.tensor(1.0)
    return {
        "fixed_bytes_per_step": float(fixed),
        "bytes_per_cell_per_step": float(slope),
        "r2": float(r2),
        "max_relative_residual": float(torch.max(torch.abs((target - prediction) / target))),
        "points": points,
    }


def audit_transfer(
    saved_rows: list[dict[str, Any]], periodic_model: dict[str, Any]
) -> dict[str, Any]:
    cases = []
    for row in saved_rows:
        periodic_estimate = (
            periodic_model["fixed_bytes_per_step"]
            + periodic_model["bytes_per_cell_per_step"] * row["cells"]
        ) * row["steps"]
        ratio = row["saved_bytes"] / periodic_estimate
        cases.append(
            {
                "L": row["L"],
                "steps": row["steps"],
                "cells": row["cells"],
                "actual_saved_bytes": row["saved_bytes"],
                "periodic_estimate_saved_bytes": periodic_estimate,
                "actual_over_periodic_ratio": ratio,
                "periodic_relative_underestimate": 1.0 - periodic_estimate / row["saved_bytes"],
                "underestimate_exceeds_limit": (1.0 - periodic_estimate / row["saved_bytes"])
                > TRANSFER_LIMIT,
            }
        )
    return {
        "limit": TRANSFER_LIMIT,
        "case_count": len(cases),
        "all_cases_exceed_limit": all(case["underestimate_exceeds_limit"] for case in cases),
        "min_actual_over_periodic_ratio": min(case["actual_over_periodic_ratio"] for case in cases),
        "max_actual_over_periodic_ratio": max(case["actual_over_periodic_ratio"] for case in cases),
        "cases": cases,
    }


def audit_gradients(repo_root: Path) -> dict[str, Any]:
    reference = _load_reference(repo_root / BF16_REFERENCE)
    cases = []
    for length in (12, 16):
        exact = _run_suboff(reference, length, 4, need_grad=True)
        split = _run_suboff(
            reference,
            length,
            4,
            backend=reference._bf16_split_fp64_mm,
            backward_precision="bfloat16",
            need_grad=True,
        )
        fd: dict[str, float] = {}
        for name in PARAMS:
            plus = _run_suboff(
                reference, length, 4, mults={name: 1.0 + FD_STEP}, need_grad=False
            )
            minus = _run_suboff(
                reference, length, 4, mults={name: 1.0 - FD_STEP}, need_grad=False
            )
            fd[name] = (plus["loss"] - minus["loss"]) / (2.0 * FD_STEP)
        exact_vector = [exact["gradients"][name] for name in PARAMS]
        split_vector = [split["gradients"][name] for name in PARAMS]
        fd_vector = [fd[name] for name in PARAMS]
        split_error = relative_l2(split_vector, exact_vector)
        fd_error = relative_l2(exact_vector, fd_vector)
        cases.append(
            {
                "L": length,
                "steps": 4,
                "loss": exact["loss"],
                "loss_bitwise_equal": exact["loss"] == split["loss"],
                "exact_gradients": exact["gradients"],
                "split_bf16_gradients": split["gradients"],
                "central_difference_gradients": fd,
                "fd_step": FD_STEP,
                "split_vs_exact_relative_l2": split_error,
                "exact_vs_fd_relative_l2": fd_error,
                "split_vs_exact_pass": split_error <= GRADIENT_LIMIT,
                "exact_vs_fd_pass": fd_error <= GRADIENT_LIMIT,
                "all_finite": exact["finite"] and split["finite"],
            }
        )
    return {
        "limit": GRADIENT_LIMIT,
        "all_pass": all(
            case["split_vs_exact_pass"] and case["exact_vs_fd_pass"] and case["all_finite"]
            for case in cases
        ),
        "cases": cases,
    }


def audit_fp32_bf16_contract() -> dict[str, Any]:
    try:
        SuboffAdConfig(
            L=12.0,
            n_steps=2,
            device="cpu",
            dtype="float32",
            solver="gemm",
            form="split",
            backward_precision="bfloat16",
        )
    except ValueError as exc:
        return {"rejected": True, "error_type": type(exc).__name__, "message": str(exc)}
    return {"rejected": False, "error_type": None, "message": "unexpectedly accepted"}


def build_corrected_extrapolation(
    groups: list[dict[str, Any]],
    periodic_model: dict[str, Any],
    suboff_model: dict[str, Any],
    archived_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    archived_by_key = {(row["group_key"], row["window"]): row for row in archived_rows}
    rows = []
    for group in groups:
        cells = group["cells_per_rank"]
        periodic_per_step = (
            periodic_model["fixed_bytes_per_step"]
            + periodic_model["bytes_per_cell_per_step"] * cells
        )
        suboff_per_step = (
            suboff_model["fixed_bytes_per_step"]
            + suboff_model["bytes_per_cell_per_step"] * cells
        )
        for window in EXTRAPOLATION_WINDOWS:
            original = archived_by_key[(group["key"], window)]
            original_delta = (
                original["estimated_per_rank_rss_gib"] - group["per_rank_rss_gib_median"]
            )
            corrected_delta = suboff_per_step * (window - group["steps"]) / GIB
            corrected_rss = group["per_rank_rss_gib_median"] + corrected_delta
            rows.append(
                {
                    "group_key": group["key"],
                    "window": window,
                    "measured_steps": group["steps"],
                    "world_size": group["world_size"],
                    "state_dtype": "float32",
                    "split_bf16_supported": False,
                    "original_estimated_per_rank_rss_gib": original[
                        "estimated_per_rank_rss_gib"
                    ],
                    "corrected_estimated_per_rank_rss_gib": corrected_rss,
                    "original_rss_growth_gib": original_delta,
                    "corrected_rss_growth_gib": corrected_delta,
                    "growth_inflation_factor": corrected_delta / original_delta
                    if original_delta != 0.0
                    else None,
                    "within_6_gib": corrected_rss <= MEMORY_CAPS_GIB[0],
                    "within_8_gib": corrected_rss <= MEMORY_CAPS_GIB[1],
                    "within_12_gib": corrected_rss <= MEMORY_CAPS_GIB[2],
                }
            )
    return rows


def _source_hashes(repo_root: Path) -> dict[str, str]:
    tool_path = Path(__file__).resolve()
    try:
        tool_name = tool_path.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        tool_name = tool_path.name
    paths = list(L120_SOURCES) + [str(ARCHIVED_LEDGER), str(BF16_REFERENCE), tool_name]
    return {path: sha256_file(repo_root / path) for path in paths}


def run_audit(repo_root: Path) -> dict[str, Any]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        archived = load_json(repo_root / ARCHIVED_LEDGER)
        archived_audit = audit_archived_ledger(repo_root)
        periodic_rerun = rerun_periodic_numerical(repo_root, archived)
        saved_rows = measure_suboff_saved_bytes(repo_root)
        periodic_model = archived_audit["periodic_model"]
        transfer = audit_transfer(saved_rows, periodic_model)
        suboff_model = fit_per_step_model(saved_rows)
        full_model = fit_linear(saved_rows)
        gradients = audit_gradients(repo_root)
        fp32_contract = audit_fp32_bf16_contract()
        corrected = build_corrected_extrapolation(
            archived_audit["groups"],
            periodic_model,
            suboff_model,
            archived["extrapolation"],
        )
        periodic_numerical_pass = all(
            row["saved_bytes_equal"]
            and row["loss_bitwise_equal"]
            and row["forward_bitwise_equal"]
            and row["gradient_finite"]
            and row["field_finite"]
            and row["archived_saved_bytes_match"]
            and row["archived_loss_match"]
            and row["archived_gradient_max_abs_difference"] <= 1.0e-12
            for row in periodic_rerun
        )
        verdict_pass = bool(
            archived_audit["record_count"] == 20
            and archived_audit["group_count"] == 15
            and archived_audit["record_max_abs_difference"] <= 1.0e-12
            and archived_audit["group_max_abs_difference"] <= 1.0e-12
            and archived_audit["periodic_model_max_abs_difference"] <= 1.0e-12
            and periodic_numerical_pass
            and transfer["all_cases_exceed_limit"]
            and suboff_model["r2"] >= 0.99
            and full_model["r2"] >= 0.99
            and gradients["all_pass"]
            and fp32_contract["rejected"]
        )
        return {
            "schema": SCHEMA,
            "task_key": TASK_KEY,
            "verdict": "PASS" if verdict_pass else "FAIL",
            "config": {
                "threads": 1,
                "dtype": "float64",
                "gradient_relative_l2_limit": GRADIENT_LIMIT,
                "transfer_underestimate_limit": TRANSFER_LIMIT,
                "fd_step": FD_STEP,
                "suboff_lengths": list(SUBOFF_LENGTHS),
                "suboff_windows": list(SUBOFF_WINDOWS),
                "extrapolation_windows": list(EXTRAPOLATION_WINDOWS),
                "memory_caps_gib_per_rank": list(MEMORY_CAPS_GIB),
                "torch_version": torch.__version__,
                "python_version": sys.version.split()[0],
            },
            "source_sha256": _source_hashes(repo_root),
            "archived_ledger_audit": {
                key: value
                for key, value in archived_audit.items()
                if key not in ("records", "groups")
            },
            "periodic_numerical_rerun": periodic_rerun,
            "suboff_saved_bytes": saved_rows,
            "periodic_saved_bytes_model": periodic_model,
            "suboff_per_step_saved_bytes_model": suboff_model,
            "suboff_full_saved_bytes_model": full_model,
            "transfer_audit": transfer,
            "gradient_audit": gradients,
            "fp32_bf16_contract": fp32_contract,
            "corrected_extrapolation": corrected,
            "conclusions": {
                "periodic_to_suboff_transfer_falsified": transfer["all_cases_exceed_limit"],
                "split_bf16_applicable_to_archived_fp32_groups": False,
                "reason": "all archived L=120 records use float32 state; mixed backward requires float64 GEMM forward",
                "corrected_model_scope": "small-L SUBOFF drag graph; L=120 extrapolation remains an explicit model, not a new measurement",
            },
            "limitations": [
                "Saved bytes are graph bookkeeping, not process RSS; allocator and workspace memory are not modelled.",
                "The corrected model is fitted at L=12/16/20 and extrapolated to L=120; it is not an independent L=120 measurement.",
                "Split-BF16 is tested on float64 SUBOFF only; the archived float32 production path rejects it.",
                "Periodic and SUBOFF timings are diagnostic only and are not used as acceptance gates.",
            ],
        }
    finally:
        torch.set_num_threads(previous_threads)


def verify_result(repo_root: Path, result: dict[str, Any], *, rerun: bool = False) -> list[str]:
    errors: list[str] = []
    if result.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    if result.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    expected_hashes = _source_hashes(repo_root)
    if result.get("source_sha256") != expected_hashes:
        errors.append("source hash mismatch")
    archived = load_json(repo_root / ARCHIVED_LEDGER)
    try:
        archived_audit = audit_archived_ledger(repo_root)
        summary = result.get("archived_ledger_audit", {})
        for key in (
            "record_count",
            "group_count",
            "record_max_abs_difference",
            "group_max_abs_difference",
            "periodic_case_count",
            "periodic_model_max_abs_difference",
        ):
            if summary.get(key) != archived_audit[key]:
                errors.append(f"archived summary mismatch: {key}")
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        errors.append(f"archived recomputation failed: {type(exc).__name__}: {exc}")
    saved_rows = result.get("suboff_saved_bytes", [])
    if len(saved_rows) != 9:
        errors.append("expected nine SUBOFF saved-byte cases")
    else:
        transfer = audit_transfer(saved_rows, result.get("periodic_saved_bytes_model", {}))
        if transfer != result.get("transfer_audit"):
            errors.append("transfer audit mismatch")
        if not transfer["all_cases_exceed_limit"]:
            errors.append("transfer limit not met")
        if not _json_numeric_close(
            fit_per_step_model(saved_rows), result.get("suboff_per_step_saved_bytes_model")
        ):
            errors.append("SUBOFF per-step model mismatch")
        if not _json_numeric_close(fit_linear(saved_rows), result.get("suboff_full_saved_bytes_model")):
            errors.append("SUBOFF full model mismatch")
    periodic_rerun = result.get("periodic_numerical_rerun", [])
    if len(periodic_rerun) != 4 or not all(
        row.get("saved_bytes_equal")
        and row.get("loss_bitwise_equal")
        and row.get("forward_bitwise_equal")
        and row.get("gradient_finite")
        and row.get("field_finite")
        and row.get("archived_saved_bytes_match")
        and row.get("archived_loss_match")
        and float(row.get("archived_gradient_max_abs_difference", math.inf)) <= 1.0e-12
        for row in periodic_rerun
    ):
        errors.append("periodic numerical rerun mismatch")
    gradients = result.get("gradient_audit", {})
    if gradients.get("limit") != GRADIENT_LIMIT or not gradients.get("all_pass"):
        errors.append("gradient audit failed")
    for case in gradients.get("cases", []):
        exact = [case["exact_gradients"][name] for name in PARAMS]
        split = [case["split_bf16_gradients"][name] for name in PARAMS]
        fd = [case["central_difference_gradients"][name] for name in PARAMS]
        split_error = relative_l2(split, exact)
        fd_error = relative_l2(exact, fd)
        if abs(split_error - float(case["split_vs_exact_relative_l2"])) > 1.0e-12:
            errors.append("split-BF16 gradient metric mismatch")
        if abs(fd_error - float(case["exact_vs_fd_relative_l2"])) > 1.0e-12:
            errors.append("finite-difference gradient metric mismatch")
        if split_error > GRADIENT_LIMIT or fd_error > GRADIENT_LIMIT:
            errors.append("gradient limit exceeded")
        if case.get("split_vs_exact_pass") is not True or case.get("exact_vs_fd_pass") is not True:
            errors.append("gradient pass flag mismatch")
    if result.get("fp32_bf16_contract", {}).get("rejected") is not True:
        errors.append("FP32/BF16 contract not rejected")
    try:
        corrected = build_corrected_extrapolation(
            archived_audit["groups"],
            result["periodic_saved_bytes_model"],
            result["suboff_per_step_saved_bytes_model"],
            archived["extrapolation"],
        )
        if not _json_numeric_close(corrected, result.get("corrected_extrapolation")):
            errors.append("corrected extrapolation mismatch")
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        errors.append(f"corrected extrapolation failed: {type(exc).__name__}: {exc}")
    conclusions = result.get("conclusions", {})
    if conclusions.get("periodic_to_suboff_transfer_falsified") is not True:
        errors.append("transfer conclusion mismatch")
    if conclusions.get("split_bf16_applicable_to_archived_fp32_groups") is not False:
        errors.append("BF16 applicability conclusion mismatch")
    if result.get("verdict") != "PASS":
        errors.append("verdict is not PASS")
    if rerun:
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            fresh_saved = measure_suboff_saved_bytes(repo_root)
            if not _json_numeric_close(fresh_saved, saved_rows, rel_tol=1.0e-12, abs_tol=1.0e-6):
                errors.append("fresh SUBOFF saved-byte rerun mismatch")
            fresh_gradients = audit_gradients(repo_root)
            if not _json_numeric_close(fresh_gradients, gradients, rel_tol=1.0e-12, abs_tol=1.0e-12):
                errors.append("fresh drag-gradient rerun mismatch")
            fresh_periodic = rerun_periodic_numerical(repo_root, archived)
            if not _json_numeric_close(fresh_periodic, periodic_rerun, rel_tol=1.0e-12, abs_tol=1.0e-12):
                errors.append("fresh periodic numerical rerun mismatch")
        except Exception as exc:  # pragma: no cover - defensive CLI boundary
            errors.append(f"fresh numerical rerun failed: {type(exc).__name__}: {exc}")
        finally:
            torch.set_num_threads(previous_threads)
    return errors


def write_table(result: dict[str, Any], path: Path) -> None:
    transfer = result["transfer_audit"]
    gradients = result["gradient_audit"]
    lines = [
        "# SUBOFF saved-bytes transfer audit",
        "",
        f"- verdict: **{result['verdict']}**",
        f"- archived records/groups: {result['archived_ledger_audit']['record_count']}/{result['archived_ledger_audit']['group_count']}",
        f"- transfer cases falsified: {sum(case['underestimate_exceeds_limit'] for case in transfer['cases'])}/{transfer['case_count']}",
        f"- actual/periodic saved-byte ratio: {transfer['min_actual_over_periodic_ratio']:.3f}–{transfer['max_actual_over_periodic_ratio']:.3f}x",
        f"- SUBOFF per-step model R²: {result['suboff_per_step_saved_bytes_model']['r2']:.6f}",
        f"- corrected/original RSS-growth factor: {statistics.mean(row['growth_inflation_factor'] for row in result['corrected_extrapolation']):.3f}x",
        f"- split-BF16 applicable to archived FP32 groups: {result['conclusions']['split_bf16_applicable_to_archived_fp32_groups']}",
        "",
        "## Saved-byte transfer",
        "",
        "| L | steps | cells | actual bytes | periodic estimate | actual/periodic | underestimate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in transfer["cases"]:
        lines.append(
            f"| {case['L']} | {case['steps']} | {case['cells']} | {case['actual_saved_bytes']} | "
            f"{case['periodic_estimate_saved_bytes']:.0f} | {case['actual_over_periodic_ratio']:.3f} | "
            f"{100.0 * case['periodic_relative_underestimate']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Drag-objective gradients",
            "",
            "| L | split-BF16 vs exact AD | exact AD vs central FD | limit |",
            "|---:|---:|---:|---:|",
        ]
    )
    for case in gradients["cases"]:
        lines.append(
            f"| {case['L']} | {case['split_vs_exact_relative_l2']:.3e} | "
            f"{case['exact_vs_fd_relative_l2']:.3e} | {GRADIENT_LIMIT:.0e} |"
        )
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "The periodic saved-byte calibration is internally reproducible but does not transfer to the SUBOFF drag graph. "
            "The archived float32 L=120 groups cannot use the float64-only mixed-BF16 path. "
            "Use the corrected SUBOFF model only as an explicitly labelled small-L extrapolation; do not treat it as a new L=120 measurement.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="rerun deterministic numerical checks with --check")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    if args.check:
        if args.output is None:
            parser.error("--check requires --output")
        result = load_json(args.output)
        errors = verify_result(repo_root, result, rerun=args.rerun)
        print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False))
        raise SystemExit(0 if not errors else 1)
    result = run_audit(repo_root)
    output = args.output or Path("docs") / TASK_KEY / f"{TASK_KEY}_results.json"
    table = args.table or Path("docs") / TASK_KEY / f"{TASK_KEY}_results.table.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_table(result, table)
    print(
        json.dumps(
            {
                "verdict": result["verdict"],
                "output": str(output),
                "table": str(table),
                "transfer_cases": result["transfer_audit"]["case_count"],
                "ratio_min": result["transfer_audit"]["min_actual_over_periodic_ratio"],
                "ratio_max": result["transfer_audit"]["max_actual_over_periodic_ratio"],
                "gradient_pass": result["gradient_audit"]["all_pass"],
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
