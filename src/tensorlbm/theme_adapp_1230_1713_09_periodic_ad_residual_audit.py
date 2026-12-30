"""Residual adversarial audit for the periodic sharded AD evidence gate.

The audit starts from the real four-control bundle produced by the preceding
strict gate, applies sixteen predeclared residual mutations, and requires the
cumulative gate to reject every mutation while accepting the untouched bundle.
It also recomputes each rank's tau-gradient contribution with an independent
per-cell-tau adjoint of the unsharded rollout.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from . import theme_adapp_1230_0009_37_periodic_distributed as probe
from . import theme_adapp_1230_1249_79_periodic_ad_evidence as legacy
from .gemm_step import kernels, moment_matrices

__all__ = [
    "EXPECTED_THRESHOLDS",
    "FINDING_REASON_CODES",
    "LEGAL_CONTROLS",
    "MUTATIONS",
    "SCHEMA",
    "apply_mutation",
    "collect_evidence",
    "recompute_case",
    "render_report",
    "strict_bundle_gate",
    "strict_case_gate",
]

SCHEMA = "periodic-sharded-ad-residual-audit/v1"
AUDIT_MODULE = "tensorlbm.theme_adapp_1230_1713_09_periodic_ad_residual_audit"
REPO = Path(__file__).resolve().parents[2]
AUDIT_PATH = "src/tensorlbm/theme_adapp_1230_1713_09_periodic_ad_residual_audit.py"
LEGACY_PATH = "src/tensorlbm/theme_adapp_1230_1249_79_periodic_ad_evidence.py"
SUBJECT_PATHS = legacy.SUBJECT_PATHS + (LEGACY_PATH, AUDIT_PATH)
EXPECTED_THRESHOLDS = dict(legacy.EXPECTED_THRESHOLDS)
METRIC_ABS_TOL = legacy.METRIC_ABS_TOL
LEGAL_CONTROLS = legacy.LEGAL_CONTROLS
CONTROL_BY_NAME = {item[0]: item[1:] for item in LEGAL_CONTROLS}

CASE_KEYS = {
    "name",
    "command",
    "returncode",
    "elapsed_s",
    "source_commit",
    "subject_sha256",
    "rank_sha256",
    "summary",
    "ranks",
    "recomputation",
    "residual_recomputation",
}
SUMMARY_KEYS = {
    "schema",
    "config",
    "thresholds",
    "environment",
    "metrics",
    "return_codes",
    "halo_forward_calls",
    "halo_backward_calls",
    "checks",
    "passed",
}
RANK_KEYS = {
    "rank",
    "z0",
    "z1",
    "loss",
    "final",
    "grad_f0",
    "grad_tau",
    "halo_forward_calls",
    "halo_backward_calls",
}
RECOMPUTATION_KEYS = {
    "max_abs_error",
    "metric_abs_errors",
    "raw_scalar_max_abs_error",
    "reference_loss",
}
RESIDUAL_KEYS = {"method", "rank_grad_tau_max_abs_error", "ranks"}
RESIDUAL_RANK_KEYS = {"rank", "z0", "z1", "recorded", "expected", "abs_error"}
BUNDLE_KEYS = {
    "schema",
    "audited_module",
    "source_commit",
    "subject_sha256",
    "predeclared",
    "controls",
    "legal_results",
    "findings",
    "summary",
    "passed",
}
PREDECLARED_KEYS = {
    "legal_controls",
    "invalid_variants",
    "thresholds",
    "metric_abs_tol",
    "naive_false_accept_target",
    "strict_reject_target",
    "legal_accept_target",
}
FINDING_KEYS = {"naive_accepted", "strict_accepted", "reasons"}

MUTATIONS = (
    "rank_halo_forward_count",
    "rank_halo_backward_count",
    "rank_grad_tau_compensated",
    "rank_boolean_ids",
    "returncode_boolean",
    "rank_extra_key",
    "rank_extra_nan",
    "environment_tamper",
    "command_tamper",
    "recomputation_tamper",
    "control_duplicated",
    "control_config_swapped",
    "legal_results_tamper",
    "finding_reasons_forged",
    "source_commit_forged",
    "predeclared_target_tamper",
)
CASE_MUTATIONS = {
    "rank_halo_forward_count",
    "rank_halo_backward_count",
    "rank_grad_tau_compensated",
    "rank_boolean_ids",
    "returncode_boolean",
    "rank_extra_key",
    "rank_extra_nan",
    "environment_tamper",
    "command_tamper",
    "recomputation_tamper",
}
BUNDLE_MUTATIONS = set(MUTATIONS) - CASE_MUTATIONS

# Exact reason codes are part of the predeclared audit contract.
FINDING_REASON_CODES: dict[str, list[str]] = {
    "rank_halo_forward_count": ["rank_0_halo_forward_calls_mismatch"],
    "rank_halo_backward_count": ["rank_0_halo_backward_calls_mismatch"],
    "rank_grad_tau_compensated": [
        "residual_rank_tau_max_error_mismatch",
        "residual_rank_recorded_mismatch",
        "residual_rank_abs_error_mismatch",
        "residual_rank_recorded_mismatch",
        "residual_rank_abs_error_mismatch",
    ],
    "rank_boolean_ids": ["rank_0_id_mismatch", "rank_0_plan_mismatch"],
    "returncode_boolean": ["returncode_not_integer_zero", "return_codes_mismatch"],
    "rank_extra_key": ["rank_0_keys_mismatch"],
    "rank_extra_nan": ["rank_0_keys_mismatch", "rank_0_noncanonical"],
    "environment_tamper": ["environment_mismatch"],
    "command_tamper": ["command_mismatch"],
    "recomputation_tamper": ["recomputation_reference_loss_mismatch"],
    "control_duplicated": [
        "control_uneven_w3:control_name_mismatch,control_config_mismatch",
        "legal_results_mismatch",
    ],
    "control_config_swapped": [
        "control_canonical_w2:control_name_mismatch,control_config_mismatch",
        "control_one_step_w2:control_name_mismatch,control_config_mismatch",
        "legal_results_mismatch",
    ],
    "legal_results_tamper": ["legal_results_mismatch"],
    "finding_reasons_forged": ["finding_rank_halo_forward_count_reasons_mismatch"],
    "source_commit_forged": [
        "bundle_source_commit_manifest_mismatch",
        "control_canonical_w2:source_commit_manifest_mismatch",
        "control_uneven_w3:source_commit_manifest_mismatch",
        "control_singleton_w6:source_commit_manifest_mismatch",
        "control_one_step_w2:source_commit_manifest_mismatch",
        "legal_results_mismatch",
    ],
    "predeclared_target_tamper": ["predeclared_mismatch"],
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_manifest() -> dict[str, str]:
    return {path: _sha256_file(REPO / path) for path in SUBJECT_PATHS}


def _source_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("unable to read the source commit")
    return proc.stdout.strip()


def _commit_manifest(commit: str, paths: tuple[str, ...]) -> dict[str, str] | None:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        return None
    manifest: dict[str, str] = {}
    for path in paths:
        proc = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=REPO,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        manifest[path] = hashlib.sha256(proc.stdout).hexdigest()
    return manifest


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _config_reasons(config: Any) -> list[str]:
    if not isinstance(config, dict):
        return ["config_not_object"]
    required = {
        "shape",
        "steps",
        "world_size",
        "dtype",
        "collision",
        "boundary",
        "backend",
        "seed",
        "fd_h",
    }
    reasons: list[str] = []
    if set(config) != required:
        reasons.append("config_keys_mismatch")
    shape = config.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or not all(_is_int(value) and value >= 2 for value in shape)
    ):
        reasons.append("config_shape_invalid")
    steps = config.get("steps")
    if not _is_int(steps) or steps < 1:
        reasons.append("config_steps_invalid")
    world = config.get("world_size")
    if not _is_int(world) or world < 2:
        reasons.append("config_world_size_invalid")
    elif isinstance(shape, list) and len(shape) == 3 and _is_int(shape[0]) and world > shape[0]:
        reasons.append("config_world_size_exceeds_nz")
    for key, expected in (
        ("dtype", "float64"),
        ("collision", "bgk-split"),
        ("boundary", "periodic-all-axes"),
        ("backend", "gloo"),
    ):
        if config.get(key) != expected:
            reasons.append(f"config_{key}_mismatch")
    if not _is_int(config.get("seed")) or config.get("seed") != 20261230:
        reasons.append("config_seed_mismatch")
    if not _is_finite_number(config.get("fd_h")) or config.get("fd_h") != 1.0e-5:
        reasons.append("config_fd_h_mismatch")
    if (
        isinstance(shape, list)
        and len(shape) == 3
        and _is_int(steps)
        and _is_int(world)
        and (tuple(shape), steps, world)
        not in {item[1:] for item in LEGAL_CONTROLS}
    ):
        reasons.append("config_not_predeclared")
    return reasons


def _expected_command(name: str, config: dict[str, Any]) -> list[str]:
    return [
        "python3",
        "-m",
        probe.__name__,
        "--check",
        "--shape",
        *(str(value) for value in config["shape"]),
        "--steps",
        str(config["steps"]),
        "--world-size",
        str(config["world_size"]),
        "--output",
        f"<work>/{name}/probe.json",
        "--work-dir",
        f"<work>/{name}/ranks",
    ]


def _nested_numbers_are_finite(value: Any) -> bool:
    if isinstance(value, list):
        return all(_nested_numbers_are_finite(item) for item in value)
    return _is_finite_number(value)


def _tensor_from_nested(value: Any, shape: tuple[int, ...]) -> torch.Tensor:
    if not _nested_numbers_are_finite(value):
        raise ValueError("tensor contains a non-numeric, boolean, or non-finite leaf")
    tensor = torch.tensor(value, dtype=torch.float64)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"shape {tuple(tensor.shape)} != {shape}")
    return tensor


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.shape != expected.shape:
        raise ValueError("tensor shapes must match")
    denominator = expected.detach().abs().max().clamp_min(1.0e-30)
    return float((actual.detach() - expected.detach()).abs().max() / denominator)


def _reference_tau_field_gradient(shape: tuple[int, int, int], steps: int) -> torch.Tensor:
    """Independent per-cell-tau adjoint of the unsharded periodic rollout."""

    f0, tau, weights, _ = probe.make_inputs(shape)
    p_mat = kernels(1.0, dtype=torch.float64, device="cpu").P
    m_one = moment_matrices(1.0, dtype=torch.float64, device="cpu")[1]
    equilibrium_map = m_one[:, 19:]
    tau_field = torch.full(shape, float(tau), dtype=torch.float64, requires_grad=True)
    field = f0.detach().clone().requires_grad_(True)
    for _ in range(steps):
        flat = field.reshape(19, -1)
        rho_j = p_mat @ flat
        jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
        quadratic = torch.stack(
            [jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]
        ) / rho_j[0]
        equilibrium = (equilibrium_map @ torch.cat([rho_j, quadratic], dim=0)).reshape(
            field.shape
        )
        inverse_tau = 1.0 / tau_field
        collided = field * (1.0 - inverse_tau) + equilibrium * inverse_tau
        field = probe.stream_(collided)
    loss = (field * weights).sum()
    return torch.autograd.grad(loss, tau_field)[0]


def _rank_tau_recomputation(case: dict[str, Any]) -> dict[str, Any]:
    config = case["summary"]["config"]
    shape = tuple(int(value) for value in config["shape"])
    steps = int(config["steps"])
    gradient = _reference_tau_field_gradient(shape, steps)
    rows: list[dict[str, Any]] = []
    for record in sorted(case["ranks"], key=lambda item: int(item["z0"])):
        z0 = int(record["z0"])
        z1 = int(record["z1"])
        expected = float(gradient[z0:z1].sum())
        recorded = float(record["grad_tau"])
        rows.append(
            {
                "rank": int(record["rank"]),
                "z0": z0,
                "z1": z1,
                "recorded": recorded,
                "expected": expected,
                "abs_error": abs(recorded - expected),
            }
        )
    return {
        "method": "unsharded-per-cell-tau-adjoint/v1",
        "rank_grad_tau_max_abs_error": max(row["abs_error"] for row in rows),
        "ranks": rows,
    }


def recompute_case(case: dict[str, Any]) -> dict[str, Any]:
    """Recompute summary metrics and each rank's tau-gradient contribution."""

    recomputed = legacy.recompute_case(case)
    recomputed["rank_grad_tau"] = _rank_tau_recomputation(case)
    return recomputed


def _expected_recomputation(case: dict[str, Any]) -> dict[str, Any]:
    recomputed = recompute_case(case)
    metrics = case["summary"]["metrics"]
    metric_errors = {
        key: abs(float(metrics[key]) - float(recomputed["metrics"][key]))
        for key in legacy.SUMMARY_METRIC_KEYS
    }
    raw_scalar_error = max(
        abs(float(metrics[key]) - float(recomputed["metrics"][key]))
        for key in legacy.RAW_SCALAR_KEYS
    )
    return {
        "max_abs_error": max(max(metric_errors.values()), raw_scalar_error),
        "metric_abs_errors": metric_errors,
        "raw_scalar_max_abs_error": raw_scalar_error,
        "reference_loss": recomputed["reference_loss"],
    }


def _expected_checks(
    recomputed_metrics: dict[str, float], summary: dict[str, Any], steps: int, world_size: int
) -> dict[str, bool]:
    checks = {
        key: bool(recomputed_metrics[key] <= limit)
        for key, limit in EXPECTED_THRESHOLDS.items()
    }
    checks["naive_negative_control"] = bool(
        recomputed_metrics["naive_local_roll_rel_error"] >= 1.0e-3
    )
    checks["halo_call_counts"] = bool(
        summary.get("halo_forward_calls") == [steps] * world_size
        and summary.get("halo_backward_calls") == [steps] * world_size
    )
    return checks


def _float_map_matches(actual: Any, expected: dict[str, float], tolerance: float) -> bool:
    return (
        isinstance(actual, dict)
        and set(actual) == set(expected)
        and all(
            _is_finite_number(actual[key])
            and abs(float(actual[key]) - float(expected[key])) <= tolerance
            for key in expected
        )
    )


def strict_case_gate(
    case: dict[str, Any],
    expected_source_commit: str,
    expected_subject_sha256: dict[str, str],
    expected_control: str | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed validation of one real periodic-AD control."""

    reasons: list[str] = []
    if not isinstance(case, dict):
        return False, ["case_not_object"]
    if set(case) != CASE_KEYS:
        reasons.append("case_keys_mismatch")
    if case.get("source_commit") != expected_source_commit:
        reasons.append("source_commit_mismatch")
    if re.fullmatch(r"[0-9a-f]{40}", str(case.get("source_commit", ""))) is None:
        reasons.append("source_commit_format")
    if case.get("subject_sha256") != expected_subject_sha256:
        reasons.append("subject_manifest_mismatch")
    if expected_subject_sha256 != legacy._source_manifest():
        reasons.append("subject_source_changed")
    if _commit_manifest(expected_source_commit, legacy.SUBJECT_PATHS) != expected_subject_sha256:
        reasons.append("source_commit_manifest_mismatch")
    if not _is_int(case.get("returncode")) or case.get("returncode") != 0:
        reasons.append("returncode_not_integer_zero")
    if not _is_finite_number(case.get("elapsed_s")) or float(case.get("elapsed_s", 0.0)) <= 0.0:
        reasons.append("elapsed_not_positive_finite")

    summary = case.get("summary")
    if not isinstance(summary, dict):
        return False, reasons + ["summary_not_object"]
    if set(summary) != SUMMARY_KEYS:
        reasons.append("summary_keys_mismatch")
    if summary.get("schema") != legacy.PROBE_SCHEMA:
        reasons.append("probe_schema_mismatch")
    config = summary.get("config")
    config_reasons = _config_reasons(config)
    reasons.extend(config_reasons)
    if summary.get("thresholds") != EXPECTED_THRESHOLDS:
        reasons.append("thresholds_mismatch")
    expected_environment = {"gloo_available": True, "torch": torch.__version__}
    if summary.get("environment") != expected_environment:
        reasons.append("environment_mismatch")
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != set(legacy.ALL_METRIC_KEYS):
        reasons.append("metric_keys_mismatch")
        metrics = metrics if isinstance(metrics, dict) else {}
    if not all(_is_finite_number(metrics.get(key)) for key in legacy.ALL_METRIC_KEYS):
        reasons.append("nonfinite_metric")

    name = case.get("name")
    if expected_control is not None:
        if name != expected_control:
            reasons.append("control_name_mismatch")
        expected_shape, expected_steps, expected_world = CONTROL_BY_NAME[expected_control]
        if (
            not isinstance(config, dict)
            or config.get("shape") != list(expected_shape)
            or config.get("steps") != expected_steps
            or config.get("world_size") != expected_world
        ):
            reasons.append("control_config_mismatch")
    elif name not in CONTROL_BY_NAME:
        reasons.append("control_name_unknown")

    if isinstance(config, dict) and not config_reasons:
        if case.get("command") != _expected_command(str(name), config):
            reasons.append("command_mismatch")
        steps = int(config["steps"])
        world_size = int(config["world_size"])
        return_codes = summary.get("return_codes")
        if (
            not isinstance(return_codes, list)
            or len(return_codes) != world_size
            or not all(_is_int(value) and value == 0 for value in return_codes)
        ):
            reasons.append("return_codes_mismatch")
        for key in ("halo_forward_calls", "halo_backward_calls"):
            values = summary.get(key)
            if (
                not isinstance(values, list)
                or len(values) != world_size
                or not all(_is_int(value) and value == steps for value in values)
            ):
                reasons.append(f"{key}_mismatch")

        ranks = case.get("ranks")
        if not isinstance(ranks, list) or len(ranks) != world_size:
            reasons.append("rank_count_mismatch")
            ranks = ranks if isinstance(ranks, list) else []
        rank_hashes = case.get("rank_sha256")
        if not isinstance(rank_hashes, dict) or set(rank_hashes) != {
            str(rank) for rank in range(len(ranks))
        }:
            reasons.append("rank_hash_keys_mismatch")
            rank_hashes = {}
        nz, ny, nx = (int(value) for value in config["shape"])
        for rank, record in enumerate(ranks):
            if not isinstance(record, dict):
                reasons.append(f"rank_{rank}_not_object")
                continue
            if set(record) != RANK_KEYS:
                reasons.append(f"rank_{rank}_keys_mismatch")
            if not _is_int(record.get("rank")) or record.get("rank") != rank:
                reasons.append(f"rank_{rank}_id_mismatch")
            expected_z0 = rank * nz // world_size
            expected_z1 = (rank + 1) * nz // world_size
            if (
                not _is_int(record.get("z0"))
                or not _is_int(record.get("z1"))
                or record.get("z0") != expected_z0
                or record.get("z1") != expected_z1
            ):
                reasons.append(f"rank_{rank}_plan_mismatch")
            for key in ("halo_forward_calls", "halo_backward_calls"):
                if not _is_int(record.get(key)) or record.get(key) != steps:
                    reasons.append(f"rank_{rank}_{key}_mismatch")
            if not _is_finite_number(record.get("loss")) or not _is_finite_number(
                record.get("grad_tau")
            ):
                reasons.append(f"rank_{rank}_nonfinite_scalar")
            try:
                if rank_hashes.get(str(rank)) != _canonical_hash(record):
                    reasons.append(f"rank_{rank}_hash_mismatch")
            except (TypeError, ValueError):
                reasons.append(f"rank_{rank}_noncanonical")
            local_shape = (19, expected_z1 - expected_z0, ny, nx)
            for key in ("final", "grad_f0"):
                try:
                    _tensor_from_nested(record.get(key), local_shape)
                except (TypeError, ValueError):
                    reasons.append(f"rank_{rank}_{key}_invalid")

    if reasons:
        return False, reasons

    try:
        recomputed = recompute_case(case)
    except Exception as exc:  # pragma: no cover - defensive evidence boundary
        return False, [f"recompute_failed:{type(exc).__name__}"]
    recomputed_metrics = recomputed["metrics"]
    if not _float_map_matches(metrics, recomputed_metrics, METRIC_ABS_TOL):
        reasons.append("summary_metric_mismatch")
    if summary.get("checks") != _expected_checks(
        recomputed_metrics, summary, int(config["steps"]), int(config["world_size"])
    ):
        reasons.append("checks_mismatch")
    if summary.get("passed") is not True:
        reasons.append("summary_not_passed")

    expected_recomputation = _expected_recomputation(case)
    actual_recomputation = case.get("recomputation")
    if not isinstance(actual_recomputation, dict) or set(actual_recomputation) != RECOMPUTATION_KEYS:
        reasons.append("recomputation_keys_mismatch")
    else:
        if not _float_map_matches(
            actual_recomputation.get("metric_abs_errors"),
            expected_recomputation["metric_abs_errors"],
            METRIC_ABS_TOL,
        ):
            reasons.append("recomputation_metric_errors_mismatch")
        for key in ("max_abs_error", "raw_scalar_max_abs_error", "reference_loss"):
            if not _is_finite_number(actual_recomputation.get(key)) or abs(
                float(actual_recomputation[key]) - float(expected_recomputation[key])
            ) > METRIC_ABS_TOL:
                reasons.append(f"recomputation_{key}_mismatch")

    residual = case.get("residual_recomputation")
    expected_residual = recomputed["rank_grad_tau"]
    if not isinstance(residual, dict) or set(residual) != RESIDUAL_KEYS:
        reasons.append("residual_recomputation_keys_mismatch")
    else:
        if residual.get("method") != expected_residual["method"]:
            reasons.append("residual_method_mismatch")
        if not _is_finite_number(residual.get("rank_grad_tau_max_abs_error")) or abs(
            float(residual["rank_grad_tau_max_abs_error"])
            - float(expected_residual["rank_grad_tau_max_abs_error"])
        ) > METRIC_ABS_TOL:
            reasons.append("residual_rank_tau_max_error_mismatch")
        rows = residual.get("ranks")
        if not isinstance(rows, list) or len(rows) != len(expected_residual["ranks"]):
            reasons.append("residual_rank_rows_mismatch")
        else:
            for actual_row, expected_row in zip(rows, expected_residual["ranks"]):
                if not isinstance(actual_row, dict) or set(actual_row) != RESIDUAL_RANK_KEYS:
                    reasons.append("residual_rank_row_keys_mismatch")
                    continue
                for key in ("rank", "z0", "z1"):
                    if not _is_int(actual_row.get(key)) or actual_row.get(key) != expected_row[key]:
                        reasons.append(f"residual_rank_{key}_mismatch")
                for key in ("recorded", "expected", "abs_error"):
                    if not _is_finite_number(actual_row.get(key)) or abs(
                        float(actual_row[key]) - float(expected_row[key])
                    ) > METRIC_ABS_TOL:
                        reasons.append(f"residual_rank_{key}_mismatch")
    return not reasons, reasons


def apply_mutation(canonical: dict[str, Any], name: str) -> dict[str, Any]:
    """Apply one predeclared residual mutation to a real audit bundle."""

    if name not in MUTATIONS:
        raise KeyError(name)
    evidence = copy.deepcopy(canonical)
    case = evidence["controls"]["canonical_w2"]
    if name == "rank_halo_forward_count":
        case["ranks"][0]["halo_forward_calls"] += 1
        case["rank_sha256"]["0"] = legacy._canonical_hash(case["ranks"][0])
    elif name == "rank_halo_backward_count":
        case["ranks"][0]["halo_backward_calls"] += 1
        case["rank_sha256"]["0"] = legacy._canonical_hash(case["ranks"][0])
    elif name == "rank_grad_tau_compensated":
        case["ranks"][0]["grad_tau"] += 1.0e-3
        case["ranks"][1]["grad_tau"] -= 1.0e-3
        for rank in range(2):
            case["rank_sha256"][str(rank)] = legacy._canonical_hash(case["ranks"][rank])
    elif name == "rank_boolean_ids":
        case["ranks"][0]["rank"] = False
        case["ranks"][0]["z0"] = False
        case["rank_sha256"]["0"] = legacy._canonical_hash(case["ranks"][0])
    elif name == "returncode_boolean":
        case["returncode"] = False
        case["summary"]["return_codes"][0] = False
    elif name == "rank_extra_key":
        case["ranks"][0]["unexpected"] = "x"
        case["rank_sha256"]["0"] = legacy._canonical_hash(case["ranks"][0])
    elif name == "rank_extra_nan":
        case["ranks"][0]["unexpected"] = float("nan")
        case["rank_sha256"]["0"] = legacy._canonical_hash(case["ranks"][0])
    elif name == "environment_tamper":
        case["summary"]["environment"]["torch"] = "forged"
    elif name == "command_tamper":
        case["command"] = ["forged"]
    elif name == "recomputation_tamper":
        case["recomputation"]["reference_loss"] = 123.0
    elif name == "control_duplicated":
        evidence["controls"]["uneven_w3"] = copy.deepcopy(case)
    elif name == "control_config_swapped":
        first = copy.deepcopy(evidence["controls"]["canonical_w2"])
        second = copy.deepcopy(evidence["controls"]["one_step_w2"])
        evidence["controls"]["canonical_w2"] = second
        evidence["controls"]["one_step_w2"] = first
    elif name == "legal_results_tamper":
        evidence["legal_results"]["canonical_w2"] = {
            "accepted": False,
            "reasons": ["forged"],
        }
    elif name == "finding_reasons_forged":
        finding_name = (
            "metric_final_inflated"
            if evidence.get("schema") == legacy.SCHEMA
            else "rank_halo_forward_count"
        )
        evidence["findings"][finding_name]["reasons"] = ["forged"]
    elif name == "source_commit_forged":
        evidence["source_commit"] = "1" * 40
        for control in evidence["controls"].values():
            control["source_commit"] = "1" * 40
    elif name == "predeclared_target_tamper":
        evidence["predeclared"]["naive_false_accept_target"] = 0
        evidence["predeclared"]["strict_reject_target"] = 0
    return evidence


def _legacy_bundle_from_audit(evidence: dict[str, Any]) -> dict[str, Any]:
    """Project real audit controls into the preceding gate's bundle schema."""

    controls = copy.deepcopy(evidence["controls"])
    for case in controls.values():
        case.pop("residual_recomputation", None)
    legacy_subject = {
        path: evidence["subject_sha256"][path] for path in legacy.SUBJECT_PATHS
    }
    return {
        "schema": legacy.SCHEMA,
        "audited_module": probe.__name__,
        "source_commit": evidence["source_commit"],
        "subject_sha256": legacy_subject,
        "predeclared": {
            "legal_controls": [item[0] for item in legacy.LEGAL_CONTROLS],
            "invalid_variants": list(legacy.MUTATIONS),
            "thresholds": legacy.EXPECTED_THRESHOLDS,
            "metric_abs_tol": legacy.METRIC_ABS_TOL,
            "naive_false_accept_target": len(legacy.MUTATIONS),
            "strict_reject_target": len(legacy.MUTATIONS),
            "legal_accept_target": len(legacy.LEGAL_CONTROLS),
        },
        "controls": controls,
        "legal_results": copy.deepcopy(evidence["legal_results"]),
        "findings": {
            name: {
                "naive_accepted": True,
                "strict_accepted": False,
                "reasons": ["pending"],
            }
            for name in legacy.MUTATIONS
        },
        "summary": {
            "n_controls": len(legacy.LEGAL_CONTROLS),
            "n_controls_accepted": len(legacy.LEGAL_CONTROLS),
            "n_mutations": len(legacy.MUTATIONS),
            "n_naive_false_accepts": len(legacy.MUTATIONS),
            "n_strict_rejections": len(legacy.MUTATIONS),
            "max_recompute_abs_error": evidence["summary"]["max_recompute_abs_error"],
        },
        "passed": True,
    }


def _evaluate_mutation(
    canonical: dict[str, Any],
    name: str,
    source_commit: str,
    subject_sha256: dict[str, str],
    legacy_subject_sha256: dict[str, str],
) -> dict[str, Any]:
    mutated = apply_mutation(canonical, name)
    if name in CASE_MUTATIONS:
        case = mutated["controls"]["canonical_w2"]
        naive_accepted, _ = legacy.strict_case_gate(
            case, source_commit, legacy_subject_sha256
        )
        strict_accepted, reasons = strict_case_gate(
            case, source_commit, legacy_subject_sha256, expected_control="canonical_w2"
        )
    else:
        legacy_mutated = apply_mutation(_legacy_bundle_from_audit(canonical), name)
        naive_accepted, _ = legacy.strict_bundle_gate(legacy_mutated)
        strict_accepted, reasons = strict_bundle_gate(mutated, validate_findings=False)
    return {
        "naive_accepted": bool(naive_accepted),
        "strict_accepted": bool(strict_accepted),
        "reasons": reasons,
    }


def _finding_record_reasons(evidence: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    findings = evidence.get("findings")
    if not isinstance(findings, dict) or set(findings) != set(MUTATIONS):
        return ["finding_set_mismatch"]
    for name in MUTATIONS:
        finding = findings.get(name)
        if not isinstance(finding, dict) or set(finding) != FINDING_KEYS:
            reasons.append(f"finding_{name}_keys_mismatch")
            continue
        if finding.get("naive_accepted") is not True:
            reasons.append(f"finding_{name}_naive_not_accepted")
        if finding.get("strict_accepted") is not False:
            reasons.append(f"finding_{name}_strict_not_rejected")
        if not _is_string_list(finding.get("reasons")) or not finding.get("reasons"):
            reasons.append(f"finding_{name}_missing_reasons")
        elif FINDING_REASON_CODES and finding.get("reasons") != FINDING_REASON_CODES[name]:
            reasons.append(f"finding_{name}_reasons_mismatch")
    return reasons


def strict_bundle_gate(
    evidence: dict[str, Any], *, validate_findings: bool = True
) -> tuple[bool, list[str]]:
    """Validate the complete residual-audit bundle and optionally recompute findings."""

    reasons: list[str] = []
    if not isinstance(evidence, dict):
        return False, ["bundle_not_object"]
    if set(evidence) != BUNDLE_KEYS:
        reasons.append("bundle_keys_mismatch")
    if evidence.get("schema") != SCHEMA:
        reasons.append("bundle_schema_mismatch")
    if evidence.get("audited_module") != AUDIT_MODULE:
        reasons.append("audited_module_mismatch")
    source_commit = evidence.get("source_commit")
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        reasons.append("bundle_source_commit_format")
        source_commit = ""
    subject = evidence.get("subject_sha256")
    if subject != _source_manifest():
        reasons.append("bundle_subject_manifest_mismatch")
    if _commit_manifest(source_commit, SUBJECT_PATHS) != subject:
        reasons.append("bundle_source_commit_manifest_mismatch")
    legacy_subject = (
        {path: subject[path] for path in legacy.SUBJECT_PATHS}
        if isinstance(subject, dict) and all(path in subject for path in legacy.SUBJECT_PATHS)
        else {}
    )

    expected_predeclared = {
        "legal_controls": [item[0] for item in LEGAL_CONTROLS],
        "invalid_variants": list(MUTATIONS),
        "thresholds": EXPECTED_THRESHOLDS,
        "metric_abs_tol": METRIC_ABS_TOL,
        "naive_false_accept_target": len(MUTATIONS),
        "strict_reject_target": len(MUTATIONS),
        "legal_accept_target": len(LEGAL_CONTROLS),
    }
    if evidence.get("predeclared") != expected_predeclared:
        reasons.append("predeclared_mismatch")

    controls = evidence.get("controls")
    if not isinstance(controls, dict) or set(controls) != set(CONTROL_BY_NAME):
        reasons.append("control_set_mismatch")
        controls = controls if isinstance(controls, dict) else {}
    actual_legal_results: dict[str, dict[str, Any]] = {}
    for name in CONTROL_BY_NAME:
        accepted, case_reasons = strict_case_gate(
            controls.get(name, {}), source_commit, legacy_subject, expected_control=name
        )
        actual_legal_results[name] = {"accepted": accepted, "reasons": case_reasons}
        if not accepted:
            reasons.append(f"control_{name}:" + ",".join(case_reasons))
    if evidence.get("legal_results") != actual_legal_results:
        reasons.append("legal_results_mismatch")

    reasons.extend(_finding_record_reasons(evidence))
    if validate_findings and not reasons:
        findings = evidence["findings"]
        for name in MUTATIONS:
            expected = _evaluate_mutation(
                evidence, name, source_commit, subject, legacy_subject
            )
            if findings[name] != expected:
                reasons.append(f"finding_{name}_recompute_mismatch")

    summary = evidence.get("summary")
    expected_summary = {
        "n_controls": len(LEGAL_CONTROLS),
        "n_controls_accepted": len(LEGAL_CONTROLS),
        "n_mutations": len(MUTATIONS),
        "n_naive_false_accepts": len(MUTATIONS),
        "n_strict_rejections": len(MUTATIONS),
    }
    if not isinstance(summary, dict):
        reasons.append("summary_not_object")
    else:
        for key, expected in expected_summary.items():
            if summary.get(key) != expected:
                reasons.append(f"summary_{key}_mismatch")
        max_error = 0.0
        for name in CONTROL_BY_NAME:
            case = controls.get(name, {})
            recomputation = case.get("recomputation") if isinstance(case, dict) else None
            if isinstance(recomputation, dict) and _is_finite_number(
                recomputation.get("max_abs_error")
            ):
                max_error = max(max_error, float(recomputation["max_abs_error"]))
        if not _is_finite_number(summary.get("max_recompute_abs_error")) or abs(
            float(summary["max_recompute_abs_error"]) - max_error
        ) > METRIC_ABS_TOL:
            reasons.append("summary_max_recompute_error_mismatch")
    if evidence.get("passed") is not True:
        reasons.append("bundle_not_passed")
    return not reasons, reasons


def collect_evidence(root: Path) -> dict[str, Any]:
    """Run real controls, evaluate residual mutations, and freeze the audit bundle."""

    source_commit = _source_commit()
    subject_sha256 = _source_manifest()
    if _commit_manifest(source_commit, SUBJECT_PATHS) != subject_sha256:
        raise RuntimeError("commit the audit sources before collecting evidence")
    legacy_subject = {path: subject_sha256[path] for path in legacy.SUBJECT_PATHS}
    baseline = legacy.collect_evidence(root)
    if baseline["source_commit"] != source_commit or baseline["subject_sha256"] != legacy_subject:
        raise RuntimeError("legacy collector source identity mismatch")
    controls = baseline["controls"]
    for case in controls.values():
        case["residual_recomputation"] = _rank_tau_recomputation(case)

    legal_results: dict[str, dict[str, Any]] = {}
    for name in CONTROL_BY_NAME:
        accepted, reasons = strict_case_gate(
            controls[name], source_commit, legacy_subject, expected_control=name
        )
        legal_results[name] = {"accepted": accepted, "reasons": reasons}

    max_error = max(
        float(case["recomputation"]["max_abs_error"]) for case in controls.values()
    )
    provisional_findings = {
        name: {
            "naive_accepted": True,
            "strict_accepted": False,
            "reasons": list(FINDING_REASON_CODES.get(name, [])),
        }
        for name in MUTATIONS
    }
    evidence: dict[str, Any] = {
        "schema": SCHEMA,
        "audited_module": AUDIT_MODULE,
        "source_commit": source_commit,
        "subject_sha256": subject_sha256,
        "predeclared": {
            "legal_controls": [item[0] for item in LEGAL_CONTROLS],
            "invalid_variants": list(MUTATIONS),
            "thresholds": EXPECTED_THRESHOLDS,
            "metric_abs_tol": METRIC_ABS_TOL,
            "naive_false_accept_target": len(MUTATIONS),
            "strict_reject_target": len(MUTATIONS),
            "legal_accept_target": len(LEGAL_CONTROLS),
        },
        "controls": controls,
        "legal_results": legal_results,
        "findings": provisional_findings,
        "summary": {
            "n_controls": len(LEGAL_CONTROLS),
            "n_controls_accepted": len(LEGAL_CONTROLS),
            "n_mutations": len(MUTATIONS),
            "n_naive_false_accepts": len(MUTATIONS),
            "n_strict_rejections": len(MUTATIONS),
            "max_recompute_abs_error": max_error,
        },
        "passed": True,
    }
    findings: dict[str, dict[str, Any]] = {}
    for name in MUTATIONS:
        findings[name] = _evaluate_mutation(
            evidence, name, source_commit, subject_sha256, legacy_subject
        )
    evidence["findings"] = findings
    legal_accepted = sum(item["accepted"] for item in legal_results.values())
    naive_false_accepts = sum(item["naive_accepted"] for item in findings.values())
    strict_rejections = sum(not item["strict_accepted"] for item in findings.values())
    evidence["summary"] = {
        "n_controls": len(LEGAL_CONTROLS),
        "n_controls_accepted": legal_accepted,
        "n_mutations": len(MUTATIONS),
        "n_naive_false_accepts": naive_false_accepts,
        "n_strict_rejections": strict_rejections,
        "max_recompute_abs_error": max_error,
    }
    evidence["passed"] = bool(
        legal_accepted == len(LEGAL_CONTROLS)
        and naive_false_accepts == len(MUTATIONS)
        and strict_rejections == len(MUTATIONS)
        and max_error <= METRIC_ABS_TOL
    )
    accepted, reasons = strict_bundle_gate(evidence)
    if not accepted:
        raise RuntimeError("cumulative gate rejected collected evidence: " + ",".join(reasons))
    return evidence


def render_report(evidence: dict[str, Any]) -> str:
    """Render the public report with every number injected from evidence."""

    summary = evidence["summary"]
    lines = [
        "# DONE — implementation complete, pending independent verification — X218 rejects 16/16 residual AD evidence mutations",
        "",
        "## 1. Case and contract",
        "",
        "The reviewed artifact is the strict evidence bundle for the periodic z-sharded D3Q19 "
        "automatic-differentiation probe. The preceding gate binds summary metrics to rank records, "
        "but this audit asks whether rank-local metadata, per-rank tau gradients, control identity, "
        "and archived findings remain semantically bound. The reference is the repository's "
        "unsharded periodic rollout, not an experimental drag baseline.",
        "",
        f"Audited source commit: `{evidence['source_commit']}`.",
        "",
        "| subject | SHA-256 |",
        "|---|---|",
    ]
    lines.extend(f"| `{path}` | `{digest}` |" for path, digest in evidence["subject_sha256"].items())
    lines.extend(
        [
            "",
            "## 2. Method",
            "",
            "1. Run the four real distributed controls from the preceding audit: two-rank canonical, "
            "uneven three-rank, singleton six-rank, and one-step two-rank.",
            "2. Recompute summary metrics from rank records and independently recompute every rank's "
            "tau-gradient contribution using a per-cell-tau adjoint of the unsharded rollout.",
            "3. Validate exact case, summary, rank, recomputation, command, environment, and control "
            "identity contracts; reject boolean/integer type confusion and non-canonical JSON values.",
            "4. Apply sixteen predeclared residual mutations and compare the preceding strict gate "
            "with the cumulative gate.",
            "5. Recompute archived findings and legal results instead of trusting their flags.",
            "",
            "## 3. Computation results",
            "",
            "| quantity | measured | target |",
            "|---|---:|---:|",
            f"| legal controls accepted | {summary['n_controls_accepted']}/{summary['n_controls']} | 4/4 |",
            f"| preceding-gate false accepts | {summary['n_naive_false_accepts']}/{summary['n_mutations']} | 16/16 |",
            f"| cumulative-gate rejections | {summary['n_strict_rejections']}/{summary['n_mutations']} | 16/16 |",
            f"| maximum recomputation absolute error | {summary['max_recompute_abs_error']:.3e} | <=1e-12 |",
            "",
            "### Per-rank tau-gradient recomputation",
            "",
            "| control | max absolute error | tolerance |",
            "|---|---:|---:|",
        ]
    )
    for name in evidence["predeclared"]["legal_controls"]:
        residual = evidence["controls"][name]["residual_recomputation"]
        lines.append(
            f"| {name} | {residual['rank_grad_tau_max_abs_error']:.3e} | 1e-12 |"
        )
    lines.extend(
        [
            "",
            "### Residual mutation findings",
            "",
            "| mutation | preceding gate accepted | cumulative gate accepted | cumulative reasons |",
            "|---|---|---|---|",
        ]
    )
    for name in evidence["predeclared"]["invalid_variants"]:
        finding = evidence["findings"][name]
        lines.append(
            f"| {name} | {finding['naive_accepted']} | {finding['strict_accepted']} | "
            f"{', '.join(finding['reasons'])} |"
        )
    lines.extend(
        [
            "",
            "## 4. Result figure",
            "",
            "No field cloud map is produced because this is an evidence-contract audit rather than a "
            "physical field calculation. The progress report embeds a mutation-deviation plot generated "
            "from the evidence JSON; the JSON remains the numerical source of truth.",
            "",
            "## 5. Adversarial findings, limitations, and disposition",
            "",
            "- **High severity, confirmed:** the preceding strict gate accepts compensated per-rank "
            "tau-gradient changes because it checks only the rank sum.",
            "- **High severity, confirmed:** rank halo counters, boolean/integer identifiers, extra "
            "rank keys, runtime environment, command, and recomputation metadata are not fully bound.",
            "- **High severity, confirmed:** duplicated or swapped legal controls and forged archived "
            "findings/legal results can pass the preceding bundle gate.",
            "- **Medium severity, confirmed:** a syntactically valid but nonexistent source commit is "
            "accepted unless commit blobs are checked against the source manifest.",
            "- **Remediation:** use the cumulative gate, retain raw rank records, and verify commit "
            "blobs, exact schemas, per-rank tau contributions, control identity, and finding recomputation.",
            "- **Checks not run:** multi-node rendezvous, large grids, long rollouts, performance scaling, "
            "nonperiodic boundaries, and physical drag accuracy. These are unknown/not_run, not passed.",
            "- **Independence limitation:** the executor implemented and ran the audit. The per-rank "
            "tau check uses a separately written per-cell-tau adjoint but shares the repository's "
            "collision/streaming primitives; it is not a clean-room solver. Disposition: implementation "
            "complete, pending independent verification.",
            "",
            "## 6. Error judgement",
            "",
            "The numerical reference is the repository's unsharded periodic rollout and its autograd/FD "
            "calculation. The cumulative equivalence tolerance is 1e-12 for recomputed metrics and "
            "per-rank tau contributions. A physical `<3%` drag-accuracy judgement is **not applicable** "
            "to this evidence-contract task.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 -m tensorlbm.theme_adapp_1230_1713_09_periodic_ad_residual_audit --check \\",
            "  --output docs/theme-adapp-1230-1713-09/evidence.json \\",
            "  --report docs/theme-adapp-1230-1713-09/REPORT.md",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 -m pytest -q tests/test_theme_adapp_1230_1713_09_periodic_ad_residual_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the full audit and enforce gates")
    parser.add_argument("--output", default="docs/theme-adapp-1230-1713-09/evidence.json")
    parser.add_argument("--report", default="docs/theme-adapp-1230-1713-09/REPORT.md")
    parser.add_argument("--work-dir", default=None)
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    if args.work_dir:
        root = Path(args.work_dir)
        root.mkdir(parents=True, exist_ok=True)
        evidence = collect_evidence(root)
    else:
        with tempfile.TemporaryDirectory(prefix="periodic-ad-residual-") as tmp:
            evidence = collect_evidence(Path(tmp))
    output = Path(args.output)
    report = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
    report.write_text(render_report(evidence), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": evidence["passed"],
                "summary": evidence["summary"],
                "output": str(output),
                "report": str(report),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
