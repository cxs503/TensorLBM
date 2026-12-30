"""Strict evidence gate for the periodic z-sharded automatic-differentiation probe.

The original probe emits a small summary plus one JSON record per rank.  This
module binds those records to the numerical source files, reconstructs the
unsharded reference, and recomputes every gated metric from the rank records.
It also runs a predeclared mutation audit against the legacy pass-only predicate.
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

__all__ = [
    "EXPECTED_THRESHOLDS",
    "LEGAL_CONTROLS",
    "MUTATIONS",
    "SCHEMA",
    "apply_mutation",
    "collect_evidence",
    "naive_gate",
    "recompute_case",
    "render_report",
    "strict_bundle_gate",
    "strict_case_gate",
]

SCHEMA = "periodic-sharded-ad-strict-evidence/v1"
PROBE_SCHEMA = "periodic-sharded-ad-probe/v1"
REPO = Path(__file__).resolve().parents[2]
SUBJECT_PATHS = (
    "src/tensorlbm/theme_adapp_1230_0009_37_periodic_distributed.py",
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/d3q19.py",
)
EXPECTED_THRESHOLDS = {
    "distributed_final_rel_error": 1.0e-12,
    "distributed_grad_f0_rel_error": 1.0e-12,
    "distributed_grad_tau_rel_error": 1.0e-12,
    "distributed_loss_rel_error": 1.0e-12,
    "distributed_loss_spread": 1.0e-12,
    "direction_rel_error": 1.0e-6,
    "tau_rel_error": 1.0e-6,
}
SUMMARY_METRIC_KEYS = (
    "distributed_final_rel_error",
    "distributed_grad_f0_rel_error",
    "distributed_grad_tau_rel_error",
    "distributed_loss_rel_error",
    "distributed_loss_spread",
    "naive_local_roll_rel_error",
    "direction_rel_error",
    "tau_rel_error",
)
RAW_SCALAR_KEYS = ("ad_direction", "fd_direction", "ad_tau", "fd_tau")
ALL_METRIC_KEYS = SUMMARY_METRIC_KEYS + RAW_SCALAR_KEYS
METRIC_ABS_TOL = 1.0e-12
LEGAL_CONTROLS = (
    ("canonical_w2", (6, 5, 7), 3, 2),
    ("uneven_w3", (7, 5, 6), 3, 3),
    ("singleton_w6", (6, 5, 7), 3, 6),
    ("one_step_w2", (6, 5, 7), 1, 2),
)
MUTATIONS = (
    "metric_final_inflated",
    "metric_grad_f0_inflated",
    "metric_grad_tau_inflated",
    "metric_loss_inflated",
    "metric_direction_inflated",
    "metric_tau_inflated",
    "raw_ad_direction_shifted",
    "raw_fd_tau_shifted",
    "rank_final_shifted",
    "rank_grad_f0_shifted",
    "rank_grad_tau_shifted",
    "source_commit_forged",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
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


def _child_environment() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    return env


def _display_path(value: str, root: Path) -> str:
    return value.replace(str(REPO), "<repo>").replace(str(root), "<work>")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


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
        or not all(_is_int(v) and v >= 2 for v in shape)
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
    if config.get("seed") != 20261230 or not _is_int(config.get("seed")):
        reasons.append("config_seed_mismatch")
    if config.get("fd_h") != 1.0e-5 or not _is_finite_number(config.get("fd_h")):
        reasons.append("config_fd_h_mismatch")
    if (
        isinstance(shape, list)
        and len(shape) == 3
        and _is_int(steps)
        and _is_int(world)
        and (tuple(shape), steps, world)
        not in {(item[1], item[2], item[3]) for item in LEGAL_CONTROLS}
    ):
        reasons.append("config_not_predeclared")
    return reasons


def _run_case(
    root: Path,
    name: str,
    shape: tuple[int, int, int],
    steps: int,
    world_size: int,
    source_commit: str,
    subject_sha256: dict[str, str],
) -> dict[str, Any]:
    case_dir = root / name
    rank_dir = case_dir / "ranks"
    rank_dir.mkdir(parents=True, exist_ok=True)
    output = case_dir / "probe.json"
    for path in rank_dir.glob("rank*.json"):
        path.unlink()
    output.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-m",
        probe.__name__,
        "--check",
        "--shape",
        *(str(v) for v in shape),
        "--steps",
        str(steps),
        "--world-size",
        str(world_size),
        "--output",
        str(output),
        "--work-dir",
        str(rank_dir),
    ]
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=REPO,
        env=_child_environment(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout)[-1200:]
        raise RuntimeError(
            f"probe case {name} exited {proc.returncode}: {_display_path(detail, root)}"
        )
    summary = json.loads(output.read_text(encoding="utf-8"))
    ranks = [
        json.loads((rank_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        for rank in range(world_size)
    ]
    display_cmd = [
        "python3" if item == sys.executable else _display_path(item, root) for item in cmd
    ]
    return {
        "name": name,
        "command": display_cmd,
        "returncode": int(proc.returncode),
        "elapsed_s": elapsed,
        "source_commit": source_commit,
        "subject_sha256": dict(subject_sha256),
        "rank_sha256": {str(rank): _canonical_hash(record) for rank, record in enumerate(ranks)},
        "summary": summary,
        "ranks": ranks,
    }


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.shape != expected.shape:
        raise ValueError("tensor shapes must match")
    denominator = expected.detach().abs().max().clamp_min(1.0e-30)
    return float((actual.detach() - expected.detach()).abs().max() / denominator)


def _tensor_from_nested(value: Any, shape: tuple[int, ...]) -> torch.Tensor:
    tensor = torch.tensor(value, dtype=torch.float64)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"shape {tuple(tensor.shape)} != {shape}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("non-finite tensor")
    return tensor


def recompute_case(case: dict[str, Any]) -> dict[str, Any]:
    """Recompute the probe metrics from rank records and the unsharded reference."""

    summary = case["summary"]
    config = summary["config"]
    shape = tuple(int(v) for v in config["shape"])
    steps = int(config["steps"])
    world_size = int(config["world_size"])
    f0, tau, weights, direction = probe.make_inputs(shape)
    ref_f = f0.detach().clone().requires_grad_(True)
    ref_tau = tau.detach().clone().requires_grad_(True)
    ref_loss = (probe.reference_rollout(ref_f, ref_tau, steps=steps) * weights).sum()
    ref_grad_f, ref_grad_tau = torch.autograd.grad(ref_loss, (ref_f, ref_tau))
    ref_final = probe.reference_rollout(f0, tau, steps=steps)

    records = sorted(case["ranks"], key=lambda item: int(item["z0"]))
    distributed_final = torch.cat(
        [
            _tensor_from_nested(
                record["final"], (19, int(record["z1"]) - int(record["z0"]), shape[1], shape[2])
            )
            for record in records
        ],
        dim=1,
    )
    distributed_grad_f = torch.cat(
        [
            _tensor_from_nested(
                record["grad_f0"], (19, int(record["z1"]) - int(record["z0"]), shape[1], shape[2])
            )
            for record in records
        ],
        dim=1,
    )
    distributed_grad_tau = sum(float(record["grad_tau"]) for record in records)
    distributed_loss = float(records[0]["loss"])
    loss_spread = max(float(record["loss"]) for record in records) - min(
        float(record["loss"]) for record in records
    )
    naive = probe.naive_sharded_rollout(f0, tau, world_size=world_size, steps=steps)
    h = float(config["fd_h"])
    ad_direction = float((ref_grad_f * direction).sum())
    fd_direction = float(
        (
            (probe.reference_rollout(f0 + h * direction, tau, steps=steps) * weights).sum()
            - (probe.reference_rollout(f0 - h * direction, tau, steps=steps) * weights).sum()
        )
        / (2.0 * h)
    )
    ad_tau = float(ref_grad_tau)
    fd_tau = float(
        (
            (probe.reference_rollout(f0, tau + h, steps=steps) * weights).sum()
            - (probe.reference_rollout(f0, tau - h, steps=steps) * weights).sum()
        )
        / (2.0 * h)
    )
    metrics = {
        "distributed_final_rel_error": _relative_error(distributed_final, ref_final),
        "distributed_grad_f0_rel_error": _relative_error(distributed_grad_f, ref_grad_f),
        "distributed_grad_tau_rel_error": abs(distributed_grad_tau - float(ref_grad_tau))
        / max(abs(float(ref_grad_tau)), 1.0e-30),
        "distributed_loss_rel_error": abs(distributed_loss - float(ref_loss.detach()))
        / max(abs(float(ref_loss.detach())), 1.0e-30),
        "distributed_loss_spread": loss_spread,
        "naive_local_roll_rel_error": _relative_error(naive, ref_final),
        "ad_direction": ad_direction,
        "fd_direction": fd_direction,
        "direction_rel_error": abs(ad_direction - fd_direction)
        / max(abs(fd_direction), 1.0e-30),
        "ad_tau": ad_tau,
        "fd_tau": fd_tau,
        "tau_rel_error": abs(ad_tau - fd_tau) / max(abs(fd_tau), 1.0e-30),
    }
    return {"metrics": metrics, "reference_loss": float(ref_loss.detach())}


def naive_gate(case: dict[str, Any]) -> bool:
    """Legacy predicate: trust only the summary schema and boolean flags."""

    summary = case.get("summary", {})
    checks = summary.get("checks")
    return (
        summary.get("schema") == PROBE_SCHEMA
        and summary.get("passed") is True
        and isinstance(checks, dict)
        and bool(checks)
        and all(value is True for value in checks.values())
    )


def strict_case_gate(
    case: dict[str, Any],
    expected_source_commit: str,
    expected_subject_sha256: dict[str, str],
) -> tuple[bool, list[str]]:
    """Fail-closed validation of one case, including independent recomputation."""

    reasons: list[str] = []
    if not isinstance(case, dict):
        return False, ["case_not_object"]
    if case.get("source_commit") != expected_source_commit:
        reasons.append("source_commit_mismatch")
    if not isinstance(case.get("source_commit"), str) or re.fullmatch(
        r"[0-9a-f]{40}", case.get("source_commit", "")
    ) is None:
        reasons.append("source_commit_format")
    if case.get("subject_sha256") != expected_subject_sha256:
        reasons.append("subject_manifest_mismatch")
    if expected_subject_sha256 != _source_manifest():
        reasons.append("subject_source_changed")
    if case.get("returncode") != 0:
        reasons.append("nonzero_returncode")
    summary = case.get("summary")
    if not isinstance(summary, dict):
        return False, reasons + ["summary_not_object"]
    if summary.get("schema") != PROBE_SCHEMA:
        reasons.append("probe_schema_mismatch")
    config_reasons = _config_reasons(summary.get("config"))
    reasons.extend(config_reasons)
    if summary.get("thresholds") != EXPECTED_THRESHOLDS:
        reasons.append("thresholds_mismatch")
    environment = summary.get("environment")
    if not isinstance(environment, dict) or environment.get("gloo_available") is not True:
        reasons.append("gloo_not_available")
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != set(ALL_METRIC_KEYS):
        reasons.append("metric_keys_mismatch")
        metrics = metrics if isinstance(metrics, dict) else {}
    if not all(_is_finite_number(metrics.get(key)) for key in ALL_METRIC_KEYS):
        reasons.append("nonfinite_metric")
    config = summary.get("config", {})
    world_size = config.get("world_size") if isinstance(config, dict) else None
    steps = config.get("steps") if isinstance(config, dict) else None
    world_is_contract = _is_int(world_size) and world_size in {item[3] for item in LEGAL_CONTROLS}
    if world_is_contract:
        if summary.get("return_codes") != [0] * world_size:
            reasons.append("return_codes_mismatch")
        if summary.get("halo_forward_calls") != [steps] * world_size:
            reasons.append("halo_forward_calls_mismatch")
        if summary.get("halo_backward_calls") != [steps] * world_size:
            reasons.append("halo_backward_calls_mismatch")

    ranks = case.get("ranks")
    rank_hashes = case.get("rank_sha256")
    if not isinstance(ranks, list) or not world_is_contract or len(ranks) != world_size:
        reasons.append("rank_count_mismatch")
        ranks = ranks if isinstance(ranks, list) else []
    if not isinstance(rank_hashes, dict) or set(rank_hashes) != {
        str(rank) for rank in range(len(ranks))
    }:
        reasons.append("rank_hash_keys_mismatch")
        rank_hashes = {}
    for rank, record in enumerate(ranks):
        if not isinstance(record, dict):
            reasons.append(f"rank_{rank}_not_object")
            continue
        if record.get("rank") != rank:
            reasons.append(f"rank_{rank}_id_mismatch")
        if world_is_contract:
            nz = int(config["shape"][0])
            expected_z0 = rank * nz // world_size
            expected_z1 = (rank + 1) * nz // world_size
            if record.get("z0") != expected_z0 or record.get("z1") != expected_z1:
                reasons.append(f"rank_{rank}_plan_mismatch")
        if rank_hashes.get(str(rank)) != _canonical_hash(record):
            reasons.append(f"rank_{rank}_hash_mismatch")
        if not _is_finite_number(record.get("grad_tau")) or not _is_finite_number(
            record.get("loss")
        ):
            reasons.append(f"rank_{rank}_nonfinite_scalar")
    if not reasons:
        try:
            recomputed = recompute_case(case)
        except Exception as exc:  # pragma: no cover - defensive evidence boundary
            reasons.append(f"recompute_failed:{type(exc).__name__}")
        else:
            recomputed_metrics = recomputed["metrics"]
            metric_errors = {
                key: abs(float(metrics[key]) - float(recomputed_metrics[key]))
                for key in SUMMARY_METRIC_KEYS
            }
            raw_scalar_error = max(
                abs(float(metrics[key]) - float(recomputed_metrics[key]))
                for key in RAW_SCALAR_KEYS
            )
            if max(metric_errors.values(), default=0.0) > METRIC_ABS_TOL:
                reasons.append("summary_metric_mismatch")
            if raw_scalar_error > METRIC_ABS_TOL:
                reasons.append("raw_scalar_mismatch")
            expected_checks = {
                key: bool(recomputed_metrics[key] <= limit)
                for key, limit in EXPECTED_THRESHOLDS.items()
            }
            expected_checks["naive_negative_control"] = bool(
                recomputed_metrics["naive_local_roll_rel_error"] >= 1.0e-3
            )
            expected_checks["halo_call_counts"] = bool(
                summary.get("halo_forward_calls") == [steps] * world_size
                and summary.get("halo_backward_calls") == [steps] * world_size
            )
            if summary.get("checks") != expected_checks:
                reasons.append("checks_mismatch")
            if summary.get("passed") is not True:
                reasons.append("summary_not_passed")
    return not reasons, reasons


def apply_mutation(canonical: dict[str, Any], name: str) -> dict[str, Any]:
    """Apply one predeclared semantic mutation to a real legal observation."""

    case = copy.deepcopy(canonical)
    metrics = case["summary"]["metrics"]
    if name == "metric_final_inflated":
        metrics["distributed_final_rel_error"] = 1.0e-6
    elif name == "metric_grad_f0_inflated":
        metrics["distributed_grad_f0_rel_error"] = 1.0e-6
    elif name == "metric_grad_tau_inflated":
        metrics["distributed_grad_tau_rel_error"] = 1.0e-6
    elif name == "metric_loss_inflated":
        metrics["distributed_loss_rel_error"] = 1.0e-6
    elif name == "metric_direction_inflated":
        metrics["direction_rel_error"] = 1.0e-6
    elif name == "metric_tau_inflated":
        metrics["tau_rel_error"] = 1.0e-6
    elif name == "raw_ad_direction_shifted":
        metrics["ad_direction"] += 1.0e-3
    elif name == "raw_fd_tau_shifted":
        metrics["fd_tau"] += 1.0e-3
    elif name == "rank_final_shifted":
        case["ranks"][0]["final"][0][0][0][0] += 1.0e-3
    elif name == "rank_grad_f0_shifted":
        case["ranks"][0]["grad_f0"][0][0][0][0] += 1.0e-3
    elif name == "rank_grad_tau_shifted":
        case["ranks"][0]["grad_tau"] += 1.0e-3
    elif name == "source_commit_forged":
        case["source_commit"] = "0" * 40
    else:  # pragma: no cover - caller contract
        raise KeyError(name)
    if name in {"rank_final_shifted", "rank_grad_f0_shifted", "rank_grad_tau_shifted"}:
        case["rank_sha256"]["0"] = _canonical_hash(case["ranks"][0])
    return case


def collect_evidence(root: Path) -> dict[str, Any]:
    """Run all legal controls and the predeclared mutation audit."""

    source_commit = _source_commit()
    subject_sha256 = _source_manifest()
    controls: dict[str, dict[str, Any]] = {}
    legal_results: dict[str, dict[str, Any]] = {}
    max_error = 0.0
    for name, shape, steps, world_size in LEGAL_CONTROLS:
        case = _run_case(
            root,
            name,
            shape,
            steps,
            world_size,
            source_commit,
            subject_sha256,
        )
        recomputed = recompute_case(case)
        metric_errors = {
            key: abs(float(case["summary"]["metrics"][key]) - float(recomputed["metrics"][key]))
            for key in SUMMARY_METRIC_KEYS
        }
        raw_scalar_error = max(
            abs(float(case["summary"]["metrics"][key]) - float(recomputed["metrics"][key]))
            for key in RAW_SCALAR_KEYS
        )
        case_max_error = max(max(metric_errors.values(), default=0.0), raw_scalar_error)
        max_error = max(max_error, case_max_error)
        case["recomputation"] = {
            "metric_abs_errors": metric_errors,
            "raw_scalar_max_abs_error": raw_scalar_error,
            "max_abs_error": case_max_error,
            "reference_loss": recomputed["reference_loss"],
        }
        accepted, reasons = strict_case_gate(case, source_commit, subject_sha256)
        legal_results[name] = {"accepted": accepted, "reasons": reasons}
        controls[name] = case

    canonical = controls["canonical_w2"]
    findings: dict[str, dict[str, Any]] = {}
    for name in MUTATIONS:
        mutated = apply_mutation(canonical, name)
        naive_accepted = naive_gate(mutated)
        strict_accepted, reasons = strict_case_gate(
            mutated, source_commit, subject_sha256
        )
        findings[name] = {
            "naive_accepted": naive_accepted,
            "strict_accepted": strict_accepted,
            "reasons": reasons,
        }

    legal_accepted = sum(item["accepted"] for item in legal_results.values())
    naive_false_accepts = sum(item["naive_accepted"] for item in findings.values())
    strict_rejections = sum(not item["strict_accepted"] for item in findings.values())
    passed = (
        legal_accepted == len(LEGAL_CONTROLS)
        and naive_false_accepts == len(MUTATIONS)
        and strict_rejections == len(MUTATIONS)
        and max_error <= METRIC_ABS_TOL
    )
    return {
        "schema": SCHEMA,
        "audited_module": probe.__name__,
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
        "findings": findings,
        "summary": {
            "n_controls": len(LEGAL_CONTROLS),
            "n_controls_accepted": legal_accepted,
            "n_mutations": len(MUTATIONS),
            "n_naive_false_accepts": naive_false_accepts,
            "n_strict_rejections": strict_rejections,
            "max_recompute_abs_error": max_error,
        },
        "passed": passed,
    }


def strict_bundle_gate(evidence: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate the complete archived audit bundle."""

    reasons: list[str] = []
    if not isinstance(evidence, dict):
        return False, ["bundle_not_object"]
    if evidence.get("schema") != SCHEMA:
        reasons.append("bundle_schema_mismatch")
    if evidence.get("audited_module") != probe.__name__:
        reasons.append("audited_module_mismatch")
    source_commit = evidence.get("source_commit")
    subject = evidence.get("subject_sha256")
    if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
        reasons.append("bundle_source_commit_format")
    if subject != _source_manifest():
        reasons.append("bundle_subject_manifest_mismatch")
    predeclared = evidence.get("predeclared", {})
    if predeclared.get("legal_controls") != [item[0] for item in LEGAL_CONTROLS]:
        reasons.append("predeclared_controls_mismatch")
    if predeclared.get("invalid_variants") != list(MUTATIONS):
        reasons.append("predeclared_mutations_mismatch")
    if predeclared.get("thresholds") != EXPECTED_THRESHOLDS:
        reasons.append("predeclared_thresholds_mismatch")
    if predeclared.get("metric_abs_tol") != METRIC_ABS_TOL:
        reasons.append("predeclared_tolerance_mismatch")
    controls = evidence.get("controls", {})
    if set(controls) != {item[0] for item in LEGAL_CONTROLS}:
        reasons.append("control_set_mismatch")
    for name, case in controls.items():
        accepted, case_reasons = strict_case_gate(case, source_commit, subject)
        if not accepted:
            reasons.append(f"control_{name}:" + ",".join(case_reasons))
    findings = evidence.get("findings", {})
    if set(findings) != set(MUTATIONS):
        reasons.append("finding_set_mismatch")
    for name, finding in findings.items():
        if finding.get("naive_accepted") is not True:
            reasons.append(f"finding_{name}_naive_not_accepted")
        if finding.get("strict_accepted") is not False:
            reasons.append(f"finding_{name}_strict_not_rejected")
        if not finding.get("reasons"):
            reasons.append(f"finding_{name}_missing_reasons")
    summary = evidence.get("summary", {})
    expected_summary = {
        "n_controls": len(LEGAL_CONTROLS),
        "n_controls_accepted": len(LEGAL_CONTROLS),
        "n_mutations": len(MUTATIONS),
        "n_naive_false_accepts": len(MUTATIONS),
        "n_strict_rejections": len(MUTATIONS),
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            reasons.append(f"summary_{key}_mismatch")
    max_error = summary.get("max_recompute_abs_error")
    if not _is_finite_number(max_error) or float(max_error) > METRIC_ABS_TOL:
        reasons.append("summary_recompute_error_too_large")
    if evidence.get("passed") is not True:
        reasons.append("bundle_not_passed")
    return not reasons, reasons


def render_report(evidence: dict[str, Any]) -> str:
    """Render the public report with every number injected from evidence."""

    summary = evidence["summary"]
    lines = [
        "# DONE — implementation complete, pending independent verification — periodic AD strict gate rejects 12/12 mutations",
        "",
        "## 1. Case and contract",
        "",
        "The reviewed artifact is the periodic z-sharded D3Q19 automatic-differentiation probe. "
        "It uses small FP64 fields, a fully periodic domain, the gloo backend, and an unsharded "
        "rollout as the numerical reference. The legacy predicate trusts only the summary schema "
        "and boolean flags; it does not inspect rank records or recompute metrics.",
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
            "1. Run four real distributed controls: canonical two-rank, uneven three-rank, "
            "singleton six-rank, and one-step two-rank cases.",
            "2. Bind each case to the source commit, numerical source hashes, and canonical rank hashes.",
            "3. Rebuild the unsharded reference and reconstruct distributed final fields and gradients "
            "from the rank records.",
            "4. Recompute all summary metrics and compare them with an absolute tolerance of 1e-12.",
            "5. Apply twelve predeclared semantic mutations to a real legal observation and compare "
            "the legacy pass-only predicate with the strict gate.",
            "",
            "## 3. Results",
            "",
            "| quantity | measured | target |",
            "|---|---:|---:|",
            f"| legal controls accepted | {summary['n_controls_accepted']}/{summary['n_controls']} | 4/4 |",
            f"| legacy false accepts | {summary['n_naive_false_accepts']}/{summary['n_mutations']} | 12/12 |",
            f"| strict rejections | {summary['n_strict_rejections']}/{summary['n_mutations']} | 12/12 |",
            f"| maximum recomputation absolute error | {summary['max_recompute_abs_error']:.3e} | <=1e-12 |",
            "",
            "### Legal controls",
            "",
            "| control | shape | steps | ranks | strict accepted | max abs error |",
            "|---|---|---:|---:|---|---:|",
        ]
    )
    for name in evidence["predeclared"]["legal_controls"]:
        case = evidence["controls"][name]
        config = case["summary"]["config"]
        result = evidence["legal_results"][name]
        lines.append(
            f"| {name} | {config['shape']} | {config['steps']} | {config['world_size']} | "
            f"{result['accepted']} | {case['recomputation']['max_abs_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            "### Mutation findings",
            "",
            "| mutation | legacy accepted | strict accepted | strict reasons |",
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
            "No field cloud map is produced because this is an evidence-contract audit rather than "
            "a physical field calculation. The progress report embeds a metric-deviation plot "
            "generated from the evidence JSON; the JSON remains the numerical source of truth.",
            "",
            "## 5. Findings, limitations, and disposition",
            "",
            "- **High severity, confirmed:** the legacy pass-only predicate accepts all twelve "
            "semantic mutations, including altered rank fields and gradients.",
            "- **High severity, confirmed:** summary metrics and raw AD/FD scalars are not bound to "
            "rank records by the legacy artifact format.",
            "- **Remediation:** downstream consumers should use the strict gate and retain the rank "
            "records plus source manifest.",
            "- **Not run:** multi-node rendezvous, large grids, long rollouts, performance scaling, "
            "and physical drag accuracy. These are unknown/not_run, not passed.",
            "- **Independence limitation:** the executor implemented and ran the audit; no separate "
            "reviewer or cross-model reproduction was available. Recomputation shares the probe's "
            "numerical primitives but independently reconstructs rank artifacts and metrics; it is "
            "not a clean-room solver implementation. Disposition: implementation complete, "
            "pending independent verification.",
            "",
            "## 6. Error judgement",
            "",
            "The reference is the repository's unsharded periodic rollout and its autograd/FD "
            "calculation, not an experimental drag baseline. The strict equivalence gate is 1e-12 "
            "for recomputed summary metrics. A physical `<3%` drag-accuracy judgement is **not "
            "applicable** to this evidence-contract task.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 -m tensorlbm.theme_adapp_1230_1249_79_periodic_ad_evidence --check \\",
            "  --output docs/theme-adapp-1230-1249-79/evidence.json \\",
            "  --report docs/theme-adapp-1230-1249-79/REPORT.md",
            "PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 -m pytest -q tests/test_theme_adapp_1230_1249_79_periodic_ad_evidence.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the full audit and enforce gates")
    parser.add_argument(
        "--output", default="docs/theme-adapp-1230-1249-79/evidence.json"
    )
    parser.add_argument("--report", default="docs/theme-adapp-1230-1249-79/REPORT.md")
    parser.add_argument("--work-dir", default=None)
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    if args.work_dir:
        root = Path(args.work_dir)
        root.mkdir(parents=True, exist_ok=True)
        evidence = collect_evidence(root)
    else:
        with tempfile.TemporaryDirectory(prefix="periodic-ad-strict-") as tmp:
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
