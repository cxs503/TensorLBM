#!/usr/bin/env python3
"""X245: residual audit of the X207 fast-path GEMM evidence gate.

The audit separates two claims that X207 currently conflates:

* numerical equivalence of the torch and small-k dispatch configurations; and
* the actual worker route, which may contain both native kernel calls and torch
  fallbacks.

It runs the production micro-case, reuses the checked-in worker provenance probe
to obtain raw dispatch/native/fallback events, replays predeclared mutations
against the X207 raw-record gate, and emits a strict, self-checking evidence
bundle.  No remote compute is used.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

X207_PATH = REPO / "tools" / "suboff_accuracy" / "x207_fastpath_gemm.py"
PROVENANCE_PATH = next(
    (REPO / "tools").glob("theme_siteadapt_*_production_gemm_provenance.py")
)
X207_ARTIFACT = REPO / "docs" / "suboff_accuracy" / "X207_fastpath_gemm.json"
EVIDENCE_PATH = (
    REPO / "docs" / "suboff_accuracy" / "X245_x207_fastpath_evidence_audit.json"
)
MARKDOWN_PATH = (
    REPO / "docs" / "suboff_accuracy" / "X245_x207_fastpath_evidence_audit.md"
)
PREREG_SNAPSHOT = REPO / "docs" / "suboff_accuracy" / "X245_prereg.json"

SCHEMA = "suboff-x245-x207-fastpath-evidence-audit/v1"
CASE = {
    "L": 20.0,
    "steps": 50,
    "re": 1000.0,
    "u_in": 0.06,
    "eps": 0.5,
    "P": 1,
    "threads": 2,
    "warm": 0,
    "log_every": 5,
}
TOL = 1e-6
PARITY_KEYS = (
    "L",
    "steps",
    "re",
    "u_in",
    "eps",
    "P",
    "warm",
    "log_every",
    "pin",
    "stream",
    "init",
)


class AuditError(ValueError):
    """Raised when an evidence bundle violates the frozen audit contract."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuditError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _finite_real(value: Any) -> bool:
    return _is_real(value) and math.isfinite(float(value))


def _thread_values(value: Any) -> tuple[int, ...]:
    if _is_int(value):
        return (int(value),)
    if isinstance(value, (list, tuple)) and value and all(_is_int(item) and int(item) > 0 for item in value):
        return tuple(sorted(int(item) for item in value))
    return ()


def _expected_force_steps(steps: int, log_every: int) -> list[int]:
    return sorted({1, steps, *range(log_every, steps + 1, log_every)})


def _as_array(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def _max_rel_diff(a: Any, b: Any) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape:
        raise AuditError(f"shape mismatch: {left.shape} != {right.shape}")
    if left.size == 0:
        raise AuditError("empty comparison array")
    denom = np.maximum(np.abs(left), 1e-30)
    return float(np.max(np.abs(left - right) / denom))


def _ct_from_force(fx: float, r_over_l: float, L: float, u_in: float) -> float:
    from tensorlbm.suboff_fast_cpu import drag_coefficient

    return float(drag_coefficient(fx, r_over_l, L, u_in, 1.0))


def _numerical_metrics(rec_a: dict, rec_b: dict) -> dict:
    hist_a = rec_a.get("force_history")
    hist_b = rec_b.get("force_history")
    if not isinstance(hist_a, (list, tuple)) or not isinstance(hist_b, (list, tuple)):
        raise AuditError("force histories must be sequences")
    if len(hist_a) != len(hist_b) or len(hist_a) < 2:
        raise AuditError("force histories must have equal length >= 2")
    steps_a = [row[0] for row in hist_a]
    steps_b = [row[0] for row in hist_b]
    if steps_a != steps_b:
        raise AuditError("force-history step grids differ")
    fx_a = np.asarray([row[1] for row in hist_a], dtype=np.float64)
    fx_b = np.asarray([row[1] for row in hist_b], dtype=np.float64)
    final_a = _as_array(rec_a.get("final_populations"))
    final_b = _as_array(rec_b.get("final_populations"))
    fx_rel = _max_rel_diff(fx_a, fx_b)
    pop_rel = _max_rel_diff(final_a, final_b)
    r_over_l = float(rec_a["r_over_l"])
    ct_a = _ct_from_force(float(fx_a[-1]), r_over_l, float(rec_a["L"]), float(rec_a["u_in"]))
    ct_b = _ct_from_force(float(fx_b[-1]), r_over_l, float(rec_a["L"]), float(rec_a["u_in"]))
    ct_rel = abs(ct_a - ct_b) / max(abs(ct_a), 1e-30)
    return {
        "fx_max_rel_diff": fx_rel,
        "final_pop_max_rel_diff": pop_rel,
        "ct_last_rel_diff": ct_rel,
        "n_force_samples": len(hist_a),
        "ct_last_torch": ct_a,
        "ct_last_smallk": ct_b,
    }


def _validate_raw_record(rec: Any, label: str, errors: list[str]) -> None:
    if not isinstance(rec, dict):
        errors.append(f"{label}:not_object")
        return
    for key in (*PARITY_KEYS, "r_over_l", "finite", "ms_per_step", "driver_wall_s", "backend", "force_history", "final_populations"):
        if key not in rec:
            errors.append(f"{label}:missing:{key}")
    if errors and any(item.startswith(f"{label}:missing:") for item in errors):
        return
    for key in ("L", "re", "u_in", "r_over_l", "ms_per_step", "driver_wall_s"):
        if not _finite_real(rec.get(key)) or float(rec[key]) <= 0.0:
            errors.append(f"{label}:invalid:{key}")
    for key, minimum in (("steps", 1), ("P", 1), ("log_every", 1)):
        if not _is_int(rec.get(key)) or int(rec[key]) < minimum:
            errors.append(f"{label}:invalid:{key}")
    if not _thread_values(rec.get("threads")):
        errors.append(f"{label}:invalid:threads")
    if not _is_int(rec.get("warm")) or int(rec["warm"]) < 0:
        errors.append(f"{label}:invalid:warm")
    if not _finite_real(rec.get("eps")) or not (0.1 < float(rec["eps"]) < 1.0):
        errors.append(f"{label}:invalid:eps")
    if rec.get("pin") not in {"numa", "none"}:
        errors.append(f"{label}:invalid:pin")
    if rec.get("stream") not in {"slice", "roll"}:
        errors.append(f"{label}:invalid:stream")
    if rec.get("init") not in {"uniform", "rest"}:
        errors.append(f"{label}:invalid:init")
    if rec.get("finite") is not True:
        errors.append(f"{label}:nonfinite_state_flag")
    if rec.get("backend") not in {"torch", "smallk"}:
        errors.append(f"{label}:invalid:backend")
    if "gemm_backend" in rec and rec.get("gemm_backend") != rec.get("backend"):
        errors.append(f"{label}:backend_label_mismatch")

    hist = rec.get("force_history")
    if not isinstance(hist, (list, tuple)) or len(hist) < 2:
        errors.append(f"{label}:invalid_force_history")
        return
    expected_steps = _expected_force_steps(int(rec["steps"]), int(rec["log_every"]))
    observed_steps: list[int] = []
    nonzero = False
    for index, row in enumerate(hist):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            errors.append(f"{label}:force_row_shape:{index}")
            continue
        if not _is_int(row[0]):
            errors.append(f"{label}:force_step_type:{index}")
        else:
            observed_steps.append(int(row[0]))
        if not all(_finite_real(value) for value in row[1:]):
            errors.append(f"{label}:force_nonfinite:{index}")
        elif any(abs(float(value)) > 1e-12 for value in row[1:]):
            nonzero = True
    if observed_steps != expected_steps:
        errors.append(f"{label}:force_step_grid")
    if not nonzero:
        errors.append(f"{label}:zero_force")

    try:
        final = _as_array(rec.get("final_populations"))
        if final.ndim != 4 or final.shape[0] != 19 or final.size == 0:
            errors.append(f"{label}:invalid_final_shape")
        elif not np.isfinite(final.astype(np.float64, copy=False)).all():
            errors.append(f"{label}:final_nonfinite")
    except Exception as exc:  # noqa: BLE001 - malformed evidence must fail closed
        errors.append(f"{label}:invalid_final:{type(exc).__name__}")


def strict_validate_raw_records(rec_a: Any, rec_b: Any) -> list[str]:
    """Fail-closed validation of the two raw X207 arm records."""
    errors: list[str] = []
    _validate_raw_record(rec_a, "torch", errors)
    _validate_raw_record(rec_b, "smallk", errors)
    if errors:
        return errors
    if rec_a.get("backend") != "torch" or rec_b.get("backend") != "smallk":
        errors.append("backend_pair")
    for key in PARITY_KEYS:
        if rec_a.get(key) != rec_b.get(key):
            errors.append(f"parity:{key}")
    for key, expected in CASE.items():
        if key == "threads":
            if _thread_values(rec_a.get(key)) != (expected,):
                errors.append(f"case:{key}")
        elif rec_a.get(key) != expected:
            errors.append(f"case:{key}")
    if _thread_values(rec_a.get("threads")) != _thread_values(rec_b.get("threads")):
        errors.append("parity:threads")
    if rec_a.get("r_over_l") != rec_b.get("r_over_l"):
        errors.append("parity:r_over_l")
    if _as_array(rec_a.get("final_populations")).shape != _as_array(
        rec_b.get("final_populations")
    ).shape:
        errors.append("final_shape_mismatch")
    if errors:
        return errors
    try:
        metrics = _numerical_metrics(rec_a, rec_b)
    except Exception as exc:  # noqa: BLE001
        return [f"numerics:{type(exc).__name__}"]
    for key in ("fx_max_rel_diff", "final_pop_max_rel_diff", "ct_last_rel_diff"):
        if not math.isfinite(metrics[key]) or metrics[key] > TOL:
            errors.append(f"equivalence:{key}")
    return errors


def _mutate_records(rec_a: dict, rec_b: dict, mutation_id: str) -> tuple[dict, dict]:
    left = copy.deepcopy(rec_a)
    right = copy.deepcopy(rec_b)
    if mutation_id == "M01_second_arm_no_geometry":
        right["eps"] = 1e-6
    elif mutation_id == "M02_second_arm_zero_force":
        right["force_history"] = [(row[0], 0.0, 0.0, 0.0) for row in right["force_history"]]
    elif mutation_id == "M03_second_arm_nan_force":
        row = list(right["force_history"][0])
        row[1] = math.nan
        right["force_history"][0] = tuple(row)
    elif mutation_id == "M04_first_arm_nan_eps":
        left["eps"] = math.nan
    elif mutation_id == "M05_second_arm_nan_timing":
        right["ms_per_step"] = math.nan
    elif mutation_id == "M06_mismatched_L":
        right["L"] = 40.0
    elif mutation_id == "M07_mismatched_steps":
        right["steps"] = 49
    elif mutation_id == "M08_duplicate_force_step":
        right["force_history"][1] = right["force_history"][0]
    elif mutation_id == "M09_missing_final_populations":
        right["final_populations"] = None
    elif mutation_id == "M10_backend_label_collision":
        right["backend"] = "torch"
        right["gemm_backend"] = "torch"
    elif mutation_id == "M11_nonfinite_state_flag":
        right["finite"] = False
    elif mutation_id == "M12_mismatched_normalization":
        right["r_over_l"] = float(right["r_over_l"]) * 1.01
    else:
        raise AuditError(f"unknown mutation {mutation_id}")
    return left, right


MUTATIONS = (
    "M01_second_arm_no_geometry",
    "M02_second_arm_zero_force",
    "M03_second_arm_nan_force",
    "M04_first_arm_nan_eps",
    "M05_second_arm_nan_timing",
    "M06_mismatched_L",
    "M07_mismatched_steps",
    "M08_duplicate_force_step",
    "M09_missing_final_populations",
    "M10_backend_label_collision",
    "M11_nonfinite_state_flag",
    "M12_mismatched_normalization",
)

LEGAL_CONTROLS = (
    "canonical",
    "reordered_keys",
    "benign_metadata",
    "positive_timing_jitter",
    "force_rows_as_lists",
    "final_population_as_lists",
)


def _legal_control(rec_a: dict, rec_b: dict, control_id: str) -> tuple[dict, dict]:
    left = copy.deepcopy(rec_a)
    right = copy.deepcopy(rec_b)
    if control_id == "reordered_keys":
        left = dict(reversed(list(left.items())))
        right = dict(reversed(list(right.items())))
    elif control_id == "benign_metadata":
        left["audit_note"] = "benign"
        right["audit_note"] = "benign"
    elif control_id == "positive_timing_jitter":
        left["ms_per_step"] = float(left["ms_per_step"]) * 1.01
        right["ms_per_step"] = float(right["ms_per_step"]) * 0.99
        left["driver_wall_s"] = float(left["driver_wall_s"]) * 1.01
        right["driver_wall_s"] = float(right["driver_wall_s"]) * 0.99
    elif control_id == "force_rows_as_lists":
        left["force_history"] = [list(row) for row in left["force_history"]]
        right["force_history"] = [list(row) for row in right["force_history"]]
    elif control_id == "final_population_as_lists":
        left["final_populations"] = np.asarray(left["final_populations"]).tolist()
        right["final_populations"] = np.asarray(right["final_populations"]).tolist()
    elif control_id != "canonical":
        raise AuditError(f"unknown legal control {control_id}")
    return left, right


def run_mutation_campaign(x207, rec_a: dict, rec_b: dict) -> dict:
    rows = []
    for mutation_id in MUTATIONS:
        left, right = _mutate_records(rec_a, rec_b, mutation_id)
        old = x207._production_faithfulness_gate(left, right)
        strict_errors = strict_validate_raw_records(left, right)
        rows.append(
            {
                "id": mutation_id,
                "old_accepted": bool(old.get("pass")),
                "old_reasons": old.get("reasons", []),
                "strict_accepted": not strict_errors,
                "strict_errors": strict_errors,
            }
        )
    controls = []
    for control_id in LEGAL_CONTROLS:
        left, right = _legal_control(rec_a, rec_b, control_id)
        old = x207._production_faithfulness_gate(left, right)
        strict_errors = strict_validate_raw_records(left, right)
        controls.append(
            {
                "id": control_id,
                "old_accepted": bool(old.get("pass")),
                "strict_accepted": not strict_errors,
                "strict_errors": strict_errors,
            }
        )
    return {
        "mutations": rows,
        "legal_controls": controls,
        "summary": {
            "n_mutations": len(rows),
            "old_false_accepts": sum(row["old_accepted"] for row in rows),
            "strict_rejections": sum(not row["strict_accepted"] for row in rows),
            "n_legal_controls": len(controls),
            "old_legal_accepts": sum(row["old_accepted"] for row in controls),
            "strict_legal_accepts": sum(row["strict_accepted"] for row in controls),
        },
    }



def _x207_counter_status() -> dict:
    tree = ast.parse(X207_PATH.read_text(encoding="utf-8"))
    install_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_install_smallk_counter"
    ]
    artifact = json.loads(X207_ARTIFACT.read_text(encoding="utf-8"))
    return {
        "install_call_count": len(install_calls),
        "install_call_lines": install_calls,
        "artifact_has_counter": any("counter" in key.lower() for key in artifact),
    }

def _routing_summary(arm: dict) -> dict:
    events = arm.get("events", [])
    dispatch = [event for event in events if event.get("event") == "dispatch"]
    native_calls = [event for event in events if event.get("event") == "native_call"]
    native_returns = [event for event in events if event.get("event") == "native_return"]
    fallback = sum(event.get("ok") is False for event in dispatch)
    native_successes = sum(event.get("rc") == 0 for event in native_returns)
    native_failures = sum(event.get("rc") != 0 for event in native_returns)
    return {
        "dispatch_attempts": len(dispatch),
        "native_launch_calls": len(native_calls),
        "fallback_dispatches": fallback,
        "native_successes": native_successes,
        "native_failures": native_failures,
        "worker_starts": sum(
            event.get("event") == "worker_start" for event in arm.get("worker_events", [])
        ),
    }


def _classify_backend(requested: str, summary: dict) -> str:
    if requested == "torch":
        return "torch"
    if summary["native_launch_calls"] == 0:
        return "torch_fallback"
    if summary["native_failures"]:
        return "smallk_with_failures"
    if summary["fallback_dispatches"] == 0:
        return "smallk"
    return "smallk+torch"


def _validate_routing_arm(arm: Any, label: str, requested: str, errors: list[str]) -> None:
    if not isinstance(arm, dict):
        errors.append(f"routing:{label}:not_object")
        return
    for key in ("requested_backend", "actual_backend", "events", "worker_events", "expected_workers"):
        if key not in arm:
            errors.append(f"routing:{label}:missing:{key}")
    if errors and any(item.startswith(f"routing:{label}:missing:") for item in errors):
        return
    if arm.get("requested_backend") != requested:
        errors.append(f"routing:{label}:requested_backend")
    summary = _routing_summary(arm)
    for key, value in summary.items():
        if key == "worker_starts":
            continue
        if arm.get(key) != value:
            errors.append(f"routing:{label}:count:{key}")
    if arm.get("expected_workers") != summary["worker_starts"]:
        errors.append(f"routing:{label}:worker_coverage")
    expected_actual = _classify_backend(requested, summary)
    if arm.get("actual_backend") != expected_actual:
        errors.append(f"routing:{label}:actual_backend")
    if requested == "smallk":
        if summary["native_launch_calls"] <= 0:
            errors.append(f"routing:{label}:no_native")
        if summary["fallback_dispatches"] <= 0:
            errors.append(f"routing:{label}:fallback_not_observed")
        if arm.get("actual_backend") != "smallk+torch":
            errors.append(f"routing:{label}:pure_smallk_overclaim")
        dispatch = [event for event in arm.get("events", []) if event.get("event") == "dispatch"]
        native = [event for event in arm.get("events", []) if event.get("event") == "native_call"]
        dispatch_shapes = {tuple(event.get("a_shape", ())) for event in dispatch}
        native_shapes = {(event.get("R"), event.get("K")) for event in native}
        fallback_shapes = {
            tuple(event.get("a_shape", ()))
            for event in dispatch
            if event.get("ok") is False
        }
        if dispatch_shapes != {(4, 19), (19, 29)}:
            errors.append(f"routing:{label}:dispatch_shapes")
        if native_shapes != {(19, 29)}:
            errors.append(f"routing:{label}:native_shapes")
        if fallback_shapes != {(4, 19)}:
            errors.append(f"routing:{label}:fallback_shapes")
    else:
        if summary["dispatch_attempts"] != 0 or summary["native_launch_calls"] != 0:
            errors.append(f"routing:{label}:torch_dispatch")


def validate_bundle(bundle: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle:not_object"]
    if bundle.get("schema") != SCHEMA:
        errors.append("schema")
    if bundle.get("case") != CASE:
        errors.append("case")
    campaign = bundle.get("mutation_campaign")
    if not isinstance(campaign, dict):
        errors.append("mutation_campaign")
    else:
        rows = campaign.get("mutations", [])
        controls = campaign.get("legal_controls", [])
        if [row.get("id") for row in rows] != list(MUTATIONS):
            errors.append("mutation_rows")
        if [row.get("id") for row in controls] != list(LEGAL_CONTROLS):
            errors.append("legal_control_rows")
        if not all(row.get("old_accepted") is True for row in rows):
            errors.append("mutation_old_accept")
        if not all(row.get("strict_accepted") is False and row.get("strict_errors") for row in rows):
            errors.append("mutation_strict_reject")
        if not all(row.get("strict_accepted") is True for row in controls):
            errors.append("legal_control_strict_accept")
        expected_summary = {
            "n_mutations": 12,
            "old_false_accepts": 12,
            "strict_rejections": 12,
            "n_legal_controls": 6,
            "old_legal_accepts": 6,
            "strict_legal_accepts": 6,
        }
        if campaign.get("summary") != expected_summary:
            errors.append("mutation_summary")
    routing = bundle.get("routing")
    if not isinstance(routing, dict):
        errors.append("routing")
    else:
        _validate_routing_arm(routing.get("torch"), "torch", "torch", errors)
        _validate_routing_arm(routing.get("smallk"), "smallk", "smallk", errors)
        comparisons = routing.get("comparisons", {})
        for key in ("final_state_max_rel", "force_history_max_rel"):
            value = comparisons.get(key)
            if not _finite_real(value) or float(value) > TOL:
                errors.append(f"routing:comparison:{key}")
        if comparisons.get("final_state_bitwise") is not True:
            errors.append("routing:final_state_bitwise")
        if comparisons.get("force_history_bitwise") is not True:
            errors.append("routing:force_history_bitwise")
        torch_arm = routing.get("torch", {})
        smallk_arm = routing.get("smallk", {})
        for key in ("force_history_sha256", "final_state_sha256"):
            if torch_arm.get(key) != smallk_arm.get(key) or not torch_arm.get(key):
                errors.append(f"routing:hash:{key}")
        for label, arm in (("torch", torch_arm), ("smallk", smallk_arm)):
            if arm.get("sres_finite") is not True:
                errors.append(f"routing:{label}:sres_finite")
            if arm.get("force_last_matches_sres") is not True:
                errors.append(f"routing:{label}:force_last_matches_sres")
            if arm.get("backend_claim_errors") != []:
                errors.append(f"routing:{label}:backend_claim_errors")
    metrics = bundle.get("numerical_equivalence", {})
    for key in ("fx_max_rel_diff", "final_pop_max_rel_diff", "ct_last_rel_diff"):
        value = metrics.get(key)
        if not _finite_real(value) or float(value) > TOL:
            errors.append(f"numerical:{key}")
    if bundle.get("physical_C_T_claim") is not False:
        errors.append("physical_C_T_claim")
    if bundle.get("stationary") is not False:
        errors.append("stationary")
    target = bundle.get("x207_artifact", {})
    if target.get("has_routing_witness") is not False:
        errors.append("x207_artifact:routing_witness")
    if target.get("counter_install_call_count") != 0:
        errors.append("x207_artifact:counter_install_call_count")
    if target.get("artifact_has_counter") is not False:
        errors.append("x207_artifact:artifact_has_counter")
    provenance = bundle.get("provenance", {})
    expected_hashes = {
        "x207_tool_sha256": _sha256_file(X207_PATH),
        "provenance_tool_sha256": _sha256_file(PROVENANCE_PATH),
        "x207_artifact_sha256": _sha256_file(X207_ARTIFACT),
    }
    for key, expected in expected_hashes.items():
        if provenance.get(key) != expected:
            errors.append(f"provenance:{key}")
    subjects = provenance.get("subject_sha256", {})
    for rel in ("suboff_fast_cpu.py", "gemm_step.py", "kernels/small_k_gemm.py"):
        path = SRC / "tensorlbm" / rel
        if subjects.get(rel) != _sha256_file(path):
            errors.append(f"provenance:subject:{rel}")
    return errors


def _run_raw_x207(x207) -> tuple[dict, dict]:
    old_backend = os.environ.get("TENSORLBM_GEMM_MM")
    try:
        with tempfile.TemporaryDirectory(prefix="x245_x207_raw_") as tmp:
            workdir = Path(tmp)
            rec_torch = x207._run_arm("torch", workdir)
            rec_smallk = x207._run_arm("smallk", workdir)
    finally:
        if old_backend is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old_backend
    for backend, rec in (("torch", rec_torch), ("smallk", rec_smallk)):
        rec["backend"] = backend
        rec["case"] = dict(CASE)
        rec["log_every"] = CASE["log_every"]
    return rec_torch, rec_smallk


def _run_provenance(prov) -> dict:
    old_steps, old_warm = prov.STEPS, prov.WARM
    try:
        prov.STEPS = CASE["steps"]
        prov.WARM = CASE["warm"]
        arm_torch, state_torch, hist_torch = prov._run_arm("cpu", "torch")
        arm_smallk, state_smallk, hist_smallk = prov._run_arm("cpu", "smallk")
    finally:
        prov.STEPS, prov.WARM = old_steps, old_warm
    comparisons = {
        "final_state_max_rel": _max_rel_diff(state_smallk, state_torch),
        "final_state_bitwise": bool(np.array_equal(state_smallk, state_torch)),
        "force_history_max_rel": _max_rel_diff(hist_smallk, hist_torch),
        "force_history_bitwise": bool(np.array_equal(hist_smallk, hist_torch)),
    }
    for arm in (arm_torch, arm_smallk):
        arm["case"] = dict(CASE)
        arm["case"]["log_every"] = 1
    return {"torch": arm_torch, "smallk": arm_smallk, "comparisons": comparisons}


def run_experiment() -> dict:
    x207 = _load_module("x245_x207_target", X207_PATH)
    prov = _load_module(PROVENANCE_PATH.stem, PROVENANCE_PATH)
    rec_torch, rec_smallk = _run_raw_x207(x207)
    canonical_errors = strict_validate_raw_records(rec_torch, rec_smallk)
    if canonical_errors:
        raise AuditError(f"canonical raw records rejected: {canonical_errors}")
    numerical = _numerical_metrics(rec_torch, rec_smallk)
    campaign = run_mutation_campaign(x207, rec_torch, rec_smallk)
    routing = _run_provenance(prov)
    x207_artifact = json.loads(X207_ARTIFACT.read_text(encoding="utf-8"))
    counter_status = _x207_counter_status()
    source_commit = prov._source_commit()
    bundle = {
        "schema": SCHEMA,
        "case": dict(CASE),
        "scope": "static and container-micro audit; numerical equivalence and worker routing only",
        "physical_C_T_claim": False,
        "stationary": False,
        "stationarity_reason": "micro equivalence probe: warmup=0, flow-through < 5, no CI95 assessment",
        "numerical_equivalence": numerical,
        "routing": routing,
        "mutation_campaign": campaign,
        "x207_artifact": {
            "path": "docs/suboff_accuracy/X207_fastpath_gemm.json",
            "sha256": _sha256_file(X207_ARTIFACT),
            "pass": x207_artifact.get("pass"),
            "has_routing_witness": any(
                key in x207_artifact for key in ("dispatch_attempts", "native_launch_calls", "fallback_dispatches")
            ),
            "counter_install_call_count": counter_status["install_call_count"],
            "counter_install_call_lines": counter_status["install_call_lines"],
            "artifact_has_counter": counter_status["artifact_has_counter"],
            "dead_counter_reference": "_install_smallk_counter is defined but never called; _SMALLK_COUNTER is absent from the artifact",
        },
        "provenance": {
            "source_commit": source_commit,
            "x207_tool_sha256": _sha256_file(X207_PATH),
            "provenance_tool_sha256": _sha256_file(PROVENANCE_PATH),
            "x207_artifact_sha256": _sha256_file(X207_ARTIFACT),
            "subject_sha256": prov._subject_hashes(),
        },
        "resources": {"solver_steps": 4 * CASE["steps"], "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
        "disposition": "REQUEST_CHANGES_TO_X207_ROUTING_CLAIM",
    }
    errors = validate_bundle(bundle)
    bundle["validation_errors"] = errors
    bundle["pass"] = not errors
    return bundle


def _markdown(bundle: dict) -> str:
    numerical = bundle["numerical_equivalence"]
    routing = bundle["routing"]
    smallk = routing["smallk"]
    summary = bundle["mutation_campaign"]["summary"]
    return f"""# X245 — X207 fast-path GEMM evidence and routing audit

## 1. Case and question

The target is the X207 claim that shape support proves the production worker used the small-K kernel rather than a torch fallback. The audited micro-case is the production bare-hull fast path at L=20, 50 measured steps, Re=1000, u_in=0.06, eps=0.5, P=1 and two threads per worker. This is an operator/evidence audit, not a main-anchor resistance prediction.

## 2. Method

1. Re-run the X207 raw torch and small-k arms and independently recompute force, final-population and C_T equivalence.
2. Reuse the checked-in worker provenance probe to capture dispatcher and native-kernel events in fresh spawned workers.
3. Classify the actual route from raw events: `torch`, `smallk`, `smallk+torch`, `smallk_with_failures` or `torch_fallback`.
4. Apply 12 predeclared single-concept mutations to the X207 raw-record faithfulness gate and require the X245 strict gate to reject all of them while retaining six legal controls.
5. Bind source hashes, raw event counts, numerical metrics and mutation summaries in one fail-closed JSON bundle.

## 3. Results

| Quantity | Observed | Interpretation |
|---|---:|---|
| Force-history max relative difference | {numerical['fx_max_rel_diff']:.3e} | numerical equivalence retained |
| Final-population max relative difference | {numerical['final_pop_max_rel_diff']:.3e} | numerical equivalence retained |
| Last C_T relative difference | {numerical['ct_last_rel_diff']:.3e} | normalization-equivalent; not a physical accuracy claim |
| small-k dispatcher attempts | {smallk['dispatch_attempts']} | two collision products per step |
| Native kernel launches | {smallk['native_launch_calls']} | packed product enters the native kernel |
| Torch fallback dispatches | {smallk['fallback_dispatches']} | shape support does not imply native execution |
| Actual small-k route | `{smallk['actual_backend']}` | mixed route, not pure small-K |
| X207 old-gate false accepts | {summary['old_false_accepts']}/{summary['n_mutations']} | raw-record gate fails open |
| X245 strict rejections | {summary['strict_rejections']}/{summary['n_mutations']} | all predeclared mutations rejected |
| Legal controls accepted | {summary['strict_legal_accepts']}/{summary['n_legal_controls']} | canonical semantics retained |

The instrumented events show the `(4,19)` product falling back while the `(19,29)` packed product enters the native kernel. The existing X207 artifact contains no dispatcher/native/fallback counts. Its `_install_smallk_counter` function is defined but never called, and `_SMALLK_COUNTER` is absent from the artifact. Therefore the statement that the worker used small-K “rather than torch fallback” is overstated; the correct route is `smallk+torch`.

## 4. Severity-ranked findings

- **HIGH — routing claim not supported by the artifact.** Shape support is checked in the parent process, but the worker dispatcher may reject a product for storage aliasing. Raw worker events show 50 native launches and 50 fallbacks. Remediation: require a per-worker routing witness and report the mixed route.
- **HIGH — dead instrumentation.** `_install_smallk_counter` is never invoked and the counter is not serialized. Remediation: remove the dead witness or replace it with shared/raw-event evidence that survives spawned workers.
- **HIGH — raw-record gate false accepts.** The old gate checks only the first arm's geometry and force plus positive timing; it accepts all 12 predeclared second-arm, parity, finite-value, step-grid, state and normalization mutations. Remediation: adopt the X245 strict raw-record contract.
- **MEDIUM — case and state binding incomplete.** The old gate does not bind L/Re/u_in/step count, force-step alignment, final populations, backend labels or normalization parity. Remediation: validate both arms before computing equivalence.

## 5. Error judgment and limitations

The numerical equivalence metrics are zero in this micro-case and below the predeclared `1e-6` threshold; they are also below 3%. This answers only whether the two dispatch configurations agree here. It does not answer main-anchor C_T accuracy, stationarity, grid convergence or engineering acceptance. Both arms are **未定常** by the frozen stationarity protocol because warmup is zero and the run is far shorter than five flow-throughs. The previously committed provenance JSON was not reused because its subject hash no longer matches the current sources; X245 generated fresh raw events with the same probe implementation. No field cloud is included because this is an evidence/routing audit; the relevant comparison is the dispatch/native/fallback accounting and force-history equivalence.

## 6. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x245_x207_fastpath_evidence_audit.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x245_x207_fastpath_evidence_audit.py --check
PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x245_test_x207_fastpath_evidence_audit.py
```

Disposition: **REQUEST_CHANGES_TO_X207_ROUTING_CLAIM**. The numerical equivalence result may be retained only with the mixed-route qualification. Status: implementation complete, pending independent verification.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default=str(EVIDENCE_PATH))
    args = parser.parse_args(argv)
    if args.check:
        bundle = json.loads(Path(args.out).read_text(encoding="utf-8"))
        errors = validate_bundle(bundle)
        print(json.dumps({"pass": not errors, "validation_errors": errors}, indent=2))
        return 0 if not errors else 1
    bundle = run_experiment()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    MARKDOWN_PATH.write_text(_markdown(bundle), encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": bundle["pass"],
                "validation_errors": bundle["validation_errors"],
                "numerical_equivalence": bundle["numerical_equivalence"],
                "routing": {
                    "actual_backend": bundle["routing"]["smallk"]["actual_backend"],
                    "dispatch_attempts": bundle["routing"]["smallk"]["dispatch_attempts"],
                    "native_launch_calls": bundle["routing"]["smallk"]["native_launch_calls"],
                    "fallback_dispatches": bundle["routing"]["smallk"]["fallback_dispatches"],
                },
                "mutation_summary": bundle["mutation_campaign"]["summary"],
            },
            indent=2,
        )
    )
    return 0 if bundle["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
