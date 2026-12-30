"""Strict provenance audit for the full-SUBOFF BF16 long-horizon evidence.

The archived numerical payload is not modified.  This tool independently
recomputes its metrics, pins the direct numerical dependency chain, and
rejects provenance mutations that the original payload-only checker cannot
see.  Acceptance is evidence consistency only, not engineering acceptance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-1335-01"
AUDITED_TASK_KEY = "theme-adapp-1230-1024-11"
SCHEMA = f"{TASK_KEY}/bundle/v1"
AUDIT_SCHEMA = f"{TASK_KEY}/audit/v1"
OLD_TOOL = "tools/theme-adapp-1230-1024-11_bf16_long_horizon.py"
OLD_RESULTS = "docs/theme-adapp-1230-1024-11/results.json"
BUNDLE_PATH = f"docs/{TASK_KEY}/{TASK_KEY}_bundle.json"
ENV_PATH = f"docs/{TASK_KEY}/{TASK_KEY}_environment.json"

PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
STEPS = (40, 80, 160, 320)
FD_STEPS = (40, 160)
MODES = ("float64", "float32", "bfloat16")
FD_REL_STEP = 1e-6
GATE_FP32 = 1e-4
GATE_BF16 = 5e-2
GATE_FD = 1e-5
GATE_FORWARD = 1e-12
STABILITY_FACTOR = 2.0
STABILITY_FLOOR = 1e-6
REPEAT_STEPS = 160
REPEAT_MODE = "bfloat16"

PINNED_PAYLOAD_FILE_SHA256 = "375a34dc80860909b8df2eaac6f238ded0b5f76fa49f1f8988198f8b0f251bcb"
PINNED_PAYLOAD_OBJECT_SHA256 = "f5af6536d1329432be25b30151aeca25c615529b4a4e603d59c3ddedcc143b40"

PINNED_SOURCE_SHA256 = {
    OLD_TOOL: "807365b89f30cdd1cda7d16374d85036fb3cd9f61e74eb5b7e321d60ab794c84",
    "src/tensorlbm/suboff_ad.py": "0d5c562a204c177f09b56ddae8254f0981740c8f02be1778ae8c12464a697e33",
    "src/tensorlbm/gemm_step.py": "fd8763830f4988ac32977605051014fd5ecd482b39ff3e084ae8e8c5ae683af6",
    "src/tensorlbm/mixed_ad.py": "7b3e0f599ad6e3eb7b09ee943bd2df4dea9fee6c7fa6d259d234c90244fad04a",
    "src/tensorlbm/suboff_cad.py": "9e97470f291fa62f1ba1eefc68d6385283f473480ae4f469f5150be8152b832b",
    "src/tensorlbm/_lattice3d_primitives.py": "8670980e36261e48e87d6887aa49e2f6a37742d1fc0e6899c42e84041bee8a08",
    "src/tensorlbm/autograd_path.py": "fb7bf82c2306c61d5add6f59b6c75dca303f491b7476a898f53f4995bdeecafb",
    "src/tensorlbm/d3q19.py": "c662d399ee6015af8939cdafeed1542559ffe69204828c8991692da9054ba970",
    "src/tensorlbm/soft_geometry.py": "857735695a3d8ed59d9f5696fb3409b9bec0ccb81fcce9aeef8ceea6a7bcfefe",
    "src/tensorlbm/diff_voxelize.py": "f29c788972a81d7acd6e8e8db0685d43ee034c1a9e66da6840276575a0ce65fc",
    "src/tensorlbm/suboff_fast_cpu.py": "6703134a13051280712cb0fb6dc0e69fd7adb96dc5e8502fdddfd4ea816014bc",
    "src/tensorlbm/kernels/small_k_gemm.py": "c031fae73dd93a6abef90ac7953e39a207dfc13ada037fe912f9e85e9da76c53",
    "tests/test_theme-adapp-1230-1024-11_bf16_long_horizon.py": "39347de0990e98e08b505f839d8b7dd691224e70cae5af8932bc7050869fe444",
}

PINNED_SIDECAR_SHA256 = {
    ENV_PATH: "29d37c45414069f12c712b77d19963d7634015932e15d56c979aaeba9a91bb42",
    "docs/theme-adapp-1230-1024-11/diagnostics.json": "d4d8a91723c74fed623e5821fde5c30e05772248c31d0230c8fbce47965b6899",
    "docs/theme-adapp-1230-1024-11/verification.json": "08deb794343330f62569b2e00ab7af56f6654dd4254f080a6f10eb30b2d1b860",
    "docs/theme-adapp-1230-1024-11/independent_audit.json": "73d41f67136b1e6ba2e61986a6d33a4aee85a2f03c9d76a3a5acedced82d5c98",
    "docs/theme-adapp-1230-1024-11/reproducibility.json": "28a937102c65521b7753646d03aadc52bfa5b2ec65ed3d4c9b44e6387a2a72bf",
}

EXPECTED_PARAM_VALUES = {
    "r_over_l": 0.058343057176196034,
    "l_over_d_mult": 1.0,
    "nose_len_mult": 1.0,
    "stern_len_mult": 1.0,
}

EXPECTED_SCHEME = {
    "forward": "FP64 differentiable SUBOFF bare-hull GEMM chain, checkpoint=True",
    "backward": "FP64 reference / FP32 VJP / BF16 VJP with FP32 accumulation; parameter gradients accumulated in FP64",
    "cpu_bf16_optin": "TENSORLBM_BF16_CPU=1",
    "L": 8,
    "grid_nx_ny_nz": [48, 17, 17],
    "re": 1000.0,
    "u_in": 0.06,
    "params": list(PARAMS),
    "steps": list(STEPS),
    "fd_steps": list(FD_STEPS),
    "fd_relative_step": FD_REL_STEP,
}

EXPECTED_ORIGINAL_ENVIRONMENT = {
    "status": "not_recorded",
    "note": "The original run did not record Python, Torch, or NumPy versions; this audit does not retroactively attest them.",
}


class EvidenceError(ValueError):
    """Raised when an evidence bundle violates the strict contract."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise EvidenceError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_nonfinite_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def load_json_strict(path: Path) -> Any:
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_constant,
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_object_sha256(value: Any) -> str:
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _exact_keys(obj: Any, expected: set[str], label: str) -> None:
    if not isinstance(obj, dict) or set(obj) != expected:
        raise EvidenceError(f"{label} keys mismatch")


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise EvidenceError(f"{label} must be finite")
    return out


def _close(actual: Any, expected: float, label: str, stats: dict[str, Any]) -> None:
    value = _number(actual, label)
    diff = abs(value - expected)
    stats["max_abs_diff"] = max(stats["max_abs_diff"], diff)
    stats["comparisons"] += 1
    if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-15):
        raise EvidenceError(f"{label} mismatch: {value!r} != {expected!r}")


def _rel_l2_np(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(vb))
    return float(np.linalg.norm(va - vb) / den) if den > 0.0 else float("inf")


def _metrics_and_gates(
    rows: list[dict[str, Any]], fd_raw: list[dict[str, Any]], repeat: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, bool]]:
    by_steps = {row["steps"]: row for row in rows}
    fd_map = {(item["steps"], item["param"], item["sign"]): item for item in fd_raw}
    if len(fd_map) != len(fd_raw):
        raise EvidenceError("duplicate FD records")

    forward_diffs: list[float] = []
    for row in rows:
        ref = row["loss_fp64"]
        forward_diffs.extend(
            [
                abs(row["loss_fp32"] - ref) / max(1.0, abs(ref)),
                abs(row["loss_bf16"] - ref) / max(1.0, abs(ref)),
            ]
        )

    gates: dict[str, bool] = {"all_finite": True, "forward_identical": max(forward_diffs) <= GATE_FORWARD}
    for row in rows:
        gates[f"fp32_{row['steps']}"] = row["rel_fp32"] <= GATE_FP32
        gates[f"bf16_{row['steps']}"] = row["rel_bf16"] <= GATE_BF16
    for steps in STEPS[:-1]:
        nxt = steps * 2
        gates[f"stability_fp32_{steps}_{nxt}"] = (
            by_steps[nxt]["rel_fp32"]
            <= STABILITY_FACTOR * by_steps[steps]["rel_fp32"] + STABILITY_FLOOR
        )
        gates[f"stability_bf16_{steps}_{nxt}"] = (
            by_steps[nxt]["rel_bf16"]
            <= STABILITY_FACTOR * by_steps[steps]["rel_bf16"] + STABILITY_FLOOR
        )
    for steps in FD_STEPS:
        gates[f"fd_{steps}"] = by_steps[steps]["rel_fd"] <= GATE_FD

    repeat_row = by_steps[REPEAT_STEPS]
    repeat_diffs = [abs(repeat["grads"][p] - repeat_row["grad_bf16"][p]) for p in PARAMS]
    gates[f"repeat_{REPEAT_STEPS}_{REPEAT_MODE}"] = (
        repeat["steps"] == REPEAT_STEPS
        and repeat["mode"] == REPEAT_MODE
        and repeat["loss"] == repeat_row["loss_bf16"]
        and all(diff == 0.0 for diff in repeat_diffs)
    )

    metrics = {
        "max_rel_fp32": max(row["rel_fp32"] for row in rows),
        "max_rel_bf16": max(row["rel_bf16"] for row in rows),
        "max_rel_fd": max(row["rel_fd"] for row in rows if row["steps"] in FD_STEPS),
        "max_forward_rel_diff": max(forward_diffs),
        "repeat_max_abs_diff": max(repeat_diffs),
        "bf16_growth_ratio": {
            f"{steps}_to_{steps * 2}": by_steps[steps * 2]["rel_bf16"] / by_steps[steps]["rel_bf16"]
            for steps in STEPS[:-1]
        },
        "fp32_growth_ratio": {
            f"{steps}_to_{steps * 2}": by_steps[steps * 2]["rel_fp32"] / by_steps[steps]["rel_fp32"]
            for steps in STEPS[:-1]
        },
        "max_bf16_param_rel": max(row["param_rel_bf16"][p] for row in rows for p in PARAMS),
    }
    return metrics, gates


def recompute_payload(payload: Any) -> dict[str, Any]:
    """Independently recompute all archived metrics with NumPy float64 norms."""
    if not isinstance(payload, dict):
        raise EvidenceError("top level must be an object")
    _exact_keys(
        payload,
        {
            "schema", "task_key", "source_sha256", "scheme", "thresholds", "rows",
            "fd_raw", "repeat", "metrics", "gates", "pass",
        },
        "top level",
    )
    if payload["schema"] != f"{AUDITED_TASK_KEY}/v1" or payload["task_key"] != AUDITED_TASK_KEY:
        raise EvidenceError("schema/task_key mismatch")
    if payload["source_sha256"] != PINNED_SOURCE_SHA256[OLD_TOOL]:
        raise EvidenceError("archived checker source hash mismatch")

    stats: dict[str, Any] = {"max_abs_diff": 0.0, "comparisons": 0}
    scheme = payload["scheme"]
    _exact_keys(scheme, set(EXPECTED_SCHEME) | {"param_values", "threads"}, "scheme")
    for key, expected in EXPECTED_SCHEME.items():
        if scheme[key] != expected:
            raise EvidenceError(f"scheme.{key} mismatch")
    _exact_keys(scheme["param_values"], set(PARAMS), "scheme.param_values")
    for name in PARAMS:
        _close(scheme["param_values"][name], EXPECTED_PARAM_VALUES[name], f"scheme.param_values.{name}", stats)
    if scheme["threads"] != 1 or isinstance(scheme["threads"], bool):
        raise EvidenceError("strict evidence contract requires exactly one intra-op thread")

    thresholds = payload["thresholds"]
    _exact_keys(thresholds, {"fp32_max", "bf16_max", "fd_max", "forward_max", "stability"}, "thresholds")
    for key, expected in {
        "fp32_max": GATE_FP32,
        "bf16_max": GATE_BF16,
        "fd_max": GATE_FD,
        "forward_max": GATE_FORWARD,
    }.items():
        _close(thresholds[key], expected, f"thresholds.{key}", stats)
    if thresholds["stability"] != "E(2N) <= 2*E(N) + 1e-6":
        raise EvidenceError("thresholds.stability mismatch")

    rows = payload["rows"]
    if not isinstance(rows, list) or [row.get("steps") for row in rows] != list(STEPS):
        raise EvidenceError("rows must contain exactly 40/80/160/320 in order")
    row_keys = {
        "steps", "loss_fp64", "loss_fp32", "loss_bf16", "grad_fp64", "grad_fp32",
        "grad_bf16", "grad_fd", "rel_fp32", "rel_bf16", "rel_fd", "param_rel_bf16", "threads",
    }
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        _exact_keys(row, row_keys, f"row {row.get('steps')}")
        if row["threads"] != 1 or isinstance(row["threads"], bool):
            raise EvidenceError("row thread count must be exactly one")
        for key in ("loss_fp64", "loss_fp32", "loss_bf16", "rel_fp32", "rel_bf16", "rel_fd"):
            _number(row[key], f"row.{key}")
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd", "param_rel_bf16"):
            _exact_keys(row[key], set(PARAMS), f"row.{key}")
            for name in PARAMS:
                _number(row[key][name], f"row.{key}.{name}")
        v64 = [row["grad_fp64"][p] for p in PARAMS]
        rel_fp32 = _rel_l2_np([row["grad_fp32"][p] for p in PARAMS], v64)
        rel_bf16 = _rel_l2_np([row["grad_bf16"][p] for p in PARAMS], v64)
        rel_fd = _rel_l2_np([row["grad_fd"][p] for p in PARAMS], v64) if row["steps"] in FD_STEPS else 0.0
        _close(row["rel_fp32"], rel_fp32, "rel_fp32", stats)
        _close(row["rel_bf16"], rel_bf16, "rel_bf16", stats)
        _close(row["rel_fd"], rel_fd, "rel_fd", stats)
        normalized = copy.deepcopy(row)
        normalized["rel_fp32"] = rel_fp32
        normalized["rel_bf16"] = rel_bf16
        normalized["rel_fd"] = rel_fd
        for name in PARAMS:
            expected = abs(row["grad_bf16"][name] - row["grad_fp64"][name]) / abs(row["grad_fp64"][name])
            _close(row["param_rel_bf16"][name], expected, f"param_rel_bf16.{name}", stats)
            normalized["param_rel_bf16"][name] = expected
        normalized_rows.append(normalized)

    fd_raw = payload["fd_raw"]
    expected_fd_keys = {(steps, param, sign) for steps in FD_STEPS for param in PARAMS for sign in (-1, 1)}
    if not isinstance(fd_raw, list) or len(fd_raw) != len(expected_fd_keys):
        raise EvidenceError("fd_raw must contain exactly 16 records")
    seen: set[tuple[int, str, int]] = set()
    fd_map: dict[tuple[int, str, int], dict[str, Any]] = {}
    for item in fd_raw:
        _exact_keys(item, {"steps", "param", "sign", "value", "h", "loss", "threads"}, "fd_raw")
        key = (item["steps"], item["param"], item["sign"])
        if key in seen or key not in expected_fd_keys:
            raise EvidenceError(f"invalid or duplicate FD record: {key}")
        seen.add(key)
        fd_map[key] = item
        if item["threads"] != 1 or isinstance(item["threads"], bool):
            raise EvidenceError("FD thread count must be exactly one")
        for field in ("value", "h", "loss"):
            _number(item[field], f"fd_raw.{field}")
        _close(item["value"], EXPECTED_PARAM_VALUES[item["param"]], "fd_raw.value", stats)
        _close(item["h"], FD_REL_STEP * item["value"], "fd_raw.h", stats)
    if seen != expected_fd_keys:
        raise EvidenceError("FD record set mismatch")
    for row in normalized_rows:
        if row["steps"] not in FD_STEPS:
            if any(row["grad_fd"][p] != 0.0 for p in PARAMS):
                raise EvidenceError("non-FD horizon must have zero grad_fd")
            continue
        for name in PARAMS:
            lo = fd_map[(row["steps"], name, -1)]
            hi = fd_map[(row["steps"], name, 1)]
            expected = (hi["loss"] - lo["loss"]) / (2.0 * hi["h"])
            _close(row["grad_fd"][name], expected, f"grad_fd.{name}", stats)
            row["grad_fd"][name] = expected

    repeat = payload["repeat"]
    _exact_keys(repeat, {"steps", "mode", "loss", "grads", "threads"}, "repeat")
    if repeat["steps"] != REPEAT_STEPS or repeat["mode"] != REPEAT_MODE:
        raise EvidenceError("repeat identity mismatch")
    if repeat["threads"] != 1 or isinstance(repeat["threads"], bool):
        raise EvidenceError("repeat thread count must be exactly one")
    _number(repeat["loss"], "repeat.loss")
    _exact_keys(repeat["grads"], set(PARAMS), "repeat.grads")
    for name in PARAMS:
        _number(repeat["grads"][name], f"repeat.grads.{name}")

    metrics, gates = _metrics_and_gates(normalized_rows, fd_raw, repeat)
    stored_metrics = payload["metrics"]
    _exact_keys(
        stored_metrics,
        {
            "max_rel_fp32", "max_rel_bf16", "max_rel_fd", "max_forward_rel_diff",
            "repeat_max_abs_diff", "bf16_growth_ratio", "fp32_growth_ratio", "max_bf16_param_rel",
        },
        "metrics",
    )
    for key in (
        "max_rel_fp32", "max_rel_bf16", "max_rel_fd", "max_forward_rel_diff",
        "repeat_max_abs_diff", "max_bf16_param_rel",
    ):
        _close(stored_metrics[key], metrics[key], f"metrics.{key}", stats)
    for key in ("bf16_growth_ratio", "fp32_growth_ratio"):
        _exact_keys(stored_metrics[key], set(metrics[key]), f"metrics.{key}")
        for name, expected in metrics[key].items():
            _close(stored_metrics[key][name], expected, f"metrics.{key}.{name}", stats)
    if payload["gates"] != gates:
        raise EvidenceError("stored gates do not match recomputed gates")
    if payload["pass"] is not all(gates.values()):
        raise EvidenceError("stored pass does not match recomputed gates")
    return {"metrics": metrics, "gates": gates, **stats}


def _verify_pinned_files(mapping: dict[str, str], label: str) -> None:
    for rel, expected in mapping.items():
        path = ROOT / rel
        if not path.is_file():
            raise EvidenceError(f"missing {label} file: {rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise EvidenceError(f"{label} hash mismatch: {rel}")


def validate_bundle(bundle: Any) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        raise EvidenceError("bundle must be an object")
    _exact_keys(bundle, {"schema", "task_key", "payload", "provenance", "audit_environment"}, "bundle")
    if bundle["schema"] != SCHEMA or bundle["task_key"] != TASK_KEY:
        raise EvidenceError("bundle schema/task_key mismatch")

    recomputed = recompute_payload(bundle["payload"])
    provenance = bundle["provenance"]
    _exact_keys(
        provenance,
        {
            "payload_file", "payload_file_sha256", "payload_object_sha256", "source_sha256",
            "sidecar_sha256", "original_environment", "audit_environment_file", "engineering_acceptance",
        },
        "provenance",
    )
    if provenance["payload_file"] != OLD_RESULTS:
        raise EvidenceError("payload file identity mismatch")
    if provenance["payload_file_sha256"] != PINNED_PAYLOAD_FILE_SHA256:
        raise EvidenceError("payload file hash is not pinned")
    if provenance["payload_object_sha256"] != PINNED_PAYLOAD_OBJECT_SHA256:
        raise EvidenceError("payload object hash is not pinned")
    if provenance["payload_object_sha256"] != canonical_object_sha256(bundle["payload"]):
        raise EvidenceError("payload object hash mismatch")
    if sha256_file(ROOT / OLD_RESULTS) != PINNED_PAYLOAD_FILE_SHA256:
        raise EvidenceError("archived payload file changed on disk")
    if provenance["source_sha256"] != PINNED_SOURCE_SHA256:
        raise EvidenceError("source provenance map mismatch")
    if provenance["sidecar_sha256"] != PINNED_SIDECAR_SHA256:
        raise EvidenceError("sidecar provenance map mismatch")
    _verify_pinned_files(PINNED_SOURCE_SHA256, "source")
    _verify_pinned_files(PINNED_SIDECAR_SHA256, "sidecar")
    if provenance["original_environment"] != EXPECTED_ORIGINAL_ENVIRONMENT:
        raise EvidenceError("original-environment limitation mismatch")
    if provenance["audit_environment_file"] != ENV_PATH:
        raise EvidenceError("audit environment file identity mismatch")
    if provenance["engineering_acceptance"] is not False:
        raise EvidenceError("engineering acceptance must remain false")
    if bundle["audit_environment"] != load_json_strict(ROOT / ENV_PATH):
        raise EvidenceError("audit environment does not match its pinned sidecar")
    return {
        "pass": True,
        "metrics": recomputed["metrics"],
        "gates": recomputed["gates"],
        "independent_recompute_max_abs_diff": recomputed["max_abs_diff"],
        "independent_recompute_comparisons": recomputed["comparisons"],
        "original_environment_recorded": False,
        "engineering_acceptance": False,
    }


def build_bundle() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "payload": load_json_strict(ROOT / OLD_RESULTS),
        "provenance": {
            "payload_file": OLD_RESULTS,
            "payload_file_sha256": PINNED_PAYLOAD_FILE_SHA256,
            "payload_object_sha256": PINNED_PAYLOAD_OBJECT_SHA256,
            "source_sha256": dict(PINNED_SOURCE_SHA256),
            "sidecar_sha256": dict(PINNED_SIDECAR_SHA256),
            "original_environment": dict(EXPECTED_ORIGINAL_ENVIRONMENT),
            "audit_environment_file": ENV_PATH,
            "engineering_acceptance": False,
        },
        "audit_environment": load_json_strict(ROOT / ENV_PATH),
    }


def _import_old_gate():
    path = ROOT / OLD_TOOL
    spec = importlib.util.spec_from_file_location("theme_adapp_1230_1024_11_old_gate", path)
    if spec is None or spec.loader is None:
        raise EvidenceError("cannot import archived checker")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _recompute_old_derived(payload: dict[str, Any]) -> None:
    """Make a mutated payload internally consistent for the old checker."""
    old = _import_old_gate()
    for row in payload["rows"]:
        v64 = [row["grad_fp64"][p] for p in PARAMS]
        row["rel_fp32"] = old._rel_l2([row["grad_fp32"][p] for p in PARAMS], v64)
        row["rel_bf16"] = old._rel_l2([row["grad_bf16"][p] for p in PARAMS], v64)
        row["rel_fd"] = old._rel_l2([row["grad_fd"][p] for p in PARAMS], v64) if row["steps"] in FD_STEPS else 0.0
        for name in PARAMS:
            row["param_rel_bf16"][name] = abs(row["grad_bf16"][name] - row["grad_fp64"][name]) / abs(row["grad_fp64"][name])
    metrics, gates = old._metrics_and_gates(payload["rows"], payload["fd_raw"], payload["repeat"])
    payload["metrics"] = metrics
    payload["gates"] = gates
    payload["pass"] = all(gates.values())


def _set_all_threads(bundle: dict[str, Any], value: int) -> None:
    bundle["payload"]["scheme"]["threads"] = value
    for row in bundle["payload"]["rows"]:
        row["threads"] = value
    for item in bundle["payload"]["fd_raw"]:
        item["threads"] = value
    bundle["payload"]["repeat"]["threads"] = value


def _mutate_all_threads_2(bundle: dict[str, Any]) -> None:
    _set_all_threads(bundle, 2)


def _mutate_all_threads_8(bundle: dict[str, Any]) -> None:
    _set_all_threads(bundle, 8)


def _mutate_tool_source_rollforward(bundle: dict[str, Any]) -> None:
    bundle["payload"]["source_sha256"] = "0" * 64


def _mutate_solver_source_drift(bundle: dict[str, Any]) -> None:
    bundle["provenance"]["source_sha256"]["src/tensorlbm/suboff_ad.py"] = "0" * 64


def _mutate_evidence_hash_drift(bundle: dict[str, Any]) -> None:
    bundle["provenance"]["payload_file_sha256"] = "0" * 64


def _mutate_verification_hash_drift(bundle: dict[str, Any]) -> None:
    bundle["provenance"]["sidecar_sha256"]["docs/theme-adapp-1230-1024-11/verification.json"] = "0" * 64


def _mutate_repeat_gradient_coordinated(bundle: dict[str, Any]) -> None:
    payload = bundle["payload"]
    row = next(item for item in payload["rows"] if item["steps"] == REPEAT_STEPS)
    for name in PARAMS:
        delta = 1e-3 * max(1.0, abs(row["grad_bf16"][name]))
        row["grad_bf16"][name] += delta
        payload["repeat"]["grads"][name] += delta
    _recompute_old_derived(payload)


def _mutate_fd_loss_coordinated(bundle: dict[str, Any]) -> None:
    payload = bundle["payload"]
    item = next(
        item for item in payload["fd_raw"]
        if item["steps"] == 40 and item["param"] == "r_over_l" and item["sign"] == 1
    )
    item["loss"] += 1e-10
    row = next(item for item in payload["rows"] if item["steps"] == 40)
    lo = next(item for item in payload["fd_raw"] if item["steps"] == 40 and item["param"] == "r_over_l" and item["sign"] == -1)
    hi = item
    row["grad_fd"]["r_over_l"] = (hi["loss"] - lo["loss"]) / (2.0 * hi["h"])
    _recompute_old_derived(payload)


def _mutate_forward_loss_coordinated(bundle: dict[str, Any]) -> None:
    row = next(item for item in bundle["payload"]["rows"] if item["steps"] == 320)
    for key in ("loss_fp64", "loss_fp32", "loss_bf16"):
        row[key] += 1e-6


def _mutate_audit_environment_drift(bundle: dict[str, Any]) -> None:
    bundle["audit_environment"]["torch"] = "0.0.0"


def _mutate_overstated_acceptance(bundle: dict[str, Any]) -> None:
    bundle["provenance"]["engineering_acceptance"] = True


MUTATIONS: list[dict[str, Any]] = [
    {"name": "all_threads_2", "apply": _mutate_all_threads_2, "old_mode": "payload"},
    {"name": "all_threads_8", "apply": _mutate_all_threads_8, "old_mode": "payload"},
    {"name": "tool_source_rollforward", "apply": _mutate_tool_source_rollforward, "old_mode": "tool_rollforward"},
    {"name": "solver_source_drift", "apply": _mutate_solver_source_drift, "old_mode": "payload"},
    {"name": "evidence_hash_drift", "apply": _mutate_evidence_hash_drift, "old_mode": "payload"},
    {"name": "verification_hash_drift", "apply": _mutate_verification_hash_drift, "old_mode": "payload"},
    {"name": "repeat_gradient_coordinated", "apply": _mutate_repeat_gradient_coordinated, "old_mode": "payload"},
    {"name": "fd_loss_coordinated", "apply": _mutate_fd_loss_coordinated, "old_mode": "payload"},
    {"name": "forward_loss_coordinated", "apply": _mutate_forward_loss_coordinated, "old_mode": "payload"},
    {"name": "duplicate_pass_key", "apply": None, "old_mode": "duplicate"},
    {"name": "audit_environment_drift", "apply": _mutate_audit_environment_drift, "old_mode": "payload"},
    {"name": "overstated_acceptance", "apply": _mutate_overstated_acceptance, "old_mode": "payload"},
]

MUTATION_NAMES = tuple(item["name"] for item in MUTATIONS)


def _old_accepts_payload(payload: dict[str, Any]) -> tuple[bool, str]:
    try:
        _import_old_gate().validate_payload(copy.deepcopy(payload))
        return True, "accepted"
    except Exception as exc:  # The audit records the old checker's actual behavior.
        return False, f"{type(exc).__name__}: {exc}"


def _run_old_checker(tool: Path, payload_path: Path) -> tuple[bool, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["TENSORLBM_THREADS"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, str(tool), "--check", str(payload_path)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return proc.returncode == 0, f"rc={proc.returncode}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _old_tool_rollforward_accepts(payload: dict[str, Any]) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tool = root / "old_checker.py"
        tool.write_bytes((ROOT / OLD_TOOL).read_bytes() + b"\n# audit mutation\n")
        mutated = copy.deepcopy(payload)
        mutated["source_sha256"] = sha256_file(tool)
        payload_path = root / "payload.json"
        payload_path.write_text(json.dumps(mutated, allow_nan=False), encoding="utf-8")
        return _run_old_checker(tool, payload_path)


def _duplicate_pass_text(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, indent=2, allow_nan=False)
    marker = '"pass": true'
    if marker not in text:
        raise EvidenceError("canonical pass marker not found")
    return text.replace(marker, '"pass": false, "pass": true', 1)


def _duplicate_pass_old_accepts(payload: dict[str, Any]) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "payload.json"
        path.write_text(_duplicate_pass_text(payload), encoding="utf-8")
        return _run_old_checker(ROOT / OLD_TOOL, path)


def _duplicate_pass_strict_rejects(payload: dict[str, Any]) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "payload.json"
        path.write_text(_duplicate_pass_text(payload), encoding="utf-8")
        try:
            load_json_strict(path)
        except EvidenceError as exc:
            return False, str(exc)
        return True, "accepted"


def _legal_controls(bundle: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    sorted_roundtrip = json.loads(json.dumps(bundle, sort_keys=True, allow_nan=False))
    reversed_map = copy.deepcopy(bundle)
    reversed_map["provenance"]["source_sha256"] = dict(
        reversed(list(reversed_map["provenance"]["source_sha256"].items()))
    )
    reversed_gradients = copy.deepcopy(bundle)
    for row in reversed_gradients["payload"]["rows"]:
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd", "param_rel_bf16"):
            row[key] = dict(reversed(list(row[key].items())))
    deep_copy = copy.deepcopy(bundle)
    return [
        ("sorted_json_roundtrip", sorted_roundtrip),
        ("reversed_provenance_map_order", reversed_map),
        ("reversed_gradient_dict_order", reversed_gradients),
        ("deep_copy_roundtrip", deep_copy),
    ]


def run_audit() -> dict[str, Any]:
    bundle = build_bundle()
    canonical = validate_bundle(bundle)
    mutation_rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        name = mutation["name"]
        if name == "duplicate_pass_key":
            old_accept, old_detail = _duplicate_pass_old_accepts(bundle["payload"])
            strict_accept, strict_detail = _duplicate_pass_strict_rejects(bundle["payload"])
        else:
            mutated = copy.deepcopy(bundle)
            mutation["apply"](mutated)
            if mutation["old_mode"] == "tool_rollforward":
                old_accept, old_detail = _old_tool_rollforward_accepts(mutated["payload"])
            else:
                old_accept, old_detail = _old_accepts_payload(mutated["payload"])
            try:
                validate_bundle(mutated)
                strict_accept, strict_detail = True, "accepted"
            except EvidenceError as exc:
                strict_accept, strict_detail = False, str(exc)
        mutation_rows.append(
            {
                "name": name,
                "old_accept": old_accept,
                "old_detail": old_detail,
                "strict_accept": strict_accept,
                "strict_detail": strict_detail,
            }
        )

    control_rows: list[dict[str, Any]] = []
    for name, control in _legal_controls(bundle):
        try:
            validate_bundle(control)
            control_rows.append({"name": name, "strict_accept": True, "detail": "accepted"})
        except EvidenceError as exc:
            control_rows.append({"name": name, "strict_accept": False, "detail": str(exc)})

    old_false_accepts = sum(row["old_accept"] for row in mutation_rows)
    strict_false_accepts = sum(row["strict_accept"] for row in mutation_rows)
    controls_accepted = sum(row["strict_accept"] for row in control_rows)
    criteria = {
        "old_false_accepts_at_least_6": old_false_accepts >= 6,
        "strict_rejects_all_12": strict_false_accepts == 0,
        "canonical_accepted": canonical["pass"],
        "four_legal_controls_accepted": controls_accepted == 4,
        "independent_recompute_within_1e-12": canonical["independent_recompute_max_abs_diff"] <= 1e-12,
    }
    payload = bundle["payload"]
    return {
        "schema": AUDIT_SCHEMA,
        "task_key": TASK_KEY,
        "audited_task_key": AUDITED_TASK_KEY,
        "audited_commit": "43b27454c",
        "canonical": canonical,
        "mutations": mutation_rows,
        "legal_controls": control_rows,
        "summary": {
            "mutation_total": len(mutation_rows),
            "old_false_accepts": old_false_accepts,
            "strict_false_accepts": strict_false_accepts,
            "strict_rejects": len(mutation_rows) - strict_false_accepts,
            "legal_controls_accepted": controls_accepted,
            "legal_controls_total": len(control_rows),
            "criteria": criteria,
            "all_criteria_met": all(criteria.values()),
        },
        "archived_metrics": payload["metrics"],
        "findings": [
            {
                "severity": "high",
                "scope": "thread contract",
                "evidence": "all_threads_2 and all_threads_8 were accepted by the old payload-only checker",
                "statement": "The archived diagnostics require one intra-op thread; the old checker allowed every thread field to be changed together.",
            },
            {
                "severity": "high",
                "scope": "solver provenance",
                "evidence": "The old source hash covers only the checker; the strict bundle pins 13 checker/solver/test files.",
                "statement": "A checker-only hash cannot detect numerical source drift in the SUBOFF AD chain.",
            },
            {
                "severity": "high",
                "scope": "raw evidence binding",
                "evidence": "Coordinated gradient, FD-loss, and forward-loss mutations were internally consistent and accepted by the old checker.",
                "statement": "Internal consistency is not authenticity; the strict bundle pins both the exact payload file and canonical object hashes.",
            },
            {
                "severity": "medium",
                "scope": "original environment",
                "evidence": EXPECTED_ORIGINAL_ENVIRONMENT,
                "statement": "The original language and library versions were not recorded and cannot be retroactively attested.",
            },
            {
                "severity": "medium",
                "scope": "per-parameter BF16 optimization",
                "evidence": {"steps": 320, "parameter": "nose_len_mult", "relative_error": payload["metrics"]["max_bf16_param_rel"]},
                "statement": "The vector-level BF16 error is below 3%, but the worst parameter error is above 15%; unconstrained per-parameter optimization is not cleared.",
            },
            {
                "severity": "limitation",
                "scope": "engineering applicability",
                "evidence": "No towing-tank comparison, mesh-convergence study, or independent-model verification is part of this audit.",
                "statement": "Strict evidence acceptance is not engineering acceptance.",
            },
        ],
        "overstated_claims": [
            "The archived field name source_sha256 covers only the checker, not the numerical solver dependency chain.",
            "The archived checker recomputes metrics but cannot establish authenticity of internally consistent raw records.",
            "The original run environment is unknown; the audit environment must not be presented as the original environment.",
        ],
        "checks_not_run": [
            "remote solver rerun",
            "experimental SUBOFF C_T comparison",
            "mesh-convergence or turbulence-model sensitivity",
            "independent-model engineering verification",
            "multi-thread full envelope",
        ],
        "independence_limitation": "This audit was executed by the same executor and is not independent-model verification.",
        "disposition": "request_changes_for_provenance_use; strict_bundle_gate_accepts_the_archived_vector_envelope_with_notes",
    }


def render_markdown(result: dict[str, Any], bundle: dict[str, Any]) -> str:
    payload = bundle["payload"]
    metrics = payload["metrics"]
    summary = result["summary"]
    lines = [
        "# Strict provenance audit: full-SUBOFF BF16 long-horizon evidence",
        "",
        "## 1. Case and reference qualification",
        "",
        "The audited artifact is the archived FP64-forward SUBOFF bare-hull AD chain at L=8, Re=1000, with FP64, FP32, and BF16 backward arms at 40/80/160/320 steps. The FP64 AD chain is the numerical reference; central finite difference at 40 and 160 steps is an independent derivative check. Neither reference is towing-tank data, and no SUBOFF C_T accuracy or engineering-usability claim is made.",
        "",
        "## 2. Method",
        "",
        f"The audit independently recomputes every gradient relative-L2 value, FD gradient, summary metric, and gate with NumPy float64 norms. It then validates a bundle that pins the archived payload file, canonical payload object, {len(PINNED_SOURCE_SHA256)} checker/solver/test source files, {len(PINNED_SIDECAR_SHA256)} sidecars, the one-thread contract, and the audit environment. {len(MUTATIONS)} predeclared mutations compare the old payload-only checker with the strict bundle gate.",
        "",
        "## 3. Results",
        "",
        f"- Old checker false accepts: {summary['old_false_accepts']}/{summary['mutation_total']}.",
        f"- Strict gate false accepts: {summary['strict_false_accepts']}/{summary['mutation_total']}.",
        f"- Legal controls accepted: {summary['legal_controls_accepted']}/{summary['legal_controls_total']}.",
        f"- Independent recomputation maximum absolute difference: {result['canonical']['independent_recompute_max_abs_diff']:.3e} across {result['canonical']['independent_recompute_comparisons']} comparisons.",
        "",
        "| mutation | old accept | strict accept | strict rejection reason |",
        "|---|:---:|:---:|---|",
    ]
    for row in result["mutations"]:
        reason = row["strict_detail"].replace("|", "\\|")
        lines.append(f"| {row['name']} | {row['old_accept']} | {row['strict_accept']} | {reason} |")
    lines += [
        "",
        "### Archived numerical deviations",
        "",
        "| quantity | value | reference qualification | <3%? |",
        "|---|---:|---|:---:|",
        f"| max FP32 gradient rel L2 | {metrics['max_rel_fp32']:.6e} | vs archived FP64 AD | yes |",
        f"| max BF16 gradient rel L2 | {metrics['max_rel_bf16']:.6e} | vs archived FP64 AD | yes |",
        f"| max FP64 AD vs central FD rel L2 | {metrics['max_rel_fd']:.6e} | discrete directional derivative check | yes |",
        f"| max BF16 per-parameter rel error | {metrics['max_bf16_param_rel']:.6e} | vs archived FP64 AD | no |",
        "",
        f"The worst per-parameter value is `nose_len_mult` at 320 steps. The vector-level BF16 envelope is below 3%, but the {metrics['max_bf16_param_rel'] * 100:.2f}% per-parameter deviation exceeds the 15% unacceptable-error threshold for unconstrained parameter optimization.",
        "",
        "## 4. Figure",
        "",
        "![BF16 error curves and mutation acceptance](theme-adapp-1230-1335-01_audit.png)",
        "",
        "The left panel replots the archived real error curves; the right panel shows the old and strict mutation acceptance counts. No new flow field was computed in this evidence audit, so a field cloud map is not applicable.",
        "",
        "## 5. Notes and limitations",
        "",
        "- The original run did not record Python, Torch, or NumPy versions. The bundled environment is the audit environment only.",
        "- The old checker's `source_sha256` covers only itself; the strict bundle pins the direct numerical dependency chain.",
        "- The audit did not rerun the solver, compare against experiments, study mesh convergence, or perform independent-model verification.",
        "- The same executor performed this audit; independent review remains pending.",
        "",
        "## 6. Disposition",
        "",
        f"All predeclared audit criteria met: `{summary['all_criteria_met']}`. Disposition: `{result['disposition']}`. This is an evidence-integrity result, not an engineering acceptance result.",
        "",
    ]
    return "\n".join(lines)


def write_figure(result: dict[str, Any], bundle: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    payload = bundle["payload"]
    steps = [row["steps"] for row in payload["rows"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.plot(steps, [row["rel_fp32"] for row in payload["rows"]], "o-", label="FP32 VJP")
    ax.plot(steps, [row["rel_bf16"] for row in payload["rows"]], "o-", label="BF16 VJP")
    ax.axhline(GATE_FP32, color="C0", linestyle="--", label="FP32 gate")
    ax.axhline(GATE_BF16, color="C1", linestyle="--", label="BF16 gate")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(steps, [str(value) for value in steps])
    ax.set_xlabel("rollout steps")
    ax.set_ylabel("relative L2 gradient error vs FP64 AD")
    ax.set_title("archived numerical deviation")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    names = [row["name"] for row in result["mutations"]]
    old = [int(row["old_accept"]) for row in result["mutations"]]
    strict = [int(row["strict_accept"]) for row in result["mutations"]]
    x = list(range(len(names)))
    ax.bar([value - 0.2 for value in x], old, width=0.4, label="old checker accept")
    ax.bar([value + 0.2 for value in x], strict, width=0.4, label="strict gate accept")
    ax.set_xticks(x, [str(index + 1) for index in x])
    ax.set_xlabel("predeclared mutation index (see report table)")
    ax.set_ylabel("accepted (1) / rejected (0)")
    ax.set_ylim(-0.15, 1.15)
    ax.set_title("mutation acceptance")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="validate a strict bundle JSON")
    parser.add_argument("--write-bundle", action="store_true", help="write the canonical strict bundle")
    parser.add_argument("--audit", action="store_true", help="run the 12-mutation audit")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / TASK_KEY)
    args = parser.parse_args(argv)

    if args.check is not None:
        try:
            summary = validate_bundle(load_json_strict(args.check))
        except (EvidenceError, json.JSONDecodeError) as exc:
            print(json.dumps({"check": str(args.check), "pass": False, "error": str(exc)}))
            return 1
        print(json.dumps({"check": str(args.check), **summary}, sort_keys=True))
        return 0

    if args.write_bundle:
        bundle = build_bundle()
        validate_bundle(bundle)
        path = ROOT / BUNDLE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"bundle": BUNDLE_PATH, "pass": True}))
        return 0

    if args.audit:
        result = run_audit()
        bundle = build_bundle()
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{TASK_KEY}_audit_results.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        (out / f"{TASK_KEY}_REPORT.md").write_text(render_markdown(result, bundle), encoding="utf-8")
        write_figure(result, bundle, out / f"{TASK_KEY}_audit.png")
        print(json.dumps(result["summary"], sort_keys=True))
        return 0 if result["summary"]["all_criteria_met"] else 1

    parser.error("one of --check, --write-bundle, or --audit is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
