#!/usr/bin/env python3
"""Audit the runtime request contract of the sharded SUBOFF AD entry point.

The invalid matrix is predeclared.  Guarded probes replace process-group startup with a
sentinel, so a contract rejection must happen before any distributed runtime is touched.
Legal controls record bit patterns rather than timings and are intended to be unchanged by
the hardening.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import SuboffAdConfig
from tensorlbm.suboff_ad_shard import run_rank

SCHEMA = "suboff-ad-runtime-request-audit/1"
BASE_CONFIG: dict[str, Any] = {
    "L": 4.0,
    "n_steps": 1,
    "device": "cpu",
    "dtype": "float64",
    "solver": "gemm",
    "form": "split",
    "backward_precision": "float64",
    "checkpoint": False,
    "mults": {},
}
INVALID_CASES: list[dict[str, Any]] = [
    {"name": "steps_zero", "field": "steps", "kwargs": {"steps": 0}},
    {"name": "steps_negative", "field": "steps", "kwargs": {"steps": -1}},
    {"name": "steps_float", "field": "steps", "kwargs": {"steps": 1.5}},
    {"name": "steps_bool", "field": "steps", "kwargs": {"steps": True}},
    {"name": "steps_nan", "field": "steps", "kwargs": {"steps": float("nan")}},
    {"name": "steps_inf", "field": "steps", "kwargs": {"steps": float("inf")}},
    {"name": "fwd_steps_negative", "field": "fwd_steps", "kwargs": {"fwd_steps": -1}},
    {"name": "fwd_steps_float", "field": "fwd_steps", "kwargs": {"fwd_steps": 1.5}},
    {"name": "fwd_steps_bool", "field": "fwd_steps", "kwargs": {"fwd_steps": True}},
    {"name": "fd_rel_zero", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": 0.0}},
    {"name": "fd_rel_negative", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": -1e-2}},
    {"name": "fd_rel_nan", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": float("nan")}},
    {"name": "fd_rel_inf", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": float("inf")}},
    {"name": "fd_rel_empty", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": ""}},
    {"name": "fd_rel_trailing_comma", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": "1e-2,"}},
    {"name": "fd_param_unknown", "field": "fd_params", "kwargs": {"fd_params": ("not_a_param",), "fd_rel": 1e-2}},
    {"name": "fd_params_none", "field": "fd_params", "kwargs": {"fd_params": None, "fd_rel": 1e-2}},
    {"name": "fd_rel_mixed_nan", "field": "fd_rel", "kwargs": {"fd_params": ("r_over_l",), "fd_rel": "1e-2,nan"}},
]
LEGAL_CASES: list[dict[str, Any]] = [
    {"name": "steps_1", "kwargs": {"steps": 1}},
    {"name": "steps_2", "kwargs": {"steps": 2}},
    {"name": "fwd_steps_1", "kwargs": {"steps": 1, "fwd_steps": 1}},
    {"name": "fd_rel_1e_2", "kwargs": {"steps": 1, "fd_params": ("r_over_l",), "fd_rel": 1e-2}},
    {"name": "fd_rel_1e_3", "kwargs": {"steps": 1, "fd_params": ("r_over_l",), "fd_rel": "1e-3"}},
]


class StartupEntered(RuntimeError):
    """Sentinel raised if an invalid request reaches process-group startup."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bits(value: float | None) -> str | None:
    return None if value is None else struct.pack(">d", float(value)).hex()


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _clear_dist_env() -> dict[str, str | None]:
    names = ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    saved = {name: os.environ.pop(name, None) for name in names}
    return saved


def _restore_dist_env(saved: dict[str, str | None]) -> None:
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _run_invalid(case: dict[str, Any], *, guarded: bool) -> dict[str, Any]:
    saved = _clear_dist_env()
    original = None
    if guarded:
        import tensorlbm.suboff_ad_shard as shard

        original = shard.dist.init_process_group

        def sentinel(*args: Any, **kwargs: Any) -> None:
            raise StartupEntered("process-group startup reached")

        shard.dist.init_process_group = sentinel
    try:
        cfg = SuboffAdConfig(**BASE_CONFIG)
        world_size = 2 if guarded else 1
        record = run_rank(cfg, 0, world_size, threads=1, **case["kwargs"])
        return {
            "name": case["name"],
            "field": case["field"],
            "outcome": "returned",
            "loss": record.get("loss"),
            "loss_finite": _finite(record.get("loss")),
            "steps": record.get("steps"),
            "fwd_steps": record.get("fwd_steps"),
            "fd": _json_safe(record.get("fd", {})),
        }
    except Exception as exc:  # the audit records the public failure mode
        return {
            "name": case["name"],
            "field": case["field"],
            "outcome": type(exc).__name__,
            "message": str(exc)[:240],
            "pre_startup_value_error": guarded and isinstance(exc, ValueError),
        }
    finally:
        if original is not None:
            import tensorlbm.suboff_ad_shard as shard

            shard.dist.init_process_group = original
        _restore_dist_env(saved)


def _run_legal(case: dict[str, Any]) -> dict[str, Any]:
    cfg = SuboffAdConfig(**BASE_CONFIG)
    record = run_rank(cfg, 0, 1, threads=1, **case["kwargs"])
    gradient_bits = {name: _bits(record["grads"][name]) for name in DIFF_PARAM_NAMES}
    gradient_hash = hashlib.sha256(
        json.dumps(gradient_bits, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fd_values = []
    for by_step in record.get("fd", {}).values():
        for row in by_step.values():
            fd_values.append(
                {
                    "g_fd_bits": _bits(row["g_fd"]),
                    "g_ad_bits": _bits(row["g_ad"]),
                    "rel_err_bits": _bits(row["rel_err"]),
                }
            )
    return {
        "name": case["name"],
        "loss_bits": _bits(record["loss"]),
        "fx_bits": [_bits(value) for value in record["fx"]],
        "gradient_bits": gradient_bits,
        "gradient_sha256": gradient_hash,
        "fd_values": fd_values,
        "all_finite": bool(
            _finite(record["loss"])
            and all(_finite(value) for value in record["fx"])
            and all(value is None or _finite(value) for value in record["grads"].values())
            and all(
                _finite(row[key])
                for by_step in record.get("fd", {}).values()
                for row in by_step.values()
                for key in ("g_fd", "g_ad", "rel_err")
            )
        ),
    }


def run_audit(repo_root: Path) -> dict[str, Any]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        unguarded = [_run_invalid(case, guarded=False) for case in INVALID_CASES]
        guarded = [_run_invalid(case, guarded=True) for case in INVALID_CASES]
        legal = [_run_legal(case) for case in LEGAL_CASES]
    finally:
        torch.set_num_threads(previous_threads)
    subject = repo_root / "src/tensorlbm/suboff_ad_shard.py"
    return {
        "schema": SCHEMA,
        "subject_sha256": _sha256(subject),
        "base_config": BASE_CONFIG,
        "invalid_unguarded": unguarded,
        "invalid_guarded": guarded,
        "legal_controls": legal,
        "summary": {
            "invalid_cases": len(INVALID_CASES),
            "unguarded_returned": sum(row["outcome"] == "returned" for row in unguarded),
            "unguarded_raised": sum(row["outcome"] != "returned" for row in unguarded),
            "guarded_pre_startup_value_errors": sum(
                row.get("pre_startup_value_error", False) for row in guarded
            ),
            "guarded_startup_sentinels": sum(row["outcome"] == "StartupEntered" for row in guarded),
            "legal_controls": len(legal),
            "legal_all_finite": all(row["all_finite"] for row in legal),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    payload = run_audit(repo_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
