#!/usr/bin/env python3
"""Fail-fast configuration probe for the T08 CPU GEMM microbenchmark."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUBJECT = ROOT / "benchmarks" / "t08_cpu_gemm_micro_history" / "theme_siteadapt_t08_micro.py"
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TENSORLBM_SMALL_K_THREADS",
)


class SideEffectReached(RuntimeError):
    """Raised when an invalid configuration reaches a benchmark side effect."""


class BenchmarkEntered(RuntimeError):
    """Raised by the probe after a valid configuration enters the benchmark."""


def _load_subject() -> Any:
    source = str(ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    spec = importlib.util.spec_from_file_location("t08_config_probe_subject", SUBJECT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load benchmark module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _invalid_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("threads_true", {"threads": True}),
        ("threads_false", {"threads": False}),
        ("threads_zero", {"threads": 0}),
        ("threads_negative", {"threads": -1}),
        ("threads_float", {"threads": 1.0}),
        ("threads_string", {"threads": "1"}),
        ("threads_none", {"threads": None}),
        ("repeats_true", {"repeats": True}),
        ("repeats_two", {"repeats": 2}),
        ("repeats_float", {"repeats": 3.0}),
        ("repeats_string", {"repeats": "3"}),
        ("repeats_none", {"repeats": None}),
        ("warmup_true", {"warmup": True}),
        ("warmup_false", {"warmup": False}),
        ("warmup_negative", {"warmup": -1}),
        ("warmup_float", {"warmup": 1.0}),
        ("warmup_string", {"warmup": "1"}),
        ("warmup_none", {"warmup": None}),
        ("seed_true", {"seed": True}),
        ("seed_false", {"seed": False}),
        ("seed_float", {"seed": 1.0}),
        ("seed_string", {"seed": "1"}),
        ("seed_none", {"seed": None}),
        ("duration_true", {"max_duration_s": True}),
        ("duration_false", {"max_duration_s": False}),
        ("duration_zero", {"max_duration_s": 0}),
        ("duration_negative", {"max_duration_s": -1}),
        ("duration_nan", {"max_duration_s": float("nan")}),
        ("duration_inf", {"max_duration_s": float("inf")}),
        ("duration_negative_inf", {"max_duration_s": float("-inf")}),
        ("duration_string", {"max_duration_s": "10"}),
        ("duration_none", {"max_duration_s": None}),
        ("git_sha_empty", {"git_sha": ""}),
        ("git_sha_short", {"git_sha": "a" * 39}),
        ("git_sha_uppercase", {"git_sha": "A" * 40}),
        ("git_sha_nonhex", {"git_sha": "g" * 40}),
        ("git_sha_integer", {"git_sha": 123}),
        ("git_sha_bool", {"git_sha": True}),
    ]


def _valid_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        (
            "minimal",
            {
                "threads": 1,
                "repeats": 3,
                "warmup": 0,
                "seed": 0,
                "max_duration_s": 10,
                "git_sha": None,
            },
        ),
        (
            "defaults",
            {
                "threads": 1,
                "repeats": 7,
                "warmup": 2,
                "seed": 20261229,
                "max_duration_s": 10.0,
                "git_sha": "a" * 40,
            },
        ),
        (
            "two_threads",
            {
                "threads": 2,
                "repeats": 4,
                "warmup": 1,
                "seed": 42,
                "max_duration_s": 10.5,
                "git_sha": "0123456789abcdef" * 2 + "01234567",
            },
        ),
        (
            "negative_seed",
            {
                "threads": 1,
                "repeats": 3,
                "warmup": 0,
                "seed": -1,
                "max_duration_s": 1,
                "git_sha": None,
            },
        ),
        (
            "large_repeats",
            {
                "threads": 1,
                "repeats": 100,
                "warmup": 10,
                "seed": 2**31,
                "max_duration_s": 0.5,
                "git_sha": "f" * 40,
            },
        ),
        (
            "zero_seed",
            {
                "threads": 1,
                "repeats": 3,
                "warmup": 0,
                "seed": 0,
                "max_duration_s": 10.0,
                "git_sha": None,
            },
        ),
    ]


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _env_snapshot() -> dict[str, str]:
    return {name: os.environ.get(name, "<unset>") for name in THREAD_ENV}


def _restore_env(snapshot: dict[str, str]) -> None:
    for name, value in snapshot.items():
        if value == "<unset>":
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _run_invalid(module: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    before = _env_snapshot()
    calls = {"kernel_status": 0, "set_num_threads": 0}

    def kernel_status() -> dict[str, Any]:
        calls["kernel_status"] += 1
        raise SideEffectReached("kernel status probe reached")

    def set_num_threads(threads: int) -> None:
        calls["set_num_threads"] += 1
        raise SideEffectReached("torch.set_num_threads reached")

    original_kernel_status = module._kernel_status
    original_set_num_threads = module.torch.set_num_threads
    module._kernel_status = kernel_status
    module.torch.set_num_threads = set_num_threads
    observed: dict[str, Any]
    try:
        module.run_benchmark(**kwargs)
        observed = {"error_type": None, "error_message": "configuration accepted"}
    except Exception as exc:  # probe records the public failure mode
        observed = {"error_type": type(exc).__name__, "error_message": str(exc)}
    after = _env_snapshot()
    module._kernel_status = original_kernel_status
    module.torch.set_num_threads = original_set_num_threads
    _restore_env(before)

    changed = sorted(name for name in THREAD_ENV if before[name] != after[name])
    passed = (
        observed["error_type"] == "ValueError"
        and calls == {"kernel_status": 0, "set_num_threads": 0}
        and not changed
    )
    return {
        "kwargs": kwargs,
        "observed": observed,
        "kernel_status_called": calls["kernel_status"],
        "set_num_threads_called": calls["set_num_threads"],
        "environment_changed": changed,
        "passed": passed,
    }


def _run_valid(module: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    before = _env_snapshot()
    calls = {"kernel_status": 0, "set_num_threads": 0}

    def kernel_status() -> dict[str, Any]:
        calls["kernel_status"] += 1
        raise BenchmarkEntered("valid configuration entered benchmark")

    def set_num_threads(threads: int) -> None:
        calls["set_num_threads"] += 1

    original_kernel_status = module._kernel_status
    original_set_num_threads = module.torch.set_num_threads
    module._kernel_status = kernel_status
    module.torch.set_num_threads = set_num_threads
    observed: dict[str, Any]
    try:
        module.run_benchmark(**kwargs)
        observed = {"error_type": None, "error_message": "configuration accepted"}
    except Exception as exc:
        observed = {"error_type": type(exc).__name__, "error_message": str(exc)}
    actual_env = _env_snapshot()
    module._kernel_status = original_kernel_status
    module.torch.set_num_threads = original_set_num_threads
    _restore_env(before)

    expected_env = {name: str(kwargs["threads"]) for name in THREAD_ENV}
    env_ok = actual_env == expected_env
    passed = (
        observed["error_type"] == "BenchmarkEntered"
        and calls == {"kernel_status": 1, "set_num_threads": 1}
        and env_ok
    )
    return {
        "kwargs": kwargs,
        "observed": observed,
        "kernel_status_called": calls["kernel_status"],
        "set_num_threads_called": calls["set_num_threads"],
        "environment_expected": expected_env,
        "environment_actual": actual_env,
        "passed": passed,
    }


def run_probe() -> dict[str, Any]:
    module = _load_subject()
    invalid = []
    for name, kwargs in _invalid_cases():
        result = _run_invalid(module, copy.deepcopy(kwargs))
        invalid.append({"name": name, **_json_safe(result)})
    valid = []
    for name, kwargs in _valid_cases():
        result = _run_valid(module, copy.deepcopy(kwargs))
        valid.append({"name": name, **_json_safe(result)})
    invalid_passed = sum(row["passed"] for row in invalid)
    valid_passed = sum(row["passed"] for row in valid)
    return {
        "schema_version": "tensorlbm.siteadapt.t08.config-probe.v1",
        "kind": "t08_config_fail_fast_probe",
        "subject": "benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py",
        "summary": {
            "invalid_total": len(invalid),
            "invalid_passed": invalid_passed,
            "invalid_failed": len(invalid) - invalid_passed,
            "valid_total": len(valid),
            "valid_passed": valid_passed,
            "valid_failed": len(valid) - valid_passed,
            "overall_pass": invalid_passed == len(invalid) and valid_passed == len(valid),
        },
        "invalid_cases": invalid,
        "valid_cases": valid,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run the configuration contract probe")
    parser.add_argument("--out", type=Path, help="write the JSON evidence to this path")
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    report = run_probe()
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_name(args.out.name + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.out)
    sys.stdout.write(payload)
    return 0 if report["summary"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
