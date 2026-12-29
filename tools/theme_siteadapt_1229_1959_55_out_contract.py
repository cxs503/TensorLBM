"""Reproduce and verify the small-K direct-output contract.

The real kernel is always used.  The library loader is wrapped only to count
how many times an invalid call reaches the dispatch boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch

from tensorlbm.kernels import small_k_gemm as sk

SCHEMA = "tensorlbm.smallk_out_contract.v1"
SEED = 1959
INVALID_KINDS = (
    "out_equals_a",
    "out_equals_x",
    "overlap_a_view",
    "overlap_x_view",
    "non_tensor_out",
    "noncontiguous_out",
)
DTYPES = (torch.float32, torch.float64)
VALID_SHAPES = ((4, 4, 4), (19, 19, 64))


def _sha256_tensor(value: torch.Tensor) -> str:
    raw = value.detach().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _invalid_case(kind: str, dtype: torch.dtype, index: int) -> tuple[torch.Tensor, torch.Tensor, Any]:
    torch.manual_seed(SEED + index)
    if kind == "out_equals_a":
        a = torch.randn(4, 4, dtype=dtype)
        x = torch.randn(4, 4, dtype=dtype)
        return a, x, a
    if kind == "out_equals_x":
        a = torch.randn(4, 4, dtype=dtype)
        x = torch.randn(4, 3, dtype=dtype)
        return a, x, x
    if kind == "overlap_a_view":
        storage = torch.randn(17, dtype=dtype)
        a = storage[:16].view(4, 4)
        x = torch.randn(4, 4, dtype=dtype)
        return a, x, storage[1:17].view(4, 4)
    if kind == "overlap_x_view":
        a = torch.randn(4, 4, dtype=dtype)
        storage = torch.randn(13, dtype=dtype)
        x = storage[:12].view(4, 3)
        return a, x, storage[1:13].view(4, 3)
    if kind == "non_tensor_out":
        return torch.randn(4, 4, dtype=dtype), torch.randn(4, 3, dtype=dtype), None
    if kind == "noncontiguous_out":
        a = torch.randn(4, 4, dtype=dtype)
        x = torch.randn(4, 3, dtype=dtype)
        return a, x, torch.zeros(4, 6, dtype=dtype)[:, ::2]
    raise ValueError(kind)


def _counted_call(fn: Any) -> tuple[Any, int]:
    original = sk.library
    calls = 0

    def counted_library() -> Any:
        nonlocal calls
        calls += 1
        return original()

    sk.library = counted_library
    try:
        try:
            return fn(), calls, None
        except Exception as exc:  # noqa: BLE001 - preserve the public failure
            return None, calls, exc
    finally:
        sk.library = original


def run_invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    index = 0
    for dtype in DTYPES:
        for kind in INVALID_KINDS:
            a, x, out = _invalid_case(kind, dtype, index)
            index += 1
            before_a = _sha256_tensor(a)
            before_x = _sha256_tensor(x)
            reference = torch.mm(a, x)
            returned: Any = None
            exception: str | None = None
            returned, library_calls, error = _counted_call(
                lambda: sk.small_k_mm_out(a, x, out)
            )
            if error is not None:
                exception = type(error).__name__
            max_abs_error = None
            if isinstance(out, torch.Tensor) and tuple(out.shape) == tuple(reference.shape):
                max_abs_error = float((out - reference).abs().max())
            rows.append(
                {
                    "case": f"{str(dtype).split('.')[-1]}:{kind}",
                    "dtype": str(dtype),
                    "kind": kind,
                    "returned": returned,
                    "exception": exception,
                    "library_calls": library_calls,
                    "input_a_unchanged": _sha256_tensor(a) == before_a,
                    "input_x_unchanged": _sha256_tensor(x) == before_x,
                    "max_abs_error": max_abs_error,
                }
            )
    return rows


def run_valid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dtype in DTYPES:
        for shape_index, (r, k, n) in enumerate(VALID_SHAPES):
            torch.manual_seed(SEED + 100 + shape_index)
            a = torch.randn(r, k, dtype=dtype)
            x = torch.randn(k, n, dtype=dtype)
            out = torch.empty(r, n, dtype=dtype)
            reference = torch.mm(a, x)
            returned, library_calls, error = _counted_call(
                lambda: sk.small_k_mm_out(a, x, out)
            )
            if error is not None:
                raise error
            rows.append(
                {
                    "case": f"{str(dtype).split('.')[-1]}:{r}x{k}x{n}",
                    "dtype": str(dtype),
                    "shape": [r, k, n],
                    "returned": returned,
                    "library_calls": library_calls,
                    "bitwise_equal": torch.equal(out, reference),
                    "max_abs_error": float((out - reference).abs().max()),
                }
            )
    return rows


def evaluate(report: dict[str, Any], expect: str) -> bool:
    invalid = report["invalid_cases"]
    valid = report["valid_cases"]
    if expect == "vulnerable":
        exact_alias = [
            row for row in invalid if row["kind"] in ("out_equals_a", "out_equals_x")
        ]
        non_tensor = [row for row in invalid if row["kind"] == "non_tensor_out"]
        alias_ok = len(exact_alias) == 4 and all(
            row["returned"] is True
            and row["exception"] is None
            and (
                not row["input_a_unchanged"]
                if row["kind"] == "out_equals_a"
                else not row["input_x_unchanged"]
            )
            and row["max_abs_error"] is not None
            and row["max_abs_error"] > 1.0e-3
            for row in exact_alias
        )
        non_tensor_ok = len(non_tensor) == 2 and all(
            row["exception"] == "AttributeError" for row in non_tensor
        )
        passed = bool(alias_ok and non_tensor_ok)
        report["gate"] = {
            "expect": expect,
            "passed": passed,
            "exact_alias_corrupted": sum(
                row["returned"] is True
                and row["max_abs_error"] is not None
                and row["max_abs_error"] > 1.0e-3
                for row in exact_alias
            ),
            "non_tensor_attribute_errors": sum(
                row["exception"] == "AttributeError" for row in non_tensor
            ),
        }
        return passed
    if expect == "fixed":
        invalid_ok = len(invalid) == 12 and all(
            row["returned"] is False
            and row["exception"] is None
            and row["input_a_unchanged"]
            and row["input_x_unchanged"]
            and row["library_calls"] == 0
            for row in invalid
        )
        valid_ok = len(valid) == 4 and all(
            row["returned"] is True and row["bitwise_equal"] for row in valid
        )
        passed = bool(invalid_ok and valid_ok)
        report["gate"] = {
            "expect": expect,
            "passed": passed,
            "invalid_fail_closed": sum(
                row["returned"] is False
                and row["exception"] is None
                and row["input_a_unchanged"]
                and row["input_x_unchanged"]
                and row["library_calls"] == 0
                for row in invalid
            ),
            "valid_bitwise_equal": sum(
                row["returned"] is True and row["bitwise_equal"] for row in valid
            ),
        }
        return passed
    raise ValueError(expect)


def run(expect: str) -> dict[str, Any]:
    available = sk.library() is not None
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "source_commit": _source_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "seed": SEED,
        "kernel_available": available,
        "invalid_cases": run_invalid_cases(),
        "valid_cases": run_valid_cases(),
    }
    if available:
        evaluate(report, expect)
    else:
        report["gate"] = {"expect": expect, "passed": False, "reason": "kernel unavailable"}
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expect", choices=("vulnerable", "fixed"), default="fixed")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if args.out is None:
            parser.error("--check requires --out")
        report = json.loads(args.out.read_text(encoding="utf-8"))
        if report.get("schema") != SCHEMA:
            raise ValueError("unexpected schema")
        passed = evaluate(report, args.expect)
    else:
        if args.out is None:
            parser.error("--out is required")
        report = run(args.expect)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        passed = bool(report["gate"]["passed"])
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "expect": args.expect,
                "passed": passed,
                "gate": report["gate"],
                "kernel_available": report["kernel_available"],
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
