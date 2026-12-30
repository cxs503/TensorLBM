"""Audit the SME GEMM preallocated-output contracts.

The native library is replaced by an ABI dispatch probe that records calls and
returns success without reading or writing tensor memory.  This tool therefore
proves only whether invalid outputs reach the native entry point; it does not
claim native numerical correctness, performance, or hardware availability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from tensorlbm.kernels import sme_bf16_gemm, sme_f64_gemm

TASK_KEY = "theme-siteadapt-1230-2018-37"


class _DispatchProbe:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def _record(self, a: int, x: int, out: int, m: int, k: int, n: int, threads: int) -> int:
        self.calls.append(
            {
                "a_ptr": int(a),
                "x_ptr": int(x),
                "out_ptr": int(out),
                "m": int(m),
                "k": int(k),
                "n": int(n),
                "threads": int(threads),
            }
        )
        return 0

    def sme_f64_gemm(self, a: int, x: int, out: int, m: int, k: int, n: int, threads: int) -> int:
        return self._record(a, x, out, m, k, n, threads)

    def sme_bf16_gemm(self, a: int, x: int, out: int, m: int, k: int, n: int, threads: int) -> int:
        return self._record(a, x, out, m, k, n, threads)


def _span(value: torch.Tensor) -> tuple[int, int]:
    start = int(value.data_ptr())
    return start, start + int(value.numel()) * int(value.element_size())


def _overlap_bytes(left: torch.Tensor, right: torch.Tensor) -> int:
    left_start, left_end = _span(left)
    right_start, right_end = _span(right)
    return max(0, min(left_end, right_end) - max(left_start, right_start))


def _relation(name: str, a: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> dict[str, Any]:
    return {
        "shares_storage_a": a.untyped_storage().data_ptr() == out.untyped_storage().data_ptr(),
        "shares_storage_x": x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr(),
        "same_data_ptr_a": a.data_ptr() == out.data_ptr(),
        "same_data_ptr_x": x.data_ptr() == out.data_ptr(),
        "overlap_bytes_a": _overlap_bytes(a, out),
        "overlap_bytes_x": _overlap_bytes(x, out),
    }


def _f64_alias_case(kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if kind == "a_full":
        base = torch.ones(8, dtype=torch.float64)
        return base.view(2, 4), torch.ones(4, 2, dtype=torch.float64), base[:4].view(2, 2)
    if kind == "a_shifted":
        base = torch.ones(12, dtype=torch.float64)
        return base[:8].view(2, 4), torch.ones(4, 2, dtype=torch.float64), base[2:6].view(2, 2)
    if kind == "x_full":
        base = torch.ones(8, dtype=torch.float64)
        return torch.ones(2, 4, dtype=torch.float64), base.view(4, 2), base[:4].view(2, 2)
    if kind == "x_shifted":
        base = torch.ones(12, dtype=torch.float64)
        return torch.ones(2, 4, dtype=torch.float64), base[:8].view(4, 2), base[2:6].view(2, 2)
    raise ValueError(kind)


def _bf16_alias_case(kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if kind == "a_full":
        base = torch.ones(8, dtype=torch.bfloat16)
        return base.view(2, 4), torch.ones(4, 2, dtype=torch.bfloat16), base.view(torch.float32).view(2, 2)
    if kind == "a_shifted":
        base = torch.ones(12, dtype=torch.bfloat16)
        return (
            base[:8].view(2, 4),
            torch.ones(4, 2, dtype=torch.bfloat16),
            base[2:10].view(torch.float32).view(2, 2),
        )
    if kind == "x_full":
        base = torch.ones(8, dtype=torch.bfloat16)
        return torch.ones(2, 4, dtype=torch.bfloat16), base.view(4, 2), base.view(torch.float32).view(2, 2)
    if kind == "x_shifted":
        base = torch.ones(12, dtype=torch.bfloat16)
        return (
            torch.ones(2, 4, dtype=torch.bfloat16),
            base[:8].view(4, 2),
            base[2:10].view(torch.float32).view(2, 2),
        )
    raise ValueError(kind)


def _cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for module_name, module, builder, dtype in (
        ("sme_f64_gemm", sme_f64_gemm, _f64_alias_case, torch.float64),
        ("sme_bf16_gemm", sme_bf16_gemm, _bf16_alias_case, torch.bfloat16),
    ):
        for kind in ("a_full", "a_shifted", "x_full", "x_shifted"):
            a, x, out = builder(kind)
            cases.append(
                {
                    "name": module_name + "_alias_" + kind,
                    "module": module_name,
                    "category": "alias",
                    "call": module.try_sme_f64_mm_out if module is sme_f64_gemm else module.try_sme_bf16_mm_out,
                    "a": a,
                    "x": x,
                    "out": out,
                    "input_dtype": str(dtype),
                }
            )
        out_dtype = torch.float64 if module is sme_f64_gemm else torch.float32
        for layout in ("contiguous", "a_noncontiguous", "x_noncontiguous", "both_noncontiguous"):
            a = torch.ones(2, 4, dtype=dtype)
            x = torch.ones(4, 2, dtype=dtype)
            if layout in ("a_noncontiguous", "both_noncontiguous"):
                a = torch.ones(2, 8, dtype=dtype)[:, ::2]
            if layout in ("x_noncontiguous", "both_noncontiguous"):
                x = torch.ones(8, 2, dtype=dtype)[::2, :]
            out = torch.empty(2, 2, dtype=out_dtype)
            cases.append(
                {
                    "name": module_name + "_valid_" + layout,
                    "module": module_name,
                    "category": "valid",
                    "call": module.try_sme_f64_mm_out if module is sme_f64_gemm else module.try_sme_bf16_mm_out,
                    "a": a,
                    "x": x,
                    "out": out,
                    "input_dtype": str(dtype),
                }
            )
    for module_name, module in (("sme_f64_gemm", sme_f64_gemm), ("sme_bf16_gemm", sme_bf16_gemm)):
        a = torch.ones(2, 4, dtype=torch.float64 if module is sme_f64_gemm else torch.bfloat16)
        x = torch.ones(4, 2, dtype=a.dtype)
        for kind, out in (("none", None), ("list", [[1.0, 2.0], [3.0, 4.0]]), ("object", object())):
            cases.append(
                {
                    "name": module_name + "_non_tensor_" + kind,
                    "module": module_name,
                    "category": "non_tensor",
                    "call": module.try_sme_f64_mm_out if module is sme_f64_gemm else module.try_sme_bf16_mm_out,
                    "a": a,
                    "x": x,
                    "out": out,
                    "input_dtype": str(a.dtype),
                }
            )
    return cases


def _run_case(case: dict[str, Any]) -> dict[str, Any]:
    module = sme_f64_gemm if case["module"] == "sme_f64_gemm" else sme_bf16_gemm
    probe = _DispatchProbe()
    state: dict[str, Any] = {"library_calls": 0}

    def library() -> _DispatchProbe:
        state["library_calls"] += 1
        return probe

    original = module.library
    module.library = library
    returned: bool | None = None
    exception: str | None = None
    try:
        returned = bool(case["call"](case["a"], case["x"], case["out"], threads=1))
    except Exception as exc:  # noqa: BLE001 - the audit records the public failure mode
        exception = type(exc).__name__
    finally:
        module.library = original

    row: dict[str, Any] = {
        "name": case["name"],
        "module": case["module"],
        "category": case["category"],
        "input_dtype": case["input_dtype"],
        "returned": returned,
        "exception": exception,
        "library_calls": state["library_calls"],
        "kernel_calls": len(probe.calls),
    }
    if isinstance(case["out"], torch.Tensor):
        row["out_dtype"] = str(case["out"].dtype)
        row["out_shape"] = list(case["out"].shape)
        row["out_contiguous"] = case["out"].is_contiguous()
        row.update(_relation("out", case["a"], case["x"], case["out"]))
        if probe.calls:
            call = probe.calls[0]
            row["kernel_saw_alias_a"] = call["a_ptr"] == call["out_ptr"]
            row["kernel_saw_alias_x"] = call["x_ptr"] == call["out_ptr"]
    return row


def _source_hashes() -> dict[str, str]:
    return {
        name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for name, module in (("sme_f64_gemm", sme_f64_gemm), ("sme_bf16_gemm", sme_bf16_gemm))
    }


def run_audit() -> dict[str, Any]:
    rows = [_run_case(case) for case in _cases()]
    alias = [row for row in rows if row["category"] == "alias"]
    non_tensor = [row for row in rows if row["category"] == "non_tensor"]
    valid = [row for row in rows if row["category"] == "valid"]
    return {
        "task_key": TASK_KEY,
        "probe": "abi_dispatch_only_no_tensor_io",
        "source_sha256": _source_hashes(),
        "cases": rows,
        "summary": {
            "alias_cases": len(alias),
            "alias_reached_kernel": sum(row["kernel_calls"] == 1 for row in alias),
            "alias_rejected_before_library": sum(
                row["returned"] is False and row["library_calls"] == 0 and row["kernel_calls"] == 0
                for row in alias
            ),
            "non_tensor_cases": len(non_tensor),
            "non_tensor_returned_false": sum(row["returned"] is False for row in non_tensor),
            "non_tensor_raised": sum(row["exception"] is not None for row in non_tensor),
            "f64_non_tensor_raised": sum(
                row["module"] == "sme_f64_gemm" and row["exception"] is not None for row in non_tensor
            ),
            "valid_controls": len(valid),
            "valid_called_kernel_once": sum(
                row["returned"] is True and row["library_calls"] == 1 and row["kernel_calls"] == 1
                for row in valid
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
