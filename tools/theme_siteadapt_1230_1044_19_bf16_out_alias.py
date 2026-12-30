"""Reproduce and gate storage-alias corruption in the BF16/FP64 out API.

The output buffer is FP64 while the inputs are BF16.  PyTorch dtype views can
therefore make ``out`` and an input share storage even though their dtypes and
shapes differ.  A safe out API must reject that case before clearing ``out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.kernels import theme_siteadapt_1229_1646_02_bf16_fp64_gemm as op

SCHEMA = "theme-siteadapt-1230-1044-19/bf16-out-alias/v1"
SEED = 104419
ALIAS_KINDS = ("A", "X")
ALIAS_LAYOUTS = ("exact", "shifted", "transposed")
VALID_SHAPES = ((1, 1, 1), (2, 8, 3), (3, 19, 4), (5, 37, 2))
VALID_CHUNKS = (1, 7, 128)


def _sha256_tensor(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _source_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _operator_source_sha256() -> str:
    return hashlib.sha256(Path(op.__file__).read_bytes()).hexdigest()


def _random_bf16(shape: tuple[int, int], generator: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(torch.bfloat16)


def _alias_tensors(kind: str, layout: str, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one FP64 output sharing storage with BF16 input ``kind``."""

    m, n = 2, 3
    k = 4 * (n if kind == "A" else m)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if layout == "shifted":
        base = torch.empty(m * n + 4, dtype=torch.float64)
        out = base[: m * n].view(m, n)
        flat_bf16 = base[4:].view(torch.bfloat16)
    else:
        base = torch.empty(m * n, dtype=torch.float64)
        out = base.view(m, n)
        flat_bf16 = base.view(torch.bfloat16)

    if kind == "A":
        aliased = (
            flat_bf16.view(k, m).t()
            if layout == "transposed"
            else flat_bf16.view(m, k)
        )
        other = _random_bf16((k, n), generator)
        a, x = aliased, other
    else:
        aliased = (
            flat_bf16.view(n, k).t()
            if layout == "transposed"
            else flat_bf16.view(k, n)
        )
        other = _random_bf16((m, k), generator)
        a, x = other, aliased

    aliased.copy_(_random_bf16(tuple(aliased.shape), generator))
    return a, x, out


def run_alias_case(kind: str, layout: str, index: int) -> dict[str, Any]:
    a, x, out = _alias_tensors(kind, layout, SEED + index)
    before_a = _sha256_tensor(a)
    before_x = _sha256_tensor(x)
    before_out = _sha256_tensor(out)
    reference = op.bf16_mm_fp64(a, x, k_chunk=5)
    returned: Any = None
    exception: str | None = None
    try:
        returned = op.bf16_mm_fp64_out(a, x, out, k_chunk=5)
    except Exception as exc:  # noqa: BLE001 - evidence records the public failure type
        exception = type(exc).__name__

    finite = bool(torch.isfinite(out).all())
    max_abs_error = float((out - reference).abs().max()) if finite else None
    return {
        "case": f"{kind}:{layout}",
        "input_kind": kind,
        "layout": layout,
        "shape": [int(a.shape[0]), int(a.shape[1]), int(x.shape[1])],
        "returned_is_out": returned is out,
        "exception": exception,
        "input_a_unchanged": _sha256_tensor(a) == before_a,
        "input_x_unchanged": _sha256_tensor(x) == before_x,
        "out_bitwise_unchanged": _sha256_tensor(out) == before_out,
        "all_zero": bool(finite and torch.count_nonzero(out) == 0),
        "max_abs_error": max_abs_error,
    }


def run_valid_case(shape: tuple[int, int, int], k_chunk: int, index: int) -> dict[str, Any]:
    m, k, n = shape
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1000 + index)
    a = _random_bf16((m, k), generator)
    x = _random_bf16((k, n), generator)
    out = torch.randn((m, n), generator=generator, dtype=torch.float64)
    before_a = _sha256_tensor(a)
    before_x = _sha256_tensor(x)
    reference = op.bf16_mm_fp64(a, x, k_chunk=k_chunk)
    returned = op.bf16_mm_fp64_out(a, x, out, k_chunk=k_chunk)
    return {
        "case": f"{m}x{k}x{n}:chunk{k_chunk}",
        "shape": [m, k, n],
        "k_chunk": k_chunk,
        "returned_is_out": returned is out,
        "bitwise_equal": _sha256_tensor(out) == _sha256_tensor(reference),
        "max_abs_error": float((out - reference).abs().max()),
        "input_a_unchanged": _sha256_tensor(a) == before_a,
        "input_x_unchanged": _sha256_tensor(x) == before_x,
    }


def evaluate(report: dict[str, Any], expect: str) -> bool:
    alias_cases = report["alias_cases"]
    valid_cases = report["valid_cases"]
    if expect == "vulnerable":
        exact = [row for row in alias_cases if row["layout"] == "exact"]
        corrupted = [
            row
            for row in exact
            if row["exception"] is None
            and row["returned_is_out"]
            and row["all_zero"]
            and row["max_abs_error"] is not None
            and row["max_abs_error"] > 1.0
            and not row["out_bitwise_unchanged"]
            and (
                not row["input_a_unchanged"]
                if row["input_kind"] == "A"
                else not row["input_x_unchanged"]
            )
        ]
        passed = len(exact) == 2 and len(corrupted) == 2
        report["gate"] = {
            "expect": expect,
            "passed": passed,
            "exact_alias_corrupted": len(corrupted),
            "exact_alias_expected": 2,
        }
        return passed
    if expect == "fixed":
        alias_ok = [
            row
            for row in alias_cases
            if row["exception"] == "ValueError"
            and not row["returned_is_out"]
            and row["input_a_unchanged"]
            and row["input_x_unchanged"]
            and row["out_bitwise_unchanged"]
        ]
        valid_ok = [
            row
            for row in valid_cases
            if row["returned_is_out"]
            and row["bitwise_equal"]
            and row["input_a_unchanged"]
            and row["input_x_unchanged"]
        ]
        passed = len(alias_cases) == 6 and len(alias_ok) == 6 and len(valid_cases) == 12 and len(valid_ok) == 12
        report["gate"] = {
            "expect": expect,
            "passed": passed,
            "alias_fail_closed": len(alias_ok),
            "alias_expected": 6,
            "valid_bitwise_equal": len(valid_ok),
            "valid_expected": 12,
        }
        return passed
    raise ValueError(expect)


def run(expect: str) -> dict[str, Any]:
    alias_cases = [
        run_alias_case(kind, layout, index)
        for index, (kind, layout) in enumerate(
            (kind, layout) for kind in ALIAS_KINDS for layout in ALIAS_LAYOUTS
        )
    ]
    valid_cases = [
        run_valid_case(shape, chunk, index)
        for index, (shape, chunk) in enumerate(
            (shape, chunk) for shape in VALID_SHAPES for chunk in VALID_CHUNKS
        )
    ]
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "source_commit": _source_commit(),
        "operator_source_sha256": _operator_source_sha256(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "seed": SEED,
        "alias_cases": alias_cases,
        "valid_cases": valid_cases,
    }
    evaluate(report, expect)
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
        ok = report.get("schema") == SCHEMA and evaluate(report, args.expect)
        print(json.dumps({"ok": ok, "gate": report["gate"]}, ensure_ascii=False))
        return 0 if ok else 1
    report = run(args.expect)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"gate": report["gate"]}, ensure_ascii=False))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
