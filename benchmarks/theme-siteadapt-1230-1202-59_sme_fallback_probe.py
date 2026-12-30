"""Real-CPU probe for the unavailable-SME FP64 fallback contract.

The probe deliberately disables the optional SME path so the fallback is exercised on
any CPU.  It does not replace either backend: the optional small-K kernel is used only
when the production fallback itself selects it.  A Python profiler counts real calls to
that kernel without changing its behavior.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import torch

from tensorlbm.kernels import small_k_gemm, sme_f64_gemm


SHAPES = ((19, 19, 257), (19, 29, 1000), (3, 5, 7))
SEEDS = (1, 2, 3, 4, 5, 31)
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "kernels" / "sme_f64_gemm.py"


@contextlib.contextmanager
def _count_smallk_calls():
    target = small_k_gemm.small_k_mm.__code__
    stats = {"calls": 0}

    def profiler(frame, event, arg):
        if event == "call" and frame.f_code is target:
            stats["calls"] += 1

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        yield stats
    finally:
        sys.setprofile(previous)


def _metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    got = candidate.detach()
    delta = (got - reference).abs()
    return {
        "bitwise_equal": torch.equal(got, reference),
        "max_abs": float(delta.max()),
        "max_rel": float((delta / reference.abs().clamp_min(1.0e-300)).max()),
    }


def run_case() -> dict:
    os.environ["TENSORLBM_SME_F64_GEMM"] = "0"
    sme_f64_gemm.reset()
    smallk_available = bool(small_k_gemm.build_info().get("available"))
    rows = []
    for shape in SHAPES:
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed)
            left = torch.randn(shape[0], shape[1], generator=generator, dtype=torch.float64)
            right = torch.randn(shape[1], shape[2], generator=generator, dtype=torch.float64)
            reference = torch.matmul(left, right)
            with _count_smallk_calls() as plain_calls:
                plain = sme_f64_gemm.sme_f64_mm(left, right)
            with _count_smallk_calls() as grad_calls:
                differentiated = sme_f64_gemm.sme_f64_mm(
                    left.clone().requires_grad_(True),
                    right.clone().requires_grad_(True),
                )
            plain_metrics = _metrics(reference, plain)
            grad_metrics = _metrics(reference, differentiated)
            parity = _metrics(plain.detach(), differentiated)
            rows.append(
                {
                    "shape": list(shape),
                    "seed": seed,
                    "plain_vs_torch": plain_metrics,
                    "grad_vs_torch": grad_metrics,
                    "plain_vs_grad": parity,
                    "smallk_calls_plain": plain_calls["calls"],
                    "smallk_calls_grad": grad_calls["calls"],
                }
            )

    checks = {
        "plain_vs_torch_bitwise": all(row["plain_vs_torch"]["bitwise_equal"] for row in rows),
        "grad_vs_torch_bitwise": all(row["grad_vs_torch"]["bitwise_equal"] for row in rows),
        "requires_grad_parity_bitwise": all(row["plain_vs_grad"]["bitwise_equal"] for row in rows),
        "smallk_not_dispatched": all(
            row["smallk_calls_plain"] == 0 and row["smallk_calls_grad"] == 0 for row in rows
        ),
    }
    return {
        "schema_version": 1,
        "contract": "disabled/unavailable SME falls back to torch.matmul without implicit small-K dispatch",
        "reference_qualification": "same-process torch.matmul on the same CPU runtime; exact bitwise fallback contract, not physical validation",
        "environment": {
            "sme_requested": False,
            "sme_available": False,
            "smallk_available": smallk_available,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "shapes": [list(shape) for shape in SHAPES],
        "seeds": list(SEEDS),
        "cases": rows,
        "checks": checks,
        "all_pass": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", action="store_true", help="return nonzero unless every contract check passes")
    args = parser.parse_args()
    result = run_case()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "all_pass": result["all_pass"],
                "cases": len(result["cases"]),
                "smallk_available": result["environment"]["smallk_available"],
                "out": str(output),
            },
            sort_keys=True,
        )
    )
    return 0 if result["all_pass"] or not args.check else 1


if __name__ == "__main__":
    raise SystemExit(main())
