"""Reproduce and guard storage aliasing in the common GEMM output dispatcher.

The audit calls the real :func:`tensorlbm.gemm_step._mm_out` implementation.  It
records pre-fix behavior with ``--phase before`` and checks the repaired
contract with ``--phase after`` (the default).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm import gemm_step as gs  # noqa: E402
from tensorlbm.kernels import small_k_gemm  # noqa: E402

TASK_KEY = "theme-siteadapt-1230-1858-75"
SOURCE_PATHS = (
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/kernels/small_k_gemm.py",
)


def _source_sha256() -> dict[str, str]:
    return {
        rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        for rel in SOURCE_PATHS
    }


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(value.dtype).encode("ascii"))
    h.update(str(tuple(value.shape)).encode("ascii"))
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def _alias_cases() -> list[dict]:
    cases = []
    for dtype in (torch.float32, torch.float64):
        for target in ("a", "x"):
            torch.manual_seed(1858 + (0 if dtype == torch.float32 else 100) + (0 if target == "a" else 10))
            if target == "a":
                # K == N makes A and the expected output the same shape.
                a = torch.randn(4, 7, dtype=dtype)
                x = torch.randn(7, 7, dtype=dtype)
            else:
                # R == K makes X and the expected output the same shape.
                a = torch.randn(7, 7, dtype=dtype)
                x = torch.randn(7, 4, dtype=dtype)
            cases.append(
                {
                    "name": f"{str(dtype).split('.')[-1]}_out_{target}",
                    "dtype": str(dtype),
                    "target": target,
                    "a": a,
                    "x": x,
                }
            )
    return cases


def _run_alias_cases() -> list[dict]:
    previous = os.environ.get("TENSORLBM_GEMM_MM")
    os.environ["TENSORLBM_GEMM_MM"] = "smallk"
    rows = []
    try:
        for case in _alias_cases():
            a = case["a"]
            x = case["x"]
            a_before = a.clone()
            x_before = x.clone()
            reference = torch.mm(a_before, x_before)
            out = a if case["target"] == "a" else x
            row = {
                "name": case["name"],
                "dtype": case["dtype"],
                "target": case["target"],
                "requested_backend": "smallk",
                "input_a_sha256_before": _tensor_sha256(a_before),
                "input_x_sha256_before": _tensor_sha256(x_before),
                "reference_sha256": _tensor_sha256(reference),
            }
            try:
                gs._mm_out(a, x, out)
            except Exception as exc:  # evidence records the public failure mode
                row["outcome"] = "rejected"
                row["error_type"] = type(exc).__name__
                row["error_message"] = str(exc)
            else:
                row["outcome"] = "returned"
                row["output_max_abs_error"] = float((out - reference).abs().max())
                row["output_matches_reference"] = bool(torch.equal(out, reference))
            row["input_a_unchanged"] = bool(torch.equal(a, a_before))
            row["input_x_unchanged"] = bool(torch.equal(x, x_before))
            row["input_a_sha256_after"] = _tensor_sha256(a)
            row["input_x_sha256_after"] = _tensor_sha256(x)
            rows.append(row)
    finally:
        if previous is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = previous
    return rows


def _run_legal_controls() -> list[dict]:
    rows = []
    previous = os.environ.get("TENSORLBM_GEMM_MM")
    try:
        for dtype in (torch.float32, torch.float64):
            for backend in ("torch", "smallk"):
                for layout in ("contiguous", "noncontiguous"):
                    os.environ["TENSORLBM_GEMM_MM"] = backend
                    torch.manual_seed(2718 + (0 if dtype == torch.float32 else 100))
                    a = torch.randn(4, 19, dtype=dtype)
                    x = torch.randn(19, 257, dtype=dtype)
                    reference = torch.mm(a, x)
                    if layout == "contiguous":
                        out = torch.empty(4, 257, dtype=dtype)
                    else:
                        out = torch.empty(257, 4, dtype=dtype).t()
                    returned = gs._mm_out(a, x, out)
                    rows.append(
                        {
                            "name": f"{str(dtype).split('.')[-1]}_{backend}_{layout}",
                            "dtype": str(dtype),
                            "backend": backend,
                            "layout": layout,
                            "returned_same_object": bool(returned is out),
                            "bitwise_equal_to_torch_mm": bool(torch.equal(out, reference)),
                            "output_sha256": _tensor_sha256(out),
                            "reference_sha256": _tensor_sha256(reference),
                        }
                    )
    finally:
        if previous is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = previous
    return rows


def run(out_path: Path, phase: str) -> dict:
    aliases = _run_alias_cases()
    controls = _run_legal_controls()
    returned = [row for row in aliases if row["outcome"] == "returned"]
    rejected = [row for row in aliases if row["outcome"] == "rejected"]
    mutated = [
        row
        for row in aliases
        if not row["input_a_unchanged"] or not row["input_x_unchanged"]
    ]
    errors = [row["output_max_abs_error"] for row in returned]
    record = {
        "schema": "theme-siteadapt-mm-out-storage-alias/v1",
        "task_key": TASK_KEY,
        "phase": phase,
        "torch_version": torch.__version__,
        "device": "cpu",
        "smallk_available": bool(small_k_gemm.build_info().get("available")),
        "source_sha256": _source_sha256(),
        "alias_cases": aliases,
        "legal_controls": controls,
        "summary": {
            "alias_total": len(aliases),
            "alias_returned": len(returned),
            "alias_rejected": len(rejected),
            "alias_input_mutated": len(mutated),
            "alias_max_abs_error": max(errors) if errors else None,
            "legal_total": len(controls),
            "legal_bitwise_equal": sum(
                row["bitwise_equal_to_torch_mm"] for row in controls
            ),
        },
    }
    if phase == "before":
        record["summary"]["reproduced"] = bool(
            len(returned) == 4
            and len(mutated) == 4
            and errors
            and min(errors) > 1e-3
            and all(row["bitwise_equal_to_torch_mm"] for row in controls)
        )
    else:
        record["summary"]["contract_ok"] = bool(
            len(rejected) == 4
            and len(mutated) == 0
            and all(row["input_a_unchanged"] and row["input_x_unchanged"] for row in aliases)
            and all(row["bitwise_equal_to_torch_mm"] for row in controls)
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("before", "after"), default="after")
    args = parser.parse_args()
    record = run(args.out, args.phase)
    summary = record["summary"]
    print(json.dumps(summary, sort_keys=True))
    if args.phase == "before":
        return 0 if summary.get("reproduced") else 1
    return 0 if summary.get("contract_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
