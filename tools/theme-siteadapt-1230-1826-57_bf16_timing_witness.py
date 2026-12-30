"""Adversarial timing-witness probe for the portable BF16 GEMM benchmark.

The probe injects three deterministic operator faults and records whether the
benchmark rejects them before writing a performance report.  It is a negative
control harness, not a source of performance claims.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import tempfile
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py"
OPERATOR_SOURCE = (
    ROOT / "src" / "tensorlbm" / "kernels" / "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py"
)
SCHEMA = "tensorlbm.bf16_timing_witness.v1"
FAULTS = ("cache_by_shape", "stopwrite_after_warmup", "mutate_after_first")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_benchmark(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_bf16_timing_witness_benchmark", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load benchmark: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_case(benchmark_path: Path, fault: str, *, repeats: int = 3) -> dict[str, Any]:
    """Run one legal control or injected fault through the real benchmark."""

    if fault != "legal" and fault not in FAULTS:
        raise ValueError(f"unknown fault: {fault}")
    module = _load_benchmark(benchmark_path)
    original = module.op.bf16_forward_fp64_mm
    state: dict[str, Any] = {"calls": 0, "cache": {}}

    def wrapped(A: torch.Tensor, X: torch.Tensor, *, k_chunk: int = 128) -> torch.Tensor:
        state["calls"] += 1
        if fault == "legal":
            return original(A, X, k_chunk=k_chunk)
        if fault == "cache_by_shape":
            key = (tuple(A.shape), tuple(X.shape), int(k_chunk))
            if key not in state["cache"]:
                state["cache"][key] = original(A, X, k_chunk=k_chunk)
            return state["cache"][key].clone()
        # Each shape performs one numerical call, one warmup, then ``repeats``
        # timed calls.  Faults activate only in the timed window so the old
        # benchmark's discarded outputs are the sole reason for acceptance.
        position = (int(state["calls"]) - 1) % (repeats + 2)
        if fault == "stopwrite_after_warmup":
            if position < 2:
                return original(A, X, k_chunk=k_chunk)
            return torch.zeros((A.shape[0], X.shape[1]), dtype=torch.float64, device="cpu")
        if fault == "mutate_after_first":
            result = original(A, X, k_chunk=k_chunk)
            if position >= 2:
                A.add_(0.25)
            return result
        raise AssertionError(fault)

    module.op.bf16_forward_fp64_mm = wrapped
    report: dict[str, Any] | None = None
    exception: str | None = None
    message = ""
    report_written = False
    sample_counts: list[int] = []
    try:
        with tempfile.TemporaryDirectory(prefix="bf16-timing-witness-") as directory:
            out = Path(directory) / "report.json"
            try:
                report = module.run_benchmark(out, threads=1, repeats=repeats, k_chunk=17)
                outcome = "accepted"
            except Exception as exc:  # noqa: BLE001 - fault outcome is the measurement
                outcome = "rejected"
                exception = type(exc).__name__
                message = str(exc)[:240]
            report_written = out.exists()
            if report is not None:
                sample_counts = [len(row["samples_ms"]) for row in report["rows"]]
    finally:
        module.op.bf16_forward_fp64_mm = original

    return {
        "fault": fault,
        "outcome": outcome,
        "exception": exception,
        "message": message,
        "report_written": report_written,
        "report_passed": None if report is None else bool(report.get("passed")),
        "sample_counts": sample_counts,
        "operator_calls": int(state["calls"]),
    }


def run(benchmark_path: Path, *, repeats: int = 3) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "benchmark_source_sha256": _sha256(benchmark_path),
        "operator_source_sha256": _sha256(OPERATOR_SOURCE),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "repeats": repeats,
        "legal_control": run_case(benchmark_path, "legal", repeats=repeats),
        "fault_cases": [run_case(benchmark_path, fault, repeats=repeats) for fault in FAULTS],
    }


def evaluate(report: dict[str, Any], expect: str) -> bool:
    legal = report["legal_control"]
    faults = report["fault_cases"]
    if expect == "vulnerable":
        passed = (
            legal["outcome"] == "accepted"
            and legal["report_passed"] is True
            and len(faults) == 3
            and all(row["outcome"] == "accepted" for row in faults)
            and all(row["report_passed"] is True for row in faults)
        )
        report["gate"] = {
            "expect": expect,
            "passed": passed,
            "false_accepts": sum(row["outcome"] == "accepted" for row in faults),
            "expected_false_accepts": 3,
        }
        return passed
    if expect == "fixed":
        witness_rejections = [
            row
            for row in faults
            if row["outcome"] == "rejected"
            and not row["report_written"]
            and "witness" in row["message"].lower()
        ]
        passed = (
            legal["outcome"] == "accepted"
            and legal["report_passed"] is True
            and legal["sample_counts"] == [report["repeats"]] * 12
            and len(faults) == 3
            and len(witness_rejections) == 3
        )
        report["gate"] = {
            "expect": expect,
            "passed": passed,
            "witness_rejections": len(witness_rejections),
            "expected_witness_rejections": 3,
            "fault_reports_written": sum(bool(row["report_written"]) for row in faults),
        }
        return passed
    raise ValueError(expect)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expect", choices=("vulnerable", "fixed"), default="fixed")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if args.out is None:
            parser.error("--check requires --out")
        report = json.loads(args.out.read_text(encoding="utf-8"))
        ok = report.get("schema") == SCHEMA and evaluate(report, args.expect)
        print(json.dumps({"ok": ok, "gate": report["gate"]}, sort_keys=True))
        return 0 if ok else 1
    report = run(args.benchmark)
    evaluate(report, args.expect)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"gate": report["gate"]}, sort_keys=True))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
