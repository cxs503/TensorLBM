#!/usr/bin/env python3
"""Regression probe for per-call output witnesses in the SME GEMM benchmarks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = {
    "fp64": ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py",
    "bf16": ROOT / "benchmarks" / "sme_bf16_gemm_benchmark.py",
}
CASE_SPECS = (
    ("fp64", "portable", torch.float64, torch.float64, 1e-12),
    ("fp64", "torch", torch.float64, torch.float64, 1e-12),
    ("fp64", "sme", torch.float64, torch.float64, 1e-12),
    ("bf16", "sme", torch.bfloat16, torch.float32, 1e-2),
    ("bf16", "torch_fp32", torch.bfloat16, torch.float32, 1e-4),
    ("bf16", "torch_bf16", torch.bfloat16, torch.bfloat16, 1e-2),
)
FAILURE_POSITIONS = ("after_probe", "warmup", "timed")


def load_benchmark(name: str):
    path = BENCHMARKS[name]
    spec = importlib.util.spec_from_file_location(f"_sme_output_witness_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _tensors(spec):
    benchmark, route, input_dtype, output_dtype, tolerance = spec
    torch.manual_seed(17)
    a = torch.randn(4, 7, dtype=input_dtype)
    x = torch.randn(7, 5, dtype=input_dtype)
    if benchmark == "fp64":
        reference = torch.mm(a, x)
    elif route == "torch_bf16":
        reference = torch.mm(a, x)
    else:
        reference = torch.mm(a.float(), x.float())
    out = torch.empty(4, 5, dtype=output_dtype)
    out.copy_(reference.to(output_dtype))
    return a, x, out, reference, tolerance


def _write_output(a, x, out, benchmark, route):
    if benchmark == "fp64" or route == "torch_bf16":
        torch.mm(a, x, out=out)
    else:
        torch.mm(a.float(), x.float(), out=out)


def run_failure_probe(benchmark: str, route: str, position: str) -> dict[str, object]:
    spec = next(item for item in CASE_SPECS if item[0] == benchmark and item[1] == route)
    module = load_benchmark(benchmark)
    a, x, out, reference, tolerance = _tensors(spec)
    state = {"calls": 0, "writes": 0}
    fail_at = 2 if position in ("after_probe", "timed") else 1

    def fn():
        state["calls"] += 1
        if state["calls"] >= fail_at:
            return True
        state["writes"] += 1
        _write_output(a, x, out, benchmark, route)
        return True

    if position == "after_probe":
        fn()
    raised = False
    error = None
    timing = None
    try:
        timing = module._measure(
            fn,
            1,
            1,
            out=out,
            reference=reference,
            tolerance=tolerance,
            route=route,
        )
    except Exception as exc:  # the probe records the rejection, tests assert its type
        raised = True
        error = f"{type(exc).__name__}: {exc}"
    return {
        "benchmark": benchmark,
        "route": route,
        "position": position,
        "raised": raised,
        "rejected": raised,
        "error": error,
        "calls": state["calls"],
        "writes": state["writes"],
        "timing": timing,
    }


def run_legal_probe(spec) -> dict[str, object]:
    benchmark, route, _input_dtype, _output_dtype, _tolerance = spec
    module = load_benchmark(benchmark)
    a, x, out, reference, tolerance = _tensors(spec)
    state = {"calls": 0}

    def fn():
        state["calls"] += 1
        _write_output(a, x, out, benchmark, route)
        return None if state["calls"] % 2 else True

    timing = module._measure(
        fn,
        3,
        1,
        out=out,
        reference=reference,
        tolerance=tolerance,
        route=route,
    )
    return {
        "benchmark": benchmark,
        "route": route,
        "passed": True,
        "calls": state["calls"],
        "sample_count": len(timing["samples_s"]),
    }


def run_canonical_smoke() -> dict[str, object]:
    fp64 = load_benchmark("fp64")
    bf16 = load_benchmark("bf16")
    fp64_result = fp64.run_micro(threads=1, repeats=1, warmup=1, smoke=True)
    fp64_rows = [row for row in fp64_result["rows"] if row["available"]]
    fp64_max = max(float(row["relative_max_error"]) for row in fp64_rows)
    fp64_ok = bool(fp64_rows) and fp64_max <= 1e-12

    with tempfile.TemporaryDirectory() as tmp:
        bf16_result = bf16.run_micro(
            batches=[1],
            threads=1,
            repeats=1,
            warmup=1,
            numa_bind="",
            out_path=Path(tmp) / "bf16.json",
        )
    bf16_rows = [row for row in bf16_result["rows"] if row["available"]]
    bf16_ok = bool(bf16_rows)
    bf16_max = 0.0
    for row in bf16_rows:
        tolerance = 1e-2 if row["route"] in ("sme_bf16", "torch_bf16") else 1e-4
        rel = float(row["relative_max_error"])
        bf16_max = max(bf16_max, rel)
        bf16_ok = bf16_ok and rel <= tolerance

    return {
        "fp64": {
            "row_count": len(fp64_result["rows"]),
            "available_count": len(fp64_rows),
            "max_relative_error": fp64_max,
            "tolerance": 1e-12,
            "passed": fp64_ok,
        },
        "bf16": {
            "row_count": len(bf16_result["rows"]),
            "available_count": len(bf16_rows),
            "max_relative_error": bf16_max,
            "tolerance_by_route": {"sme_bf16": 1e-2, "torch_bf16": 1e-2, "other": 1e-4},
            "passed": bf16_ok,
        },
    }


def run_probes() -> dict[str, object]:
    failures = [
        run_failure_probe(benchmark, route, position)
        for benchmark, route, *_ in CASE_SPECS
        for position in FAILURE_POSITIONS
    ]
    legal = [run_legal_probe(spec) for spec in CASE_SPECS]
    canonical = run_canonical_smoke()
    summary = {
        "failure_cases": len(failures),
        "failure_rejected": sum(bool(row["rejected"]) for row in failures),
        "failure_false_accepts": sum(not bool(row["rejected"]) for row in failures),
        "legal_controls": len(legal),
        "legal_passed": sum(bool(row["passed"]) for row in legal),
        "canonical_benchmarks": 2,
        "canonical_passed": sum(bool(canonical[name]["passed"]) for name in ("fp64", "bf16")),
        "status": "PASS"
        if all(bool(row["rejected"]) for row in failures)
        and all(bool(row["passed"]) for row in legal)
        and all(bool(canonical[name]["passed"]) for name in ("fp64", "bf16"))
        else "FAIL",
    }
    return {
        "schema_version": "tensorlbm.siteadapt.sme-output-witness.v1",
        "kind": "sme_output_witness",
        "source_commit": _source_commit(),
        "failures": failures,
        "legal_controls": legal,
        "canonical_smoke": canonical,
        "summary": summary,
    }


def validate_report(report: dict[str, object]) -> None:
    if report.get("schema_version") != "tensorlbm.siteadapt.sme-output-witness.v1":
        raise ValueError("schema_version mismatch")
    if report.get("kind") != "sme_output_witness":
        raise ValueError("kind mismatch")
    commit = report.get("source_commit")
    if not isinstance(commit, str) or len(commit) != 40 or any(
        char not in "0123456789abcdef" for char in commit
    ):
        raise ValueError("source_commit must be a lowercase 40-character SHA")
    failures = report.get("failures")
    legal = report.get("legal_controls")
    canonical = report.get("canonical_smoke")
    if not isinstance(failures, list) or len(failures) != 18:
        raise ValueError("failures must contain 18 rows")
    if not isinstance(legal, list) or len(legal) != 6:
        raise ValueError("legal_controls must contain 6 rows")
    if not isinstance(canonical, dict):
        raise ValueError("canonical_smoke must be an object")
    for row in failures:
        if row.get("rejected") is not True or row.get("raised") is not True:
            raise ValueError("failure row was not rejected")
        if not isinstance(row.get("error"), str) or not row["error"]:
            raise ValueError("failure row missing error")
    for row in legal:
        if row.get("passed") is not True or row.get("sample_count") != 3:
            raise ValueError("legal control failed")
    for name in ("fp64", "bf16"):
        if canonical.get(name, {}).get("passed") is not True:
            raise ValueError(f"canonical {name} smoke failed")
    expected = {
        "failure_cases": 18,
        "failure_rejected": 18,
        "failure_false_accepts": 0,
        "legal_controls": 6,
        "legal_passed": 6,
        "canonical_benchmarks": 2,
        "canonical_passed": 2,
        "status": "PASS",
    }
    if report.get("summary") != expected:
        raise ValueError("summary mismatch")


def render_markdown(report: dict[str, object]) -> str:
    summary = report["summary"]
    lines = [
        "# SME benchmark timed-output witness",
        "",
        f"- Source commit: `{report['source_commit']}`",
        f"- Failure injections rejected: {summary['failure_rejected']}/{summary['failure_cases']}",
        f"- Legal controls passed: {summary['legal_passed']}/{summary['legal_controls']}",
        f"- Canonical benchmarks passed: {summary['canonical_passed']}/{summary['canonical_benchmarks']}",
        "",
        "## Failure injections",
        "",
        "| Benchmark | Route | Position | Rejected | Calls | Writes |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in report["failures"]:
        lines.append(
            f"| {row['benchmark']} | {row['route']} | {row['position']} | "
            f"{row['rejected']} | {row['calls']} | {row['writes']} |"
        )
    lines.extend(["", "## Canonical smoke", ""])
    for name in ("fp64", "bf16"):
        row = report["canonical_smoke"][name]
        lines.append(
            f"- {name}: available={row['available_count']}/{row['row_count']}, "
            f"max_relative_error={row['max_relative_error']:.3e}, passed={row['passed']}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"ok": True, "summary": report["summary"]}))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    report = run_probes()
    validate_report(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
