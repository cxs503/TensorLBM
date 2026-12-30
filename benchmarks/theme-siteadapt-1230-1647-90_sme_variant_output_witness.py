"""Probe timed-output witnessing in the blocked/affinity FP64 GEMM variant.

The probe injects a route that stops writing after the initial parity call.  A
valid timing harness must reject the route even though the output buffer still
contains a stale, finite, numerically correct result.  This is an evidence-gate
probe, not a performance measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
VARIANTS_PATH = ROOT / "benchmarks" / "theme-siteadapt-1229-2143-27_sme_f64_variants.py"
SCHEMA_VERSION = 1
KIND = "sme_f64_variant_output_witness_probe"
FP64_TOLERANCE = 1e-12
FAILURE_PHASES = ("warmup", "timed")


def load_variants():
    spec = importlib.util.spec_from_file_location("_sme_f64_variants_witness_probe", VARIANTS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the variant benchmark module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _supports_witness(module) -> bool:
    return "out" in inspect.signature(module._measure).parameters


def _measure(
    module,
    function: Callable[[], None],
    *,
    out: torch.Tensor,
    reference: torch.Tensor,
    route: str,
) -> dict[str, Any]:
    if _supports_witness(module):
        return module._measure(
            function,
            3,
            1,
            out=out,
            reference=reference,
            tolerance=FP64_TOLERANCE,
            route=route,
        )
    # Prefix behavior: the legacy harness times the callable without witnessing
    # the output buffer.  Keeping this branch lets the same probe reproduce the
    # pre-fix false accepts and validate the post-fix rejections.
    return module._measure(function, 3, 1)


def _tensors(module, shape: tuple[int, int, int]):
    rows, inner, columns = shape
    torch.manual_seed(1000 * rows + 31 * inner + columns)
    left = torch.randn(rows, inner, dtype=torch.float64)
    right = torch.randn(inner, columns, dtype=torch.float64)
    out = torch.empty(rows, columns, dtype=torch.float64)
    reference = torch.mm(left, right)
    return left, right, out, reference


def run_failure_probe(module, shape, blocks, phase: str) -> dict[str, Any]:
    if phase not in FAILURE_PHASES:
        raise ValueError("phase must be 'warmup' or 'timed'")
    left, right, out, reference = _tensors(module, shape)
    # This is the initial parity probe performed before timing in run_smoke.
    module.blocked_mm_out(left, right, out, *blocks, leaf=module._portable_leaf)
    initial_error = module.relative_max_error(out, reference)
    if initial_error > FP64_TOLERANCE:
        raise AssertionError("initial parity probe failed")

    # The initial call is already complete.  Allow one additional warmup call
    # for the timed fault, then stop writing on the first measured call.
    allowed_calls = 0 if phase == "warmup" else 1
    calls = 0

    def function() -> None:
        nonlocal calls
        calls += 1
        if calls <= allowed_calls:
            module.blocked_mm_out(left, right, out, *blocks, leaf=module._portable_leaf)

    row: dict[str, Any] = {
        "shape": list(shape),
        "block": list(blocks),
        "phase": phase,
        "allowed_calls": allowed_calls,
        "calls": 0,
        "rejected": False,
        "raised": False,
        "error": None,
        "sample_count": 0,
        "finite_gflops": False,
        "gflops": None,
        "output_finite": None,
        "output_relative_error": None,
    }
    try:
        timing = _measure(
            module,
            function,
            out=out,
            reference=reference,
            route=f"{shape}/{blocks}/{phase}",
        )
    except Exception as exc:  # noqa: BLE001 - the probe records the failure
        row["rejected"] = True
        row["raised"] = True
        row["error"] = type(exc).__name__ + ": " + str(exc)[-500:]
    else:
        median = float(timing["median_s"])
        rows, inner, columns = shape
        row["sample_count"] = len(timing["samples_s"])
        row["gflops"] = 2.0 * rows * inner * columns / median / 1e9
        row["finite_gflops"] = math.isfinite(row["gflops"]) and row["gflops"] > 0.0
    row["calls"] = calls
    row["output_finite"] = bool(torch.isfinite(out).all().item())
    row["output_relative_error"] = (
        module.relative_max_error(out, reference) if row["output_finite"] else None
    )
    return row


def run_legal_probe(module, shape, blocks) -> dict[str, Any]:
    left, right, out, reference = _tensors(module, shape)
    module.blocked_mm_out(left, right, out, *blocks, leaf=module._portable_leaf)
    calls = 0

    def function() -> None:
        nonlocal calls
        calls += 1
        module.blocked_mm_out(left, right, out, *blocks, leaf=module._portable_leaf)

    row: dict[str, Any] = {
        "shape": list(shape),
        "block": list(blocks),
        "passed": False,
        "raised": False,
        "error": None,
        "calls": 0,
        "sample_count": 0,
        "relative_max_error": None,
    }
    try:
        timing = _measure(
            module,
            function,
            out=out,
            reference=reference,
            route=f"{shape}/{blocks}/legal",
        )
    except Exception as exc:  # noqa: BLE001 - the probe records the failure
        row["raised"] = True
        row["error"] = type(exc).__name__ + ": " + str(exc)[-500:]
    else:
        error = module.relative_max_error(out, reference)
        row["passed"] = error <= FP64_TOLERANCE
        row["sample_count"] = len(timing["samples_s"])
        row["relative_max_error"] = error
    row["calls"] = calls
    return row


def run_probes(module=None, source_path: Path | None = None) -> dict[str, Any]:
    if module is None:
        module = load_variants()
    if source_path is None:
        source_path = Path(module.__file__)
    cases = [(shape, blocks) for shape in module.SMOKE_SHAPES for blocks in module.BLOCK_CONFIGS]
    failures = [
        run_failure_probe(module, shape, blocks, phase)
        for shape, blocks in cases
        for phase in FAILURE_PHASES
    ]
    legal = [run_legal_probe(module, shape, blocks) for shape, blocks in cases]
    witness_supported = _supports_witness(module)
    rejected = sum(row["rejected"] for row in failures)
    expected_messages = sum(
        row["raised"] and f"during {'warmup' if row['phase'] == 'warmup' else 'timing'}" in (row["error"] or "")
        for row in failures
    )
    legal_passed = sum(row["passed"] for row in legal)
    if witness_supported and rejected == len(failures) and expected_messages == len(failures) and legal_passed == len(legal):
        status = "PASS"
    elif not witness_supported and rejected == 0 and legal_passed == len(legal):
        status = "LEGACY_FALSE_ACCEPTS"
    else:
        status = "FAIL"
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "is_performance_measurement": False,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "witness_supported": witness_supported,
        "failure_case_count": len(failures),
        "failures": failures,
        "legal_control_count": len(legal),
        "legal_controls": legal,
        "summary": {
            "failure_cases": len(failures),
            "failure_rejected": rejected,
            "failure_false_accepts": len(failures) - rejected,
            "expected_messages": expected_messages,
            "legal_controls": len(legal),
            "legal_passed": legal_passed,
            "status": status,
        },
    }
    validate_report(report)
    return report


def _exact_keys(value: Any, expected: set[str], path: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != expected:
        raise ValueError(f"{path} fields do not match the schema")
    return value


def _positive_int(value: Any, path: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path} must be a finite number")
    return number


def validate_report(report: Any) -> None:
    top = _exact_keys(
        report,
        {
            "schema_version",
            "kind",
            "is_performance_measurement",
            "source_sha256",
            "witness_supported",
            "failure_case_count",
            "failures",
            "legal_control_count",
            "legal_controls",
            "summary",
        },
        "report",
    )
    if top["schema_version"] != SCHEMA_VERSION or top["kind"] != KIND:
        raise ValueError("unsupported report schema or kind")
    if top["is_performance_measurement"] is not False:
        raise ValueError("this probe is not a performance measurement")
    if type(top["witness_supported"]) is not bool:
        raise ValueError("witness_supported must be boolean")
    if not isinstance(top["source_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", top["source_sha256"]):
        raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
    if type(top["failures"]) is not list or type(top["legal_controls"]) is not list:
        raise ValueError("failures and legal_controls must be lists")
    if top["failure_case_count"] != len(top["failures"]) or top["failure_case_count"] != 18:
        raise ValueError("failure case count must be 18")
    if top["legal_control_count"] != len(top["legal_controls"]) or top["legal_control_count"] != 9:
        raise ValueError("legal control count must be 9")

    seen_failures: set[tuple[tuple[int, int, int], tuple[int, int, int], str]] = set()
    for index, raw in enumerate(top["failures"]):
        path = f"failures[{index}]"
        row = _exact_keys(
            raw,
            {
                "shape",
                "block",
                "phase",
                "allowed_calls",
                "calls",
                "rejected",
                "raised",
                "error",
                "sample_count",
                "finite_gflops",
                "gflops",
                "output_finite",
                "output_relative_error",
            },
            path,
        )
        shape = tuple(_positive_int(value, f"{path}.shape") for value in row["shape"])
        block = tuple(_positive_int(value, f"{path}.block") for value in row["block"])
        if len(shape) != 3 or len(block) != 3 or row["phase"] not in FAILURE_PHASES:
            raise ValueError(f"{path} has an invalid case identity")
        key = (shape, block, row["phase"])
        if key in seen_failures:
            raise ValueError(f"{path} duplicates a failure case")
        seen_failures.add(key)
        if row["allowed_calls"] not in (0, 1) or type(row["calls"]) is not int or row["calls"] < 1:
            raise ValueError(f"{path} has invalid call counts")
        if type(row["rejected"]) is not bool or type(row["raised"]) is not bool:
            raise ValueError(f"{path} rejection flags must be boolean")
        if row["error"] is not None and not isinstance(row["error"], str):
            raise ValueError(f"{path}.error must be null or a string")
        if type(row["sample_count"]) is not int or row["sample_count"] not in (0, 3):
            raise ValueError(f"{path}.sample_count is invalid")
        if type(row["finite_gflops"]) is not bool or type(row["output_finite"]) is not bool:
            raise ValueError(f"{path} output flags must be boolean")
        if row["gflops"] is not None:
            _finite_number(row["gflops"], f"{path}.gflops")
        if row["output_relative_error"] is not None:
            _finite_number(row["output_relative_error"], f"{path}.output_relative_error")
        elif row["output_finite"]:
            raise ValueError(f"{path}.output_relative_error is required for finite output")
    if len(seen_failures) != 18:
        raise ValueError("failure coverage is incomplete")

    seen_legal: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    for index, raw in enumerate(top["legal_controls"]):
        path = f"legal_controls[{index}]"
        row = _exact_keys(
            raw,
            {"shape", "block", "passed", "raised", "error", "calls", "sample_count", "relative_max_error"},
            path,
        )
        shape = tuple(_positive_int(value, f"{path}.shape") for value in row["shape"])
        block = tuple(_positive_int(value, f"{path}.block") for value in row["block"])
        if len(shape) != 3 or len(block) != 3:
            raise ValueError(f"{path} has an invalid case identity")
        key = (shape, block)
        if key in seen_legal:
            raise ValueError(f"{path} duplicates a legal control")
        seen_legal.add(key)
        if type(row["passed"]) is not bool or type(row["raised"]) is not bool:
            raise ValueError(f"{path} result flags must be boolean")
        if row["error"] is not None and not isinstance(row["error"], str):
            raise ValueError(f"{path}.error must be null or a string")
        if type(row["calls"]) is not int or row["calls"] != 4 or row["sample_count"] != 3:
            raise ValueError(f"{path} legal call counts are inconsistent")
        error = _finite_number(row["relative_max_error"], f"{path}.relative_max_error")
        if error < 0.0 or error > FP64_TOLERANCE or row["passed"] is not True or row["raised"] is not False:
            raise ValueError(f"{path} legal control failed")
    if len(seen_legal) != 9:
        raise ValueError("legal control coverage is incomplete")

    rejected = sum(row["rejected"] for row in top["failures"])
    expected_messages = sum(
        row["raised"] and f"during {'warmup' if row['phase'] == 'warmup' else 'timing'}" in (row["error"] or "")
        for row in top["failures"]
    )
    legal_passed = sum(row["passed"] for row in top["legal_controls"])
    expected_status = (
        "PASS"
        if top["witness_supported"]
        else "LEGACY_FALSE_ACCEPTS"
    )
    summary = {
        "failure_cases": 18,
        "failure_rejected": rejected,
        "failure_false_accepts": 18 - rejected,
        "expected_messages": expected_messages,
        "legal_controls": 9,
        "legal_passed": legal_passed,
        "status": expected_status,
    }
    if top["summary"] != summary:
        raise ValueError("summary does not match recomputed probe results")
    if top["witness_supported"]:
        if rejected != 18 or expected_messages != 18 or legal_passed != 9:
            raise ValueError("fixed witness did not reject every fault")
    elif rejected != 0 or legal_passed != 9:
        raise ValueError("legacy prefix reproduction is inconsistent")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_report(path: Path) -> dict[str, Any]:
    report = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    validate_report(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    validate_report(report)
    summary = report["summary"]
    lines = [
        "# Blocked/affinity FP64 GEMM timed-output witness probe",
        "",
        f"- Witness supported: {report['witness_supported']}",
        f"- Failure cases: {summary['failure_cases']}",
        f"- Rejected: {summary['failure_rejected']}",
        f"- False accepts: {summary['failure_false_accepts']}",
        f"- Expected phase messages: {summary['expected_messages']}",
        f"- Legal controls passed: {summary['legal_passed']}/{summary['legal_controls']}",
        f"- Status: {summary['status']}",
        "",
        "This probe is not a performance measurement.  It checks that a timed route",
        "cannot retain a stale correct output after it stops writing.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        report = load_report(args.check)
        print(json.dumps({"ok": True, "summary": report["summary"]}, allow_nan=False))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    report = run_probes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"ok": True, "summary": report["summary"]}, allow_nan=False))
    return 0 if report["summary"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
