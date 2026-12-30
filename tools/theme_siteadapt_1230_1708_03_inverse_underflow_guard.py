#!/usr/bin/env python3
"""Check the current no-LAPACK inverse against underflow counterexamples.

The numerical references are independent 80-digit Decimal Gauss-Jordan
inverses of the stored float64 matrices.  They are not experimental data and
this tool does not claim engineering acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "linalg_safe.py"
AUDIT_TOOL = ROOT / "tools" / "theme_siteadapt_1230_1034_14_inverse_scale_audit.py"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bind_matrices(audit: ModuleType, new: dict, original: dict) -> None:
    for index, row in enumerate(new["rows"]):
        row["matrix"] = audit._new_case(index).tolist()
    for index, row in enumerate(original["counterexamples"]):
        row["matrix"] = audit._extreme_case(index).tolist()
    for index, row in enumerate(original["family"]):
        row["matrix"] = audit._extreme_case(index).tolist()


def evaluate(source_path: Path = SOURCE) -> dict[str, object]:
    audit = _load_module(AUDIT_TOOL, "inverse_underflow_reference_audit")
    candidate = _load_module(source_path, "inverse_underflow_candidate")
    new = audit._new_evaluations(candidate)
    original = audit._original_evaluations(candidate)
    _bind_matrices(audit, new, original)

    new_summary = new["summary"]
    original_summary = original["summary"]
    runtime_rejections = sum(
        row.get("error_type") == "RuntimeError" for row in new["rows"]
    )
    guarded = bool(
        new_summary["cases"] == 12
        and new_summary["finite_returns"] == 0
        and new_summary["false_accepts"] == 0
        and runtime_rejections == 12
        and original_summary["passed"] is True
    )
    return {
        "schema": "tensorlbm-inverse-underflow-guard/1",
        "source_path": "src/tensorlbm/linalg_safe.py",
        "source_sha256": _sha256(source_path),
        "reference": {
            "method": "independent 80-digit Decimal Gauss-Jordan inverse",
            "input": "stored float64 matrix entries",
            "qualification": "numerical regression reference; not experimental data",
        },
        "thresholds": {
            "relative_frobenius_max": audit.RELATIVE_TOLERANCE,
            "equilibrated_residual_max_exclusive": audit.RESIDUAL_TOLERANCE,
        },
        "new_cases": new,
        "original_cases": original,
        "summary": {
            "new_cases": int(new_summary["cases"]),
            "new_finite_returns": int(new_summary["finite_returns"]),
            "new_false_accepts": int(new_summary["false_accepts"]),
            "new_runtime_error_rejections": int(runtime_rejections),
            "original_counterexamples_accepted": int(
                original_summary["fixed_counterexamples_accepted"]
            ),
            "original_family_accepted": int(original_summary["family_accepted"]),
            "original_max_relative_frobenius_error": float(
                original_summary["max_relative_frobenius_error"]
            ),
            "original_max_equilibrated_two_sided_residual": float(
                original_summary["max_equilibrated_two_sided_residual"]
            ),
            "guarded": guarded,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    summary = report["summary"]
    expected_keys = {
        "new_cases",
        "new_finite_returns",
        "new_false_accepts",
        "new_runtime_error_rejections",
        "original_counterexamples_accepted",
        "original_family_accepted",
        "original_max_relative_frobenius_error",
        "original_max_equilibrated_two_sided_residual",
        "guarded",
    }
    if set(summary) != expected_keys:
        raise ValueError("summary schema mismatch")
    if summary["new_cases"] != 12:
        raise ValueError("new case count must be 12")
    if summary["original_counterexamples_accepted"] != 3:
        raise ValueError("original counterexample count must be 3")
    if summary["original_family_accepted"] != 100:
        raise ValueError("original family count must be 100")
    if summary["guarded"] is not True:
        raise ValueError("report does not describe a guarded source")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    report = evaluate(args.source)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if args.check:
        try:
            validate_report(report)
        except ValueError as exc:
            print(json.dumps(report["summary"], indent=2, sort_keys=True))
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(report["summary"], indent=2, sort_keys=True))
        return 0
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
