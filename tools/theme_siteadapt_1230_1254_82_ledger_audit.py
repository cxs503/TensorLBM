#!/usr/bin/env python3
"""Adversarial audit for the canonical three-column compute ledger.

The audit compares the current working-tree validator with an exact Git baseline.
It predeclares physically impossible or lineage-inconsistent records that must be
rejected, legal boundary controls that must remain accepted, and archived sample
records whose three columns must be independently recomputable.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
import types
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("tools/theme-siteadapt-1230-0416-37_three_col_ledger.py")
TOOL_PATH = ROOT / TOOL_REL
SAMPLES = ROOT / "docs/theme-siteadapt-1230-0416-37/ledger_sample.json"
SCHEMA = "siteadapt-t14-ledger-contract-audit/1"

RecordMutation = Callable[[dict[str, Any]], None]


def _load_module(name: str, source: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def load_current() -> types.ModuleType:
    return _load_module("ledger_current", TOOL_PATH.read_text(encoding="utf-8"), TOOL_PATH)


def load_baseline(ref: str) -> types.ModuleType:
    source = subprocess.run(
        ["git", "show", f"{ref}:{TOOL_REL.as_posix()}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return _load_module("ledger_baseline", source, TOOL_PATH)


def _reason_codes(exc: Exception) -> list[str]:
    codes: set[str] = set()
    for reason in getattr(exc, "reasons", [str(exc)]):
        code = str(reason).split(":", 1)[0]
        if code:
            codes.add(code)
    return sorted(codes)


def compute_outcome(module: types.ModuleType, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        record = module.compute_three_col_ledger(**kwargs)
    except Exception as exc:  # noqa: BLE001 - a crash is an audit outcome, never a pass
        return {"outcome": "rejected", "codes": _reason_codes(exc), "exception": type(exc).__name__}
    return {"outcome": "accepted", "codes": [], "record": record}


def validate_outcome(module: types.ModuleType, record: dict[str, Any]) -> dict[str, Any]:
    try:
        ok, reasons = module.validate_ledger_record(record)
    except Exception as exc:  # noqa: BLE001
        return {"outcome": "crash", "codes": _reason_codes(exc), "exception": type(exc).__name__}
    if ok:
        return {"outcome": "accepted", "codes": [], "reasons": []}
    codes = sorted({str(reason).split(":", 1)[0] for reason in reasons})
    return {"outcome": "rejected", "codes": codes, "reasons": reasons}


def _base_kwargs() -> dict[str, Any]:
    return {
        "requested_cores": 4,
        "waited_s": 10.0,
        "wall_s": 100.0,
        "useful_s": 50.0,
        "useful_core_s": 200.0,
        "calibration_s": 2.0,
        "claimed_useful_steps": 100.0,
    }


def _record_from(module: types.ModuleType, kwargs: dict[str, Any]) -> dict[str, Any]:
    return module.compute_three_col_ledger(**kwargs)


def _set_field(field: str, value: Any) -> RecordMutation:
    def mutate(record: dict[str, Any]) -> None:
        record[field] = value

    return mutate


def _delete_field(field: str) -> RecordMutation:
    def mutate(record: dict[str, Any]) -> None:
        record.pop(field, None)

    return mutate


def _manual_window_record() -> dict[str, Any]:
    return {
        "schema": "tensorlbm.three-col-ledger/v1",
        "task_key": "theme-siteadapt-1230-0416-37",
        "requested_cores": 4,
        "waited_s": 0.0,
        "wall_s": 100.0,
        "useful_s": 1.0,
        "useful_core_s": 300.0,
        "utilization": 0.01,
        "effective_efficiency": 0.75,
        "waste": 0.25,
        "calibration_s": None,
        "useful_steps_equiv": None,
    }


INVALID_COMPUTE: list[tuple[str, dict[str, Any], str]] = [
    (
        "useful_window_overclaim",
        {**_base_kwargs(), "calibration_s": None, "claimed_useful_steps": None, "useful_s": 1.0, "useful_core_s": 300.0},
        "USEFUL_CORE_OVER_WINDOW",
    ),
    (
        "zero_useful_window_nonzero_core_time",
        {**_base_kwargs(), "calibration_s": None, "claimed_useful_steps": None, "useful_s": 0.0, "useful_core_s": 1.0},
        "USEFUL_CORE_OVER_WINDOW",
    ),
    (
        "claimed_steps_without_calibration",
        {**_base_kwargs(), "calibration_s": None},
        "CALIBRATION_REQUIRED",
    ),
    (
        "claimed_steps_mismatch",
        {**_base_kwargs(), "claimed_useful_steps": 999.0},
        "CALIBRATION_AS_NUMERATOR",
    ),
    (
        "peak_addition_regression",
        {**_base_kwargs(), "calibration_s": None, "claimed_useful_steps": None, "useful_core_s": 401.0},
        "PEAK_ADDITION",
    ),
    (
        "useful_over_wall_regression",
        {**_base_kwargs(), "calibration_s": None, "claimed_useful_steps": None, "useful_s": 101.0},
        "USEFUL_OVER_WALL",
    ),
]

INVALID_RECORDS: list[tuple[str, Callable[[types.ModuleType], dict[str, Any]], str]] = [
    (
        "tampered_useful_steps_equiv",
        lambda m: {**_record_from(m, _base_kwargs()), "useful_steps_equiv": 123.0},
        "STEPS_EQUIV_MISMATCH",
    ),
    (
        "string_useful_steps_equiv",
        lambda m: {**_record_from(m, _base_kwargs()), "useful_steps_equiv": "100"},
        "STEPS_EQUIV_MISMATCH",
    ),
    (
        "missing_useful_steps_equiv",
        lambda m: _without(_record_from(m, _base_kwargs()), "useful_steps_equiv"),
        "INVALID",
    ),
    (
        "nonnull_steps_without_calibration",
        lambda m: {
            **_record_from(m, {**_base_kwargs(), "calibration_s": None, "claimed_useful_steps": None}),
            "useful_steps_equiv": 1.0,
        },
        "STEPS_EQUIV_MISMATCH",
    ),
    (
        "tampered_claimed_steps_in_record",
        lambda m: {**_record_from(m, _base_kwargs()), "claimed_useful_steps": 999.0},
        "CALIBRATION_AS_NUMERATOR",
    ),
    (
        "self_consistent_but_impossible_window_record",
        lambda m: _manual_window_record(),
        "USEFUL_CORE_OVER_WINDOW",
    ),
]


def _without(record: dict[str, Any], field: str) -> dict[str, Any]:
    record = copy.deepcopy(record)
    record.pop(field, None)
    return record


VALID_CONTROLS: list[tuple[str, dict[str, Any]]] = [
    (
        "canonical_no_calibration",
        {"requested_cores": 4, "waited_s": 0.0, "wall_s": 100.0, "useful_s": 50.0, "useful_core_s": 200.0},
    ),
    (
        "zero_useful",
        {"requested_cores": 4, "waited_s": 0.0, "wall_s": 100.0, "useful_s": 0.0, "useful_core_s": 0.0},
    ),
    (
        "one_core_useful_all_wall",
        {"requested_cores": 10, "waited_s": 0.0, "wall_s": 100.0, "useful_s": 100.0, "useful_core_s": 100.0},
    ),
    (
        "all_cores_useful_all_wall",
        {"requested_cores": 4, "waited_s": 0.0, "wall_s": 100.0, "useful_s": 100.0, "useful_core_s": 400.0},
    ),
    ("calibration_with_claimed_steps", _base_kwargs()),
    (
        "calibration_without_claimed_steps",
        {**_base_kwargs(), "claimed_useful_steps": None},
    ),
    (
        "roundoff_inside_window_tolerance",
        {"requested_cores": 4, "waited_s": 0.0, "wall_s": 100.0, "useful_s": 50.0, "useful_core_s": 200.0 * (1.0 + 5e-13)},
    ),
    (
        "queue_wait_exceeds_running_wall",
        {"requested_cores": 8, "waited_s": 3600.0, "wall_s": 60.0, "useful_s": 60.0, "useful_core_s": 480.0},
    ),
]


def _relative_error(stored: float, expected: float) -> float:
    return abs(stored - expected) / max(1.0, abs(stored), abs(expected))


def audit_samples(module: types.ModuleType) -> dict[str, Any]:
    payload = json.loads(SAMPLES.read_text(encoding="utf-8"))
    rows = []
    worst = 0.0
    for record in payload["records"]:
        kwargs = {
            "requested_cores": record["requested_cores"],
            "waited_s": record["waited_s"],
            "wall_s": record["wall_s"],
            "useful_s": record["useful_s"],
            "useful_core_s": record["useful_core_s"],
            "calibration_s": record.get("calibration_s"),
            "claimed_useful_steps": record.get("claimed_useful_steps"),
        }
        recomputed = module.compute_three_col_ledger(**kwargs)
        errors = {
            field: _relative_error(float(record[field]), float(recomputed[field]))
            for field in ("utilization", "effective_efficiency", "waste")
        }
        worst = max(worst, *errors.values())
        ok, reasons = module.validate_ledger_record(record)
        rows.append({"case": record.get("case"), "relative_errors": errors, "validated": ok, "reasons": reasons})
    return {"n_records": len(rows), "max_relative_error": worst, "records": rows}


def run_audit(baseline_ref: str) -> dict[str, Any]:
    baseline = load_baseline(baseline_ref)
    current = load_current()
    invalid = []
    for name, kwargs, expected_code in INVALID_COMPUTE:
        invalid.append(
            {
                "name": name,
                "path": "compute",
                "expected_code": expected_code,
                "baseline": compute_outcome(baseline, kwargs),
                "current": compute_outcome(current, kwargs),
            }
        )
    for name, factory, expected_code in INVALID_RECORDS:
        invalid.append(
            {
                "name": name,
                "path": "validate",
                "expected_code": expected_code,
                "baseline": validate_outcome(baseline, factory(baseline)),
                "current": validate_outcome(current, factory(current)),
            }
        )

    valid = []
    for name, kwargs in VALID_CONTROLS:
        computed = compute_outcome(current, kwargs)
        validated = (
            validate_outcome(current, computed["record"])
            if computed["outcome"] == "accepted"
            else {"outcome": "not_run", "codes": [], "reasons": []}
        )
        valid.append({"name": name, "compute": computed["outcome"], "validate": validated["outcome"]})

    samples = audit_samples(current)
    current_rejected = sum(row["current"]["outcome"] == "rejected" for row in invalid)
    baseline_accepted = sum(row["baseline"]["outcome"] == "accepted" for row in invalid)
    valid_accepted = sum(row["compute"] == "accepted" and row["validate"] == "accepted" for row in valid)
    expected_codes_ok = all(
        row["expected_code"] in row["current"]["codes"] for row in invalid
    )
    return {
        "schema": SCHEMA,
        "baseline_ref": baseline_ref,
        "tool_sha256": hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest(),
        "n_invalid": len(invalid),
        "baseline_accepted_invalid": baseline_accepted,
        "current_rejected_invalid": current_rejected,
        "current_crashed_invalid": sum(row["current"]["outcome"] == "crash" for row in invalid),
        "expected_codes_ok": expected_codes_ok,
        "n_valid_controls": len(valid),
        "valid_controls_accepted": valid_accepted,
        "samples": samples,
        "invalid": invalid,
        "valid_controls": valid,
        "fixed_contract": (
            current_rejected == len(invalid)
            and expected_codes_ok
            and valid_accepted == len(valid)
            and samples["n_records"] == 4
            and samples["max_relative_error"] <= 1e-12
        ),
    }


def write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 canonical ledger contract audit",
        "",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Baseline accepted invalid records: {report['baseline_accepted_invalid']}/{report['n_invalid']}",
        f"- Current rejected invalid records: {report['current_rejected_invalid']}/{report['n_invalid']}",
        f"- Current crashes: {report['current_crashed_invalid']}",
        f"- Expected reason codes present: {report['expected_codes_ok']}",
        f"- Legal controls accepted: {report['valid_controls_accepted']}/{report['n_valid_controls']}",
        f"- Archived samples recomputed: {report['samples']['n_records']}/4",
        f"- Maximum sample relative error: {report['samples']['max_relative_error']:.3e}",
        f"- Fixed contract: {report['fixed_contract']}",
        "",
        "| invalid case | path | baseline | current | expected code |",
        "|---|---|---|---|---|",
    ]
    for row in report["invalid"]:
        lines.append(
            f"| {row['name']} | {row['path']} | {row['baseline']['outcome']} | "
            f"{row['current']['outcome']} | {row['expected_code']} |"
        )
    lines.extend(
        [
            "",
            "Disposition: pending independent review; no engineering acceptance is self-declared.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = run_audit(args.baseline_ref)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    write_md(Path(args.md), report)
    print(
        json.dumps(
            {
                "out": str(out),
                "baseline_accepted_invalid": report["baseline_accepted_invalid"],
                "current_rejected_invalid": report["current_rejected_invalid"],
                "valid_controls_accepted": report["valid_controls_accepted"],
                "sample_max_rel_error": report["samples"]["max_relative_error"],
                "fixed_contract": report["fixed_contract"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["fixed_contract"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
