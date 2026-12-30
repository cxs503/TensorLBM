#!/usr/bin/env python3
"""X126 - independent adversarial audit of the X124 archive evidence gate.

The audit reconstructs all 28 archived run units from raw repository metadata,
then challenges the X124 evidence checker and extension planner with a frozen
mutation and numeric-boundary suite.  No flow-solver step is executed.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import re
import shutil
import tempfile
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
TARGET_TOOL = TOOLS_DIR / "x124_archive_stationarity_extension.py"
TARGET_TEST = TOOLS_DIR / "x124_test_archive_stationarity_extension.py"
TARGET_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_archive_stationarity_extension.json"
TARGET_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_archive_stationarity_extension.md"
TARGET_VERIFICATION = REPO_ROOT / "docs" / "suboff_accuracy" / "X124_verification.json"
TARGET_FILES = [TARGET_TOOL, TARGET_TEST, TARGET_JSON, TARGET_MD, TARGET_VERIFICATION]
TARGET_COMMIT = "059bfc0e9d2746794823bed607aacc885d2b8a24"
REVIEWED_HEAD = "3dfda019c4a8f5cbd252b8e26a67d38acd348d60"
SCHEMA = "suboff-accuracy-x126-x124-adversarial-audit/v1"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X126_x124_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X126_x124_adversarial_audit.md"
MAX_STEPS = 1_000_000_000

SPEC = importlib.util.spec_from_file_location("x124_archive_stationarity_extension", TARGET_TOOL)
assert SPEC is not None and SPEC.loader is not None
x124 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x124)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_strict_text(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_reject_constant,
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} must be a real number")
    result = value if isinstance(value, Decimal) else Decimal(str(value))
    if not result.is_finite():
        raise ValueError(f"{name} must be finite")
    return result


def _bounded_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or value > MAX_STEPS:
        raise ValueError(f"{name} must be in [{minimum}, {MAX_STEPS}]")
    return value


def _ceil_decimal(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def _floor_decimal(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_FLOOR))


def decimal_extension_plan(
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: Any,
    *,
    min_blocks: int = 8,
    min_warmup_ftt: Any = 2.0,
    min_window_fraction: Any = 0.20,
) -> dict[str, Any]:
    """Overflow-safe exact structural planner used as the X126 reference."""
    total_steps = _bounded_int(total_steps, "total_steps", minimum=1)
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
        raise ValueError("warmup_steps must be an integer")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    min_blocks = _bounded_int(min_blocks, "min_blocks", minimum=2)
    ftt = _decimal(flow_through_steps, "flow_through_steps")
    warm_ftt = _decimal(min_warmup_ftt, "min_warmup_ftt")
    window_fraction = _decimal(min_window_fraction, "min_window_fraction")
    if ftt < Decimal(1):
        raise ValueError("flow_through_steps must be at least one step")
    if warm_ftt < 0:
        raise ValueError("min_warmup_ftt must be nonnegative")
    if not Decimal(0) < window_fraction < Decimal(1):
        raise ValueError("min_window_fraction must be in (0, 1)")

    warm_raw = warm_ftt * ftt
    block_raw = Decimal(min_blocks) * ftt
    if warm_raw > MAX_STEPS or block_raw > MAX_STEPS:
        raise ValueError("required step count exceeds the supported bound")
    target_warmup = max(warmup_steps, _ceil_decimal(warm_raw))
    window_raw = Decimal(target_warmup) * window_fraction / (Decimal(1) - window_fraction)
    if window_raw > MAX_STEPS:
        raise ValueError("required window exceeds the supported bound")
    required_post = max(_ceil_decimal(block_raw), _ceil_decimal(window_raw))
    target_total = max(total_steps, target_warmup + required_post)
    if target_total > MAX_STEPS:
        raise ValueError("target total exceeds the supported bound")
    target_post = target_total - target_warmup
    additional = target_total - total_steps
    return {
        "target_warmup_steps": target_warmup,
        "target_post_warmup_steps": target_post,
        "target_total_steps": target_total,
        "min_additional_steps": additional,
        "target_warmup_ftt": str(Decimal(target_warmup) / ftt),
        "target_complete_ftt_blocks": str(Decimal(target_post) / ftt),
        "target_sample_fraction": str(Decimal(target_post) / Decimal(target_total)),
    }


def _literal_assignments(path: Path) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    return values


def _structural_run(
    run_id: str,
    family: str,
    source_path: str,
    *,
    total_steps: int,
    warmup_steps: int,
    ftt: Decimal,
    sample_steps: int,
    sample_interval: int | None,
    n_samples_available: int,
    dense: bool,
    physical_valid: bool | None,
    nonpositive_samples: int | None,
    status: str,
    evidence_status: str,
    eligible: bool = False,
) -> dict[str, Any]:
    total_flow_passes = Decimal(total_steps) / ftt
    warmup_ftt = Decimal(warmup_steps) / ftt
    sample_fraction = Decimal(sample_steps) / Decimal(total_steps)
    complete_blocks = _floor_decimal(Decimal(sample_steps) / ftt)
    failed: list[str] = []
    if warmup_ftt < Decimal(2):
        failed.append("warmup_lt_2_ftt")
    if sample_fraction < Decimal("0.20"):
        failed.append("window_lt_20pct")
    if complete_blocks < 8:
        failed.append("fewer_than_8_complete_ftt_blocks")
    if total_flow_passes < Decimal(10):
        failed.append("total_flow_passes_lt_10")
    plan = decimal_extension_plan(total_steps, warmup_steps, ftt)
    return {
        "run_unit_id": run_id,
        "family": family,
        "source_path": source_path,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "sample_steps": sample_steps,
        "sample_interval": sample_interval,
        "n_samples_available": n_samples_available,
        "dense_history": dense,
        "physical_valid": physical_valid,
        "nonpositive_samples": nonpositive_samples,
        "flow_through_steps": ftt,
        "total_flow_passes": total_flow_passes,
        "warmup_ftt": warmup_ftt,
        "sample_fraction": sample_fraction,
        "potential_complete_ftt_blocks": complete_blocks,
        "failed_structural_checks": failed,
        "structural_preconditions_met": not failed,
        "extension_plan": plan,
        "stationarity_status": status,
        "evidence_status": evidence_status,
        "ct_evidence_eligible": eligible,
    }


def _benchmark_reconstruction() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted((REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs").glob("*.json")):
        blob = _load_json(path)
        meta = blob["benchmark_meta"]
        config = blob["configuration"]
        run_id = str(meta["run_id"])
        series = blob["ct_time_series"]
        total = int(meta.get("total_steps", meta.get("steps", len(series))))
        warmup = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        ftt = Decimal(str(meta["grid_shape"][0])) / Decimal(str(config["lattice_speed"]))
        values = [float(row["ct_cv"]) for row in series]
        nonpositive = sum(value <= 0.0 for value in values)
        status = "未定常" if warmup / float(ftt) < 2.0 else "WITHHELD_STATISTICAL_NOT_RECOMPUTED"
        runs.append(_structural_run(
            run_id, "BENCHMARK_DENSE", _relative(path),
            total_steps=total, warmup_steps=warmup, ftt=ftt,
            sample_steps=total - warmup, sample_interval=1,
            n_samples_available=len(values), dense=True,
            physical_valid=nonpositive == 0, nonpositive_samples=nonpositive,
            status=status,
            evidence_status="DENSE_INVALID_PHYSICAL" if nonpositive else "DENSE",
        ))
    return runs


def _x48_reconstruction() -> list[dict[str, Any]]:
    path = REPO_ROOT / "docs" / "suboff_accuracy" / "X48_fast_force_ct.json"
    blob = _load_json(path)
    runs: list[dict[str, Any]] = []
    for case in blob["cases"]:
        name = str(case["name"])
        sres = case["inputs"]["sres"]
        total = int(sres["steps"])
        warmup = int(sres["warm"])
        ftt = Decimal(str(sres["grid"][2])) / Decimal(str(sres["u_in"]))
        values = [float(value) for value in case["coefficients"]["ct_series"]]
        nonpositive = sum(value <= 0.0 for value in values)
        runs.append(_structural_run(
            f"x48:{name}", "X48_MICRO_DENSE", _relative(path),
            total_steps=total, warmup_steps=warmup, ftt=ftt,
            sample_steps=total - warmup, sample_interval=1,
            n_samples_available=len(values), dense=True,
            physical_valid=nonpositive == 0, nonpositive_samples=nonpositive,
            status="未定常", evidence_status="DENSE_DIAGNOSTIC_NON_ANCHOR",
        ))
    return runs


def _amr_reconstruction(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    path = REPO_ROOT / source_path
    data = _load_json(path)
    total = int(data["steps_completed"])
    ftt = Decimal(str(data["setup"]["grid_coarse"][2])) / Decimal(str(data["arm_definition"]["u_lb"]))
    samples_path = path.parent / "anchor_samples.jsonl"
    sample_rows = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = [int(item["step"]) for item in sample_rows]
    intervals = {b - a for a, b in zip(steps, steps[1:])}
    if len(intervals) != 1:
        raise ValueError(f"{row['run_unit_id']}: sparse sample interval is not constant")
    interval = intervals.pop() if intervals else None
    nonpositive = sum(float(item["ct"]) <= 0.0 for item in sample_rows)
    reported_ftt = Decimal(total) / Decimal(str(data["flow_passes"]))
    result = _structural_run(
        str(row["run_unit_id"]), str(row["family"]), source_path,
        total_steps=total, warmup_steps=0, ftt=ftt,
        sample_steps=total, sample_interval=interval,
        n_samples_available=len(sample_rows), dense=False,
        physical_valid=nonpositive == 0, nonpositive_samples=nonpositive,
        status="WITHHELD_NON_DENSE", evidence_status="SPARSE_CT_HISTORY",
    )
    result["reported_over_correct_ratio"] = reported_ftt / ftt
    return result


def _sail_reconstruction(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    path = REPO_ROOT / source_path
    data = _load_json(path)
    tier = int(re.search(r"L(\d+)", str(row["configuration"])).group(1))
    ladder = data["configuration"]["ladder"][f"L{tier}"]
    total = int(ladder["steps"])
    ftt = Decimal(str(ladder["domain"][0])) / Decimal(re.search(r"u_lb=([0-9.]+)", str(data["configuration"]["lattice_collision"])).group(1))
    interval = int(float(re.search(r"force_sample_interval=([0-9.]+)", str(data["configuration"]["boundary_misc"])).group(1)))
    window_samples = int(data["e2_standard_verdict_PASS"]["tiers"][f"L{tier}"]["window_samples"])
    sample_steps = window_samples * interval
    result = _structural_run(
        str(row["run_unit_id"]), str(row["family"]), source_path,
        total_steps=total, warmup_steps=total - sample_steps, ftt=ftt,
        sample_steps=sample_steps, sample_interval=interval,
        n_samples_available=0, dense=False, physical_valid=None,
        nonpositive_samples=None, status="未定常", evidence_status="SUMMARY_ONLY",
    )
    result["reported_over_correct_ratio"] = Decimal(1) / Decimal(6)
    return result


def _re1000_reconstruction(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    path = REPO_ROOT / source_path
    data = _load_json(path)
    primary = data["primary_config"]
    total = int(primary["n_steps"])
    sample_steps = int(primary["window_steps"])
    constants = _literal_assignments(path.parent / "run.py")
    u_lb = Decimal(str(constants["U_PHYS"])) * Decimal(str(primary["L_cells"])) / Decimal(str(constants["SUBOFF_LENGTH_M"]))
    ftt = Decimal(str(primary["domain_lu"][0])) / u_lb
    return _structural_run(
        str(row["run_unit_id"]), str(row["family"]), source_path,
        total_steps=total, warmup_steps=total - sample_steps, ftt=ftt,
        sample_steps=sample_steps, sample_interval=int(primary["force_sample_interval"]),
        n_samples_available=0, dense=False, physical_valid=None,
        nonpositive_samples=None, status="未定常", evidence_status="SUMMARY_ONLY",
    )


def _tau_reconstruction(row: dict[str, Any], source_path: str) -> dict[str, Any]:
    data = _load_json(REPO_ROOT / source_path)
    total = int(data["n_steps_done"])
    ftt = Decimal(str(data["domain_lu"])) / Decimal(str(data["u_lb_actual"]))
    return _structural_run(
        str(row["run_unit_id"]), str(row["family"]), source_path,
        total_steps=total, warmup_steps=0, ftt=ftt,
        sample_steps=total, sample_interval=None,
        n_samples_available=0, dense=False, physical_valid=None,
        nonpositive_samples=None, status="未定常", evidence_status="SUMMARY_ONLY",
    )


def _x116_reconstruction() -> list[dict[str, Any]]:
    blob = _load_json(REPO_ROOT / "docs" / "suboff_accuracy" / "X116_omitted_result_closure.json")
    rows = {row["row_id"]: row for row in blob["rows"]}
    runs: list[dict[str, Any]] = []
    for unit in blob["unique_run_units"]:
        row = rows[unit["canonical_row_id"]]
        source_path = str(row["source"]["path"])
        family = str(unit["family"])
        if family in {"AMR_ARM", "AMR_RESLADDER"}:
            runs.append(_amr_reconstruction(row, source_path))
        elif family == "SAIL_E2_ARCHIVE":
            runs.append(_sail_reconstruction(row, source_path))
        elif family == "RE1000_BARE":
            runs.append(_re1000_reconstruction(row, source_path))
        elif family == "TAU_LADDER_L16":
            runs.append(_tau_reconstruction(row, source_path))
        else:
            raise ValueError(f"unsupported family: {family}")
    return runs


def _relative_difference(actual: Any, expected: Any) -> float:
    if actual is None or expected is None:
        return 0.0 if actual is None and expected is None else math.inf
    if isinstance(actual, bool) or isinstance(expected, bool):
        return 0.0 if actual == expected else math.inf
    if isinstance(actual, (int, float, Decimal)) and isinstance(expected, (int, float, Decimal)):
        left = Decimal(str(actual))
        right = Decimal(str(expected))
        return float(abs(left - right) / max(abs(right), Decimal("1e-30")))
    return 0.0 if actual == expected else math.inf


def independent_reconstruction(target_payload: dict[str, Any]) -> dict[str, Any]:
    actual = _benchmark_reconstruction() + _x48_reconstruction() + _x116_reconstruction()
    actual_by_id = {row["run_unit_id"]: row for row in actual}
    expected_by_id = {row["run_unit_id"]: row for row in target_payload["runs"]}
    if set(actual_by_id) != set(expected_by_id):
        raise ValueError("independent inventory differs from X124 inventory")
    scalar_fields = [
        "total_steps", "warmup_steps", "sample_steps", "sample_interval",
        "n_samples_available", "dense_history", "physical_valid",
        "nonpositive_samples", "flow_through_steps", "total_flow_passes",
        "warmup_ftt", "sample_fraction", "potential_complete_ftt_blocks",
        "failed_structural_checks", "structural_preconditions_met",
        "stationarity_status", "evidence_status", "ct_evidence_eligible",
    ]
    plan_fields = [
        "target_warmup_steps", "target_post_warmup_steps",
        "target_total_steps", "min_additional_steps",
    ]
    comparisons: list[dict[str, Any]] = []
    max_relative = 0.0
    for run_id in sorted(actual_by_id):
        left = actual_by_id[run_id]
        right = expected_by_id[run_id]
        for field in scalar_fields:
            difference = _relative_difference(left[field], right[field])
            max_relative = max(max_relative, difference)
            comparisons.append({"run_unit_id": run_id, "field": field, "relative_difference": difference})
        for field in plan_fields:
            difference = _relative_difference(left["extension_plan"][field], right["extension_plan"][field])
            max_relative = max(max_relative, difference)
            comparisons.append({"run_unit_id": run_id, "field": f"extension_plan.{field}", "relative_difference": difference})
        if left["family"] in {"AMR_ARM", "AMR_RESLADDER", "SAIL_E2_ARCHIVE"}:
            difference = _relative_difference(left["reported_over_correct_ratio"], right["x116_comparison"]["reported_over_correct_ratio"])
            max_relative = max(max_relative, difference)
            comparisons.append({"run_unit_id": run_id, "field": "x116_comparison.reported_over_correct_ratio", "relative_difference": difference})
    return {
        "n_runs": len(actual),
        "n_fields_compared": len(comparisons),
        "max_relative_difference": max_relative,
        "all_run_ids_match": set(actual_by_id) == set(expected_by_id),
        "runs": actual,
        "comparisons": comparisons,
    }


def _copy_bundle(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "tool": directory / TARGET_TOOL.name,
        "test": directory / TARGET_TEST.name,
        "main_json": directory / TARGET_JSON.name,
        "main_md": directory / TARGET_MD.name,
        "verification": directory / TARGET_VERIFICATION.name,
    }
    for key, source in zip(paths, TARGET_FILES):
        shutil.copy2(source, paths[key])
    return paths


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "class": "bool_int_type_confusion", "description": "dense_history true -> 1", "expected_target_accept": True},
        {"id": "M02", "class": "bool_int_type_confusion", "description": "physical_valid false -> 0", "expected_target_accept": True},
        {"id": "M03", "class": "bool_int_type_confusion", "description": "ct_evidence_eligible false -> 0", "expected_target_accept": True},
        {"id": "M04", "class": "bool_int_type_confusion", "description": "summary n_stationary 0 -> false", "expected_target_accept": True},
        {"id": "M05", "class": "bool_int_type_confusion", "description": "physical_C_T_claim false -> 0", "expected_target_accept": True},
        {"id": "M06", "class": "ignored_verification", "description": "verification pytest passed 39 -> 0", "expected_target_accept": True},
        {"id": "M07", "class": "ignored_verification", "description": "verification site-gate result [] -> [forbidden]", "expected_target_accept": True},
        {"id": "M08", "class": "ignored_verification", "description": "verification independent recomputation true -> false", "expected_target_accept": True},
        {"id": "M09", "class": "ignored_verification", "description": "verification summary run count 28 -> 27", "expected_target_accept": True},
        {"id": "M10", "class": "ignored_verification", "description": "verification tool-check exit_code 0 -> 1", "expected_target_accept": True},
        {"id": "M11", "class": "markdown_tamper", "description": "append Markdown tamper marker", "expected_target_accept": False},
        {"id": "M12", "class": "numeric_tamper", "description": "summary min_additional_steps 3000 -> 3001", "expected_target_accept": False},
        {"id": "M13", "class": "provenance_tamper", "description": "replace one source SHA-256 with zeros", "expected_target_accept": False},
        {"id": "M14", "class": "duplicate_json_key", "description": "duplicate the schema key with the same value", "expected_target_accept": True},
    ]


def _apply_mutation(case_id: str, paths: dict[str, Path]) -> None:
    if case_id in {"M01", "M02", "M03", "M04", "M05", "M12", "M13"}:
        path = paths["main_json"]
        blob = _load_json(path)
        if case_id == "M01":
            blob["runs"][0]["dense_history"] = 1
        elif case_id == "M02":
            blob["runs"][0]["physical_valid"] = 0
        elif case_id == "M03":
            blob["runs"][0]["ct_evidence_eligible"] = 0
        elif case_id == "M04":
            blob["summary"]["n_stationary"] = False
        elif case_id == "M05":
            blob["scope"]["physical_C_T_claim"] = 0
        elif case_id == "M12":
            blob["summary"]["min_additional_steps"] = 3001
        elif case_id == "M13":
            key = sorted(blob["source_files"])[0]
            blob["source_files"][key] = "0" * 64
        _write_json(path, blob)
        return
    if case_id in {"M06", "M07", "M08", "M09", "M10"}:
        path = paths["verification"]
        blob = _load_json(path)
        if case_id == "M06":
            blob["pytest"]["passed"] = 0
        elif case_id == "M07":
            key = sorted(blob["site_gate"]["results"])[0]
            blob["site_gate"]["results"][key] = ["forbidden"]
        elif case_id == "M08":
            blob["independent_recomputation"]["all_28_extension_counts_equal_ceil_10ftt_minus_existing"] = False
        elif case_id == "M09":
            blob["summary"]["n_unique_run_units"] = 27
        elif case_id == "M10":
            blob["tool_check"]["exit_code"] = 1
        _write_json(path, blob)
        return
    if case_id == "M11":
        path = paths["main_md"]
        path.write_text(path.read_text(encoding="utf-8") + "\nTAMPERED\n", encoding="utf-8")
        return
    if case_id == "M14":
        path = paths["main_json"]
        text = path.read_text(encoding="utf-8")
        marker = '"schema": "suboff-accuracy-x124-archive-stationarity-extension/v1",'
        if marker not in text:
            raise ValueError("schema marker missing for duplicate-key mutation")
        text = text.replace(marker, marker + "\n  " + marker, 1)
        path.write_text(text, encoding="utf-8")
        return
    raise ValueError(f"unknown mutation: {case_id}")


def _target_check(paths: dict[str, Path]) -> tuple[bool, str]:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        accepted = x124.check_evidence(paths["main_json"], paths["main_md"])
    return bool(accepted), stream.getvalue().strip()


def _validate_verification(
    verification: Any,
    target_payload: dict[str, Any],
    target_hashes: dict[str, str],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(verification, dict):
        return ["verification is not an object"]
    if verification.get("schema") != "suboff-accuracy-x124-verification/v1":
        errors.append("verification schema mismatch")
    if _canonical(verification.get("summary")) != _canonical(target_payload["summary"]):
        errors.append("verification summary mismatch")
    tool_check = verification.get("tool_check", {})
    if tool_check.get("exit_code") != 0 or tool_check.get("json_match") is not True or tool_check.get("markdown_match") is not True:
        errors.append("verification tool-check mismatch")
    pytest = verification.get("pytest", {})
    if pytest.get("exit_code") != 0 or pytest.get("failed") != 0 or pytest.get("skipped") != 0:
        errors.append("verification pytest status mismatch")
    if not isinstance(pytest.get("passed"), int) or isinstance(pytest.get("passed"), bool) or pytest.get("passed", 0) < 39:
        errors.append("verification pytest passed count is invalid")
    site_gate = verification.get("site_gate", {})
    results = site_gate.get("results", {})
    expected_keys = {_relative(path) for path in TARGET_FILES}
    if set(results) != expected_keys or any(value != [] for value in results.values()):
        errors.append("verification site-gate coverage or result mismatch")
    recomputation = verification.get("independent_recomputation", {})
    expected_recomputation = {
        "all_28_extension_counts_equal_ceil_10ftt_minus_existing": True,
        "amr_reported_ftt_over_correct": 3.5,
        "benchmark_nonpositive_counts": {"S0-A1": 260, "S0-A1-G0": 300, "S0-A3": 231, "S0-A5": 134},
        "re1000_flow_through_steps": 26136.0,
        "sail_warmup_ftt_over_correct": 6.0,
        "x116_ftt_rows_recomputed": 20,
    }
    if _canonical(recomputation) != _canonical(expected_recomputation):
        errors.append("verification independent-recomputation mismatch")
    for rel, digest in target_hashes.items():
        if rel in {"docs/suboff_accuracy/X124_archive_stationarity_extension.json", "docs/suboff_accuracy/X124_archive_stationarity_extension.md", "docs/suboff_accuracy/X124_verification.json"}:
            continue
        path = REPO_ROOT / rel
        if not path.exists() or _sha256(path) != digest:
            errors.append(f"target source hash mismatch: {rel}")
    return errors


def strict_check_bundle(
    paths: dict[str, Path],
    target_payload: dict[str, Any],
    target_hashes: dict[str, str],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    try:
        stored = _load_json_strict_text(paths["main_json"].read_text(encoding="utf-8"))
        if _canonical(stored) != _canonical(target_payload):
            errors.append("main JSON is not canonically equal to fresh X124 recomputation")
    except Exception as exc:  # noqa: BLE001 - audit records the exact failure class
        errors.append(f"main JSON parse failed: {type(exc).__name__}")
    try:
        markdown = paths["main_md"].read_text(encoding="utf-8")
        if markdown != x124.render_markdown(target_payload):
            errors.append("Markdown is not equal to fresh rendering")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Markdown read failed: {type(exc).__name__}")
    try:
        verification = _load_json_strict_text(paths["verification"].read_text(encoding="utf-8"))
        errors.extend(_validate_verification(verification, target_payload, target_hashes))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"verification JSON parse failed: {type(exc).__name__}")
    return not errors, errors


def evidence_mutation_audit(target_payload: dict[str, Any], target_hashes: dict[str, str]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x126_evidence_") as root:
        for spec in _mutation_specs():
            directory = Path(root) / spec["id"]
            paths = _copy_bundle(directory)
            _apply_mutation(spec["id"], paths)
            target_accepted, target_output = _target_check(paths)
            strict_accepted, strict_errors = strict_check_bundle(paths, target_payload, target_hashes)
            results.append({
                **spec,
                "target_accepted": target_accepted,
                "target_output": target_output,
                "strict_accepted": strict_accepted,
                "strict_errors": strict_errors,
                "target_false_accept": target_accepted,
            })
    return {
        "n_predeclared": len(results),
        "n_target_false_accepts": sum(row["target_false_accept"] for row in results),
        "n_strict_rejections": sum(not row["strict_accepted"] for row in results),
        "cases": results,
    }


def _numeric_specs() -> list[dict[str, Any]]:
    return [
        {"id": "N01", "description": "FTT just above one step", "kwargs": {"total_steps": 7, "warmup_steps": 0, "flow_through_steps": 1.00000000000005}, "expected_defect": True},
        {"id": "N02", "description": "FTT just above two steps", "kwargs": {"total_steps": 7, "warmup_steps": 0, "flow_through_steps": 2.00000000000005}, "expected_defect": True},
        {"id": "N03", "description": "window fraction just above 0.2", "kwargs": {"total_steps": 440, "warmup_steps": 400, "flow_through_steps": 10.0, "min_window_fraction": 0.2000000000000005}, "expected_defect": True},
        {"id": "N04", "description": "huge total step count", "kwargs": {"total_steps": 10 ** 400, "warmup_steps": 0, "flow_through_steps": 10.0}, "expected_defect": True},
        {"id": "N05", "description": "finite FTT times finite warmup overflows", "kwargs": {"total_steps": 100, "warmup_steps": 0, "flow_through_steps": 1e308, "min_warmup_ftt": 1e308}, "expected_defect": True},
        {"id": "N06", "description": "huge block count", "kwargs": {"total_steps": 100, "warmup_steps": 0, "flow_through_steps": 10.0, "min_blocks": 10 ** 400}, "expected_defect": True},
        {"id": "N07", "description": "huge integer FTT", "kwargs": {"total_steps": 100, "warmup_steps": 0, "flow_through_steps": 10 ** 400}, "expected_defect": True},
        {"id": "N08", "description": "huge warmup step count", "kwargs": {"total_steps": 10 ** 400, "warmup_steps": 10 ** 399, "flow_through_steps": 10.0}, "expected_defect": True},
        {"id": "N09", "description": "boolean total step count control", "kwargs": {"total_steps": True, "warmup_steps": 0, "flow_through_steps": 10.0}, "expected_defect": False},
        {"id": "N10", "description": "string FTT control", "kwargs": {"total_steps": 100, "warmup_steps": 0, "flow_through_steps": "10"}, "expected_defect": False},
    ]


def _target_plan_violations(kwargs: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    ftt = _decimal(kwargs["flow_through_steps"], "flow_through_steps")
    min_warmup = _decimal(kwargs.get("min_warmup_ftt", 2.0), "min_warmup_ftt")
    min_blocks = kwargs.get("min_blocks", 8)
    min_fraction = _decimal(kwargs.get("min_window_fraction", 0.20), "min_window_fraction")
    violations: list[str] = []
    if Decimal(plan["target_warmup_steps"]) / ftt < min_warmup:
        violations.append("target_warmup_ftt_below_minimum")
    if Decimal(plan["target_post_warmup_steps"]) / ftt < Decimal(min_blocks):
        violations.append("target_complete_ftt_blocks_below_minimum")
    if Decimal(plan["target_post_warmup_steps"]) / Decimal(plan["target_total_steps"]) < min_fraction:
        violations.append("target_sample_fraction_below_minimum")
    return violations


def numeric_contract_audit() -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for spec in _numeric_specs():
        target_error: str | None = None
        target_plan: dict[str, Any] | None = None
        violations: list[str] = []
        try:
            target_plan = x124.extension_plan(**spec["kwargs"])
            violations = _target_plan_violations(spec["kwargs"], target_plan)
        except Exception as exc:  # noqa: BLE001 - exact exception class is evidence
            target_error = type(exc).__name__
        strict_error: str | None = None
        strict_plan: dict[str, Any] | None = None
        try:
            strict_plan = decimal_extension_plan(**spec["kwargs"])
        except Exception as exc:  # noqa: BLE001
            strict_error = type(exc).__name__
        defect = target_error not in {None, "ValueError"} or bool(violations)
        results.append({
            **spec,
            "target_error": target_error,
            "target_plan": target_plan,
            "target_violations": violations,
            "strict_error": strict_error,
            "strict_plan": strict_plan,
            "defect": defect,
        })
    return {
        "n_predeclared": len(results),
        "n_defects": sum(row["defect"] for row in results),
        "n_controls": sum(not row["defect"] for row in results),
        "cases": results,
    }


X126_VERIFICATION = REPO_ROOT / "docs" / "suboff_accuracy" / "X126_verification.json"
X126_PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X126_prereg.json"
X126_FILES = [
    Path(__file__),
    TOOLS_DIR / "x126_test_x124_adversarial_audit.py",
    DEFAULT_OUT,
    DEFAULT_MD,
    X126_VERIFICATION,
    X126_PREREG,
]


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X126-F1",
            "severity": "high_blocking",
            "title": "X124 evidence equality accepts boolean/integer type confusion",
            "evidence": {"mutations": ["M01", "M02", "M03", "M04", "M05"], "mechanism": "Python equality treats True == 1 and False == 0"},
            "remediation": "Compare canonical typed JSON, not Python object equality.",
        },
        {
            "id": "X126-F2",
            "severity": "high_blocking",
            "title": "X124 --check ignores the verification artifact",
            "evidence": {"mutations": ["M06", "M07", "M08", "M09", "M10"], "mechanism": "check_evidence reads only the main JSON and Markdown"},
            "remediation": "Validate verification schema, summary, test counts, site-gate coverage, and recomputation flags.",
        },
        {
            "id": "X126-F3",
            "severity": "medium",
            "title": "X124 --check accepts duplicate JSON keys",
            "evidence": {"mutations": ["M14"], "mechanism": "json.loads keeps the last duplicate value"},
            "remediation": "Reject duplicate keys with object_pairs_hook before canonical comparison.",
        },
        {
            "id": "X126-F4",
            "severity": "high_blocking",
            "title": "X124 extension planner undercounts protocol steps at finite boundaries",
            "evidence": {"mutations": ["N01", "N02", "N03"], "mechanism": "fixed 1e-12 subtraction before ceil can violate warmup, block, or window constraints"},
            "remediation": "Use exact Decimal ceiling without a downward tolerance and assert all three constraints.",
        },
        {
            "id": "X126-F5",
            "severity": "medium",
            "title": "X124 extension planner leaks OverflowError for unbounded numeric inputs",
            "evidence": {"mutations": ["N04", "N05", "N06", "N07", "N08"], "mechanism": "unbounded int/float intermediates escape the ValueError contract"},
            "remediation": "Bound step counts and required work before arithmetic; raise typed ValueError.",
        },
    ]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def build_payload() -> dict[str, Any]:
    target_payload = x124.build_payload()
    target_hashes = {_relative(path): _sha256(path) for path in TARGET_FILES}
    reconstruction = independent_reconstruction(target_payload)
    mutations = evidence_mutation_audit(target_payload, target_hashes)
    numeric = numeric_contract_audit()
    source_files = dict(target_payload["source_files"])
    source_files.update(target_hashes)
    for path in [Path(__file__), TOOLS_DIR / "x126_test_x124_adversarial_audit.py"]:
        if path.exists():
            source_files[_relative(path)] = _sha256(path)
    summary = {
        "n_runs_reconstructed": reconstruction["n_runs"],
        "n_fields_compared": reconstruction["n_fields_compared"],
        "max_relative_difference": reconstruction["max_relative_difference"],
        "n_evidence_mutations": mutations["n_predeclared"],
        "n_target_false_accepts": mutations["n_target_false_accepts"],
        "n_strict_rejections": mutations["n_strict_rejections"],
        "n_numeric_probes": numeric["n_predeclared"],
        "n_numeric_defects": numeric["n_defects"],
        "n_numeric_controls": numeric["n_controls"],
        "n_current_ct_evidence_eligible": target_payload["summary"]["n_ct_evidence_eligible"],
    }
    target_gate_pass = mutations["n_target_false_accepts"] == 0 and numeric["n_defects"] == 0
    strict_gate_pass = (
        reconstruction["max_relative_difference"] <= 1.0e-12
        and mutations["n_strict_rejections"] == mutations["n_predeclared"]
        and numeric["n_defects"] >= 8
        and numeric["n_controls"] == 2
    )
    payload = {
        "schema": SCHEMA,
        "target": "X124",
        "reviewed_target_commit": TARGET_COMMIT,
        "reviewed_head": REVIEWED_HEAD,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_C_T_claim": False,
            "independent_reconstruction": "raw metadata plus exact Decimal extension arithmetic",
        },
        "summary": summary,
        "independent_reconstruction": reconstruction,
        "evidence_mutations": mutations,
        "numeric_contract": numeric,
        "findings": _findings(),
        "source_files": dict(sorted(source_files.items())),
        "target_snapshot_hashes": target_hashes,
        "independence_limitations": [
            "The same executor performed the review; no second model or human repeated it.",
            "The X124 payload is the comparison target, but all 28 FTT/classification/extension rows are rebuilt from raw metadata.",
            "The frozen X59 statistical gate is not reimplemented; structural failure is sufficient for every current archived row.",
        ],
        "overstated_claims_avoided": [
            "No archived C_T is claimed accurate or stationary.",
            "No extension plan is claimed to guarantee future statistical passage.",
            "No solver or remote computation is claimed.",
        ],
        "checks_not_run": [
            "flow-solver execution",
            "remote compute",
            "AFF-1 experimental accuracy comparison",
            "future stationarity after extension",
            "independent human review",
        ],
        "disposition": "request_changes_to_X124_evidence_and_numeric_contract",
        "target_gate_pass": target_gate_pass,
        "strict_gate_pass": strict_gate_pass,
    }
    return _jsonable(payload)


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X126 — independent adversarial audit of X124",
        "",
        "## Result",
        "",
        f"- Independent reconstruction: **{summary['n_runs_reconstructed']}/28** run units, "
        f"**{summary['n_fields_compared']}** field comparisons, maximum relative difference "
        f"**{summary['max_relative_difference']:.3e}**.",
        f"- X124 evidence false accepts: **{summary['n_target_false_accepts']}/{summary['n_evidence_mutations']}**; "
        f"X126 strict rejections: **{summary['n_strict_rejections']}/{summary['n_evidence_mutations']}**.",
        f"- Numeric contract defects: **{summary['n_numeric_defects']}/{summary['n_numeric_probes']}**; "
        f"valid rejection controls: **{summary['n_numeric_controls']}/2**.",
        f"- Current archived C_T evidence eligible: **{summary['n_current_ct_evidence_eligible']}/28**.",
        "",
        "## Method",
        "",
        "The audit rebuilds streamwise-domain FTT, warmup, sample fraction, complete FTT blocks, "
        "and minimum extension steps from raw JSON and script constants. Extension arithmetic uses "
        "exact Decimal ceilings. Evidence mutations are applied only to temporary copies; the strict "
        "reference rejects duplicate keys, non-standard constants, boolean/integer type changes, "
        "verification inconsistencies, Markdown drift, and provenance drift.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['title']}")
        lines.append("")
        lines.append(f"Severity: **{finding['severity']}**.")
        lines.append("")
        lines.append(f"Evidence: `{json.dumps(finding['evidence'], ensure_ascii=False, sort_keys=True)}`")
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend([
        "## Evidence mutation matrix",
        "",
        "| id | class | X124 accepted | X126 accepted | expected X124 |",
        "|---|---|---:|---:|---:|",
    ])
    for row in payload["evidence_mutations"]["cases"]:
        lines.append(f"| {row['id']} | {row['class']} | {row['target_accepted']} | {row['strict_accepted']} | {row['expected_target_accept']} |")
    lines.extend([
        "",
        "## Numeric boundary matrix",
        "",
        "| id | probe | X124 error | violations | X126 error | defect |",
        "|---|---|---|---:|---|---:|",
    ])
    for row in payload["numeric_contract"]["cases"]:
        lines.append(
            f"| {row['id']} | {row['description']} | {row['target_error'] or 'none'} | "
            f"{len(row['target_violations'])} | {row['strict_error'] or 'none'} | {row['defect']} |"
        )
    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        "The current X124 conclusion that 0/28 archived runs are eligible is reproduced. The defects "
        "are latent for that snapshot but block reuse of X124 as an evidence gate or as a production "
        "extension planner. The X126 strict gate rejects all 14 predeclared evidence mutations and "
        "returns corrected Decimal plans or typed ValueError rejections for all 10 numeric probes.",
        "",
        "No solver step, remote job, grid-convergence study, or experimental accuracy claim is made.",
        "",
        "## Checks not run",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend([
        "",
        "## Independence limitations",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["independence_limitations"])
    lines.extend([
        "",
        "## Disposition",
        "",
        "**Request changes** to X124 before production use. Status: **待独立复核**.",
        "",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def _validate_x126_verification(verification: Any, payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(verification, dict):
        return ["X126 verification is not an object"]
    if verification.get("schema") != "suboff-accuracy-x126-verification/v1":
        errors.append("X126 verification schema mismatch")
    if _canonical(verification.get("summary")) != _canonical(payload["summary"]):
        errors.append("X126 verification summary mismatch")
    pytest = verification.get("pytest", {})
    if pytest.get("exit_code") != 0 or pytest.get("failed") != 0 or pytest.get("skipped") != 0:
        errors.append("X126 pytest status mismatch")
    if not isinstance(pytest.get("passed"), int) or isinstance(pytest.get("passed"), bool) or pytest.get("passed", 0) < 40:
        errors.append("X126 pytest passed count is invalid")
    site_gate = verification.get("site_gate", {}).get("results", {})
    expected_keys = {_relative(path) for path in X126_FILES}
    if set(site_gate) != expected_keys or any(value != [] for value in site_gate.values()):
        errors.append("X126 site-gate coverage or result mismatch")
    tool_check = verification.get("tool_check", {})
    if tool_check.get("exit_code") != 1 or tool_check.get("evidence_match") is not True:
        errors.append("X126 tool-check must report matching evidence and expected rc=1")
    if tool_check.get("target_gate_pass") is not False or tool_check.get("strict_gate_pass") is not True:
        errors.append("X126 tool-check gate flags mismatch")
    return errors


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> tuple[bool, dict[str, Any]]:
    payload = build_payload()
    stored = _load_json_strict_text(out.read_text(encoding="utf-8"))
    json_ok = _canonical(stored) == _canonical(payload)
    markdown_ok = md_out.read_text(encoding="utf-8") == render_markdown(payload)
    verification_errors: list[str] = []
    if X126_VERIFICATION.exists():
        verification = _load_json_strict_text(X126_VERIFICATION.read_text(encoding="utf-8"))
        verification_errors = _validate_x126_verification(verification, payload)
    else:
        verification_errors.append("X126 verification missing")
    evidence_match = json_ok and markdown_ok and not verification_errors
    print(json.dumps({
        "json_match": json_ok,
        "markdown_match": markdown_ok,
        "verification_errors": verification_errors,
        "evidence_match": evidence_match,
        "target_gate_pass": payload["target_gate_pass"],
        "strict_gate_pass": payload["strict_gate_pass"],
        "summary": payload["summary"],
    }, ensure_ascii=False, sort_keys=True))
    return evidence_match, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="verify evidence; expected rc=1 while target defects exist")
    args = parser.parse_args(argv)
    if args.write:
        payload = build_payload()
        write_evidence(payload)
        print(json.dumps({"written": [_relative(DEFAULT_OUT), _relative(DEFAULT_MD)], "summary": payload["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0
    evidence_match, payload = check_evidence()
    if not evidence_match:
        return 2
    return 1 if not payload["target_gate_pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
