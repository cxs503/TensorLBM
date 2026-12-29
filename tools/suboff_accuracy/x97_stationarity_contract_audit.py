#!/usr/bin/env python3
"""Independent adversarial audit of the X92 stationarity contract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import numbers
import subprocess
import tempfile
from collections.abc import Sequence as SequenceABC
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
X92_PATH = REPO_ROOT / "tools/suboff_accuracy/x92_stationarity_contract_audit.py"
X92_EVIDENCE = REPO_ROOT / "docs/suboff_accuracy/X92_stationarity_contract_audit.json"
X92_MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X92_stationarity_contract_audit.md"
X92_PREREG = REPO_ROOT / "docs/suboff_accuracy/X92_prereg.json"
X46_EVIDENCE = REPO_ROOT / "docs/suboff_accuracy/X46_bench_stationarity.json"
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
X97_PREREG = REPO_ROOT / "docs/suboff_accuracy/X97_prereg.json"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X97_stationarity_contract_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X97_stationarity_contract_audit.md"
RUN_ID = "x97_local_contract_audit_v1"


def _load_x92() -> Any:
    spec = importlib.util.spec_from_file_location("_x97_x92_audit_target", X92_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the X92 audit target")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X92 = _load_x92()


class StationarityContractError(ValueError):
    """Raised when input cannot be interpreted as valid stationarity evidence."""


class DuplicateKeyError(ValueError):
    """Raised when a JSON object contains the same key more than once."""


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _normalize_values(values: Any) -> np.ndarray:
    if isinstance(values, (str, bytes)) or np.ma.isMaskedArray(values):
        raise StationarityContractError(
            "values must be an unmasked one-dimensional real sequence"
        )
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise StationarityContractError("values must be one-dimensional")
        if values.dtype.kind == "b":
            raise StationarityContractError("boolean samples are not real C_T evidence")
        if values.dtype.kind == "O":
            materialized = values.tolist()
        elif values.dtype.kind in "iuf":
            materialized = values.tolist()
        else:
            raise StationarityContractError(
                "values must contain real numbers, not booleans or strings"
            )
    else:
        if isinstance(values, np.generic) or not isinstance(
            values, (SequenceABC, memoryview)
        ):
            raise StationarityContractError("values must be a one-dimensional sequence")
        materialized = list(values)
    for value in materialized:
        if not _is_real(value):
            raise StationarityContractError(
                "values must contain only real numbers, not booleans or strings"
            )
    try:
        normalized = np.asarray([float(value) for value in materialized], dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise StationarityContractError(
            "values must be representable as finite float64 samples"
        ) from exc
    if not np.all(np.isfinite(normalized)):
        raise StationarityContractError("values must all be finite")
    if not np.all(normalized > 0.0):
        raise StationarityContractError("C_T samples must be strictly positive")
    return normalized


def assess_stationarity_x97(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Strict reference gate: positive finite real input plus the X92 contract."""
    normalized = _normalize_values(values)
    try:
        result = X92.assess_stationarity_x92(
            normalized,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=flow_through_steps,
            ci_threshold_pct=ci_threshold_pct,
            half_window_diff_threshold_pct=half_window_diff_threshold_pct,
            trend_threshold_pct=trend_threshold_pct,
            min_blocks=min_blocks,
            min_window_fraction=min_window_fraction,
        )
    except Exception as exc:
        raise StationarityContractError(str(exc)) from exc
    result = dict(result)
    result["protocol_contract"] = "suboff-stationarity/frozen-v1+x92-full-window-trend+x97-positive-real"
    result["input_contract"] = {
        "all_samples_finite": True,
        "all_samples_strictly_positive": True,
        "normalized_dtype": "float64",
    }
    return result


def _run_callable(
    function: Callable[..., dict[str, Any]], case: dict[str, Any]
) -> dict[str, Any]:
    try:
        result = function(case["values"], **case["kwargs"])
        return {"accepted": True, "result": result, "error_type": None}
    except Exception as exc:
        return {"accepted": False, "result": None, "error_type": type(exc).__name__}


def _case(values: Any, *, total_steps: int = 100, warmup_steps: int = 20,
          flow_through_steps: float = 10.0, **overrides: Any) -> dict[str, Any]:
    kwargs = {
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "flow_through_steps": flow_through_steps,
        **overrides,
    }
    return {"values": values, "kwargs": kwargs}


def build_nonpositive_cases() -> list[dict[str, Any]]:
    base = 0.003142
    return [
        {"name": "zero_constant", "case": _case([0.0] * 100)},
        {"name": "negative_constant", "case": _case([-base] * 100)},
        {"name": "zero_post_warmup", "case": _case([base] * 20 + [0.0] * 80)},
        {"name": "negative_post_warmup", "case": _case([base] * 20 + [-base] * 80)},
    ]


def build_legal_input_cases() -> list[dict[str, Any]]:
    base = 0.003142
    values = [base] * 100
    Fraction3142 = Fraction(3142, 1_000_000)
    return [
        {"name": "object_float", "values": np.array(values, dtype=object)},
        {"name": "object_numpy_float", "values": np.array(values, dtype=np.float64).astype(object)},
        {"name": "object_fraction", "values": np.array([Fraction3142] * 100, dtype=object)},
        {"name": "fraction_list", "values": [Fraction3142] * 100},
        {"name": "fraction_tuple", "values": tuple([Fraction3142] * 100)},
    ]


def build_duplicate_key_cases() -> list[dict[str, Any]]:
    payload = X92.build_payload()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        clean_out = root / "clean.json"
        clean_md = root / "clean.md"
        X92.write_evidence(payload, clean_out, clean_md)
        clean_text = clean_out.read_text(encoding="utf-8")
        clean_md_text = clean_md.read_text(encoding="utf-8")
        mutations = [
            (
                "duplicate_top_level_schema",
                clean_text.replace(
                    '"schema":',
                    '"schema": "attacker-first",\n  "schema":',
                    1,
                ),
                "attacker-first",
                payload["schema"],
            ),
            (
                "duplicate_top_level_summary",
                clean_text.replace(
                    '"summary": {',
                    '"summary": {"n_baseline_cases": 999},\n  "summary": {',
                    1,
                ),
                {"n_baseline_cases": 999},
                payload["summary"],
            ),
            (
                "duplicate_nested_summary_counter",
                clean_text.replace(
                    '"n_x92_invalid_false_accepts": 0',
                    '"n_x92_invalid_false_accepts": 1,\n      "n_x92_invalid_false_accepts": 0',
                    1,
                ),
                1,
                0,
            ),
        ]
        rows: list[dict[str, Any]] = []
        for name, mutated, first_value, last_value in mutations:
            if mutated == clean_text:
                raise ArithmeticError(f"mutation did not change evidence: {name}")
            out = root / f"{name}.json"
            md = root / f"{name}.md"
            out.write_text(mutated, encoding="utf-8")
            md.write_text(clean_md_text, encoding="utf-8")
            x92_accepted = X92.check_evidence(out, md)
            try:
                load_json_strict(out)
                strict_rejected = False
                strict_error_type = None
            except Exception as exc:
                strict_rejected = True
                strict_error_type = type(exc).__name__
            rows.append(
                {
                    "name": name,
                    "first_key_value": first_value,
                    "last_key_value": last_value,
                    "x92_check_accepted": x92_accepted,
                    "x97_strict_loader_rejected": strict_rejected,
                    "x97_strict_loader_error_type": strict_error_type,
                }
            )
        return rows


def build_invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in X92.X86.build_invalid_calls():
        rows.append(
            {
                "name": case["name"],
                "case": {"values": case["values"], "kwargs": case["kwargs"]},
                "origin": "x86_invalid_suite",
            }
        )
    base = 0.003142
    additions = [
        ("zero_constant", _case([0.0] * 100)),
        ("negative_constant", _case([-base] * 100)),
        ("zero_post_warmup", _case([base] * 20 + [0.0] * 80)),
        ("negative_post_warmup", _case([base] * 20 + [-base] * 80)),
        ("object_boolean", _case(np.array([True] * 100, dtype=object))),
        ("object_complex", _case(np.array([complex(base, 1.0)] * 100, dtype=object))),
        ("object_nan", _case(np.array([base] * 99 + [math.nan], dtype=object))),
        ("object_infinity", _case(np.array([base] * 99 + [math.inf], dtype=object))),
        ("fraction_overflow", _case([10**400] * 100)),
        ("two_dimensional_object", _case(np.array([[base, base]], dtype=object), total_steps=2, warmup_steps=0, flow_through_steps=1.0)),
        ("masked_object", _case(np.ma.array(np.array([base] * 100, dtype=object), mask=[False] * 99 + [True]))),
        ("string_values", _case([str(base)] * 100)),
        ("complex_values", _case([complex(base, 0.0)] * 100)),
        ("positive_infinity", _case([base] * 99 + [math.inf])),
        ("negative_infinity", _case([base] * 99 + [-math.inf])),
    ]
    for name, case in additions:
        rows.append({"name": name, "case": case, "origin": "x97_additional"})
    return rows


def audit_invalid_calls() -> list[dict[str, Any]]:
    rows = []
    for item in build_invalid_cases():
        result = _run_callable(assess_stationarity_x97, item["case"])
        rejected = not result["accepted"]
        rows.append(
            {
                "name": item["name"],
                "origin": item["origin"],
                "x97_accepted": result["accepted"],
                "x97_rejected": rejected,
                "x97_error_type": result["error_type"],
                "x97_crashed": result["error_type"] not in (None, "StationarityContractError"),
            }
        )
    return rows


def audit_nonpositive_cases() -> list[dict[str, Any]]:
    rows = []
    for item in build_nonpositive_cases():
        case = item["case"]
        x92 = _run_callable(X92.assess_stationarity_x92, case)
        x97 = _run_callable(assess_stationarity_x97, case)
        rows.append(
            {
                "name": item["name"],
                "values": item["case"]["values"],
                "x92": x92,
                "x97": x97,
                "x92_false_pass": bool(
                    x92["accepted"] and x92["result"]["stationary"] is True
                ),
                "x97_rejected": not x97["accepted"],
            }
        )
    return rows


def audit_legal_input_cases() -> list[dict[str, Any]]:
    control_case = _case([0.003142] * 100)
    control_x92 = _run_callable(X92.assess_stationarity_x92, control_case)
    control_x97 = _run_callable(assess_stationarity_x97, control_case)
    if not control_x92["accepted"] or not control_x97["accepted"]:
        raise ArithmeticError("positive float control failed")
    rows = []
    for item in build_legal_input_cases():
        case = _case(item["values"])
        x92 = _run_callable(X92.assess_stationarity_x92, case)
        x97 = _run_callable(assess_stationarity_x97, case)
        rows.append(
            {
                "name": item["name"],
                "x92": x92,
                "x97": x97,
                "float_control_stationary": control_x97["result"]["stationary"],
                "x92_false_rejection": not x92["accepted"],
                "x97_matches_control": bool(
                    x97["accepted"]
                    and x97["result"]["stationary"] == control_x97["result"]["stationary"]
                ),
            }
        )
    return rows


def audit_baseline_cases() -> list[dict[str, Any]]:
    rows = []
    for case in X92.X86.X59.build_cases():
        normalized_case = _case(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
        )
        x92 = _run_callable(X92.assess_stationarity_x92, normalized_case)
        x97 = _run_callable(assess_stationarity_x97, normalized_case)
        if not x92["accepted"] or not x97["accepted"]:
            raise ArithmeticError(f"baseline case failed to execute: {case['name']}")
        expected = bool(case["expected_stationary"])
        rows.append(
            {
                "name": case["name"],
                "expected_stationary": expected,
                "x92_stationary": x92["result"]["stationary"],
                "x97_stationary": x97["result"]["stationary"],
                "x92_matches_expected": x92["result"]["stationary"] == expected,
                "x97_matches_expected": x97["result"]["stationary"] == expected,
                "classification_agrees": x92["result"]["stationary"]
                == x97["result"]["stationary"],
            }
        )
    return rows


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _archived_cases() -> list[dict[str, Any]]:
    x46 = load_json_strict(X46_EVIDENCE)
    rows = []
    for path in sorted(SOLVER_RUNS_DIR.glob("*.json")):
        blob = load_json_strict(path)
        meta = blob.get("benchmark_meta", {})
        config = blob.get("configuration", {})
        run_id = str(meta.get("run_id", path.stem))
        series = blob.get("ct_time_series", [])
        total_steps = int(meta.get("total_steps", meta.get("steps", len(series))))
        if total_steps != len(series):
            raise ValueError(f"{run_id}: total_steps does not match series length")
        warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        nx = float(meta["grid_shape"][0])
        lattice_speed = float(config["lattice_speed"])
        if lattice_speed <= 0.0:
            raise ValueError(f"{run_id}: lattice_speed must be positive")
        values = [float(row["ct_cv"]) for row in series]
        rows.append(
            {
                "run_id": run_id,
                "source_path": _relative(path),
                "source_sha256": _sha256_file(path),
                "series_sha256": hashlib.sha256(_canonical(values).encode("utf-8")).hexdigest(),
                "case": _case(
                    values,
                    total_steps=total_steps,
                    warmup_steps=warmup_steps,
                    flow_through_steps=nx / lattice_speed,
                ),
                "x46_classification": bool(x46["runs"][run_id]["stationary"]),
            }
        )
    if not rows:
        raise FileNotFoundError("no archived solver runs found")
    return rows


def audit_archived_cases() -> dict[str, Any]:
    runs = {}
    for item in _archived_cases():
        x92 = _run_callable(X92.assess_stationarity_x92, item["case"])
        x97 = _run_callable(assess_stationarity_x97, item["case"])
        if not x92["accepted"]:
            raise ArithmeticError(f"archived X92 case failed to execute: {item['run_id']}")
        x97_rejected = not x97["accepted"]
        x97_stationary = None if x97_rejected else x97["result"]["stationary"]
        x97_effective_stationary = False if x97_rejected else bool(x97_stationary)
        runs[item["run_id"]] = {
            "source_path": item["source_path"],
            "source_sha256": item["source_sha256"],
            "series_sha256": item["series_sha256"],
            "x46_classification": item["x46_classification"],
            "x92_stationary": x92["result"]["stationary"],
            "x97_accepted": x97["accepted"],
            "x97_rejected": x97_rejected,
            "x97_error_type": x97["error_type"],
            "x97_stationary": x97_stationary,
            "x97_effective_stationary": x97_effective_stationary,
            "x92_x97_classification_agrees": x92["result"]["stationary"]
            == x97_effective_stationary,
            "x97_x46_classification_agrees": x97_effective_stationary
            == item["x46_classification"],
        }
    return {
        "n_runs": len(runs),
        "n_x92_x97_classification_agreements": sum(
            row["x92_x97_classification_agrees"] for row in runs.values()
        ),
        "n_x97_x46_classification_agreements": sum(
            row["x97_x46_classification_agrees"] for row in runs.values()
        ),
        "n_x97_rejections": sum(row["x97_rejected"] for row in runs.values()),
        "runs": runs,
    }


def _reviewed_commit() -> str:
    try:
        return subprocess.run(
            [
                "git",
                "log",
                "-1",
                "--format=%H",
                "--",
                "tools/suboff_accuracy/x92_stationarity_contract_audit.py",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return "unavailable"


def build_payload() -> dict[str, Any]:
    nonpositive = audit_nonpositive_cases()
    legal_inputs = audit_legal_input_cases()
    duplicate_keys = build_duplicate_key_cases()
    invalid = audit_invalid_calls()
    baseline = audit_baseline_cases()
    archived = audit_archived_cases()
    n_nonpositive_false_passes = sum(row["x92_false_pass"] for row in nonpositive)
    n_nonpositive_x97_rejections = sum(row["x97_rejected"] for row in nonpositive)
    n_legal_false_rejections = sum(row["x92_false_rejection"] for row in legal_inputs)
    n_legal_x97_matches = sum(row["x97_matches_control"] for row in legal_inputs)
    n_duplicate_x92_accepts = sum(row["x92_check_accepted"] for row in duplicate_keys)
    n_duplicate_strict_rejections = sum(
        row["x97_strict_loader_rejected"] for row in duplicate_keys
    )
    n_invalid_rejections = sum(row["x97_rejected"] for row in invalid)
    n_invalid_crashes = sum(row["x97_crashed"] for row in invalid)
    n_baseline_agreements = sum(row["classification_agrees"] for row in baseline)
    n_baseline_expected = sum(row["x97_matches_expected"] for row in baseline)
    acceptance = {
        "three_defect_classes_reproduced": all(
            count > 0
            for count in (
                n_nonpositive_false_passes,
                n_legal_false_rejections,
                n_duplicate_x92_accepts,
            )
        ),
        "nonpositive_false_passes_at_least_2": n_nonpositive_false_passes >= 2,
        "legal_false_rejections_at_least_4": n_legal_false_rejections >= 4,
        "duplicate_key_false_passes_at_least_2": n_duplicate_x92_accepts >= 2,
        "strict_rejects_all_nonpositive": n_nonpositive_x97_rejections == len(nonpositive),
        "strict_matches_all_legal_controls": n_legal_x97_matches == len(legal_inputs),
        "strict_rejects_all_duplicate_keys": n_duplicate_strict_rejections == len(duplicate_keys),
        "invalid_calls_at_least_20": len(invalid) >= 20,
        "invalid_calls_all_rejected": n_invalid_rejections == len(invalid),
        "invalid_calls_zero_crashes": n_invalid_crashes == 0,
        "baseline_13_preserved": len(baseline) == 13
        and n_baseline_agreements == len(baseline)
        and n_baseline_expected == len(baseline),
        "archived_4_preserved": archived["n_runs"] == 4
        and archived["n_x92_x97_classification_agreements"] == archived["n_runs"]
        and archived["n_x97_x46_classification_agreements"] == archived["n_runs"],
    }
    findings = [
        {
            "id": "X97-F1",
            "severity": "high",
            "likelihood": "high when zero or negative force signals reach the gate",
            "affected_scope": "any C_T series accepted by X92 without a positivity check",
            "title": "X92 reports non-positive C_T series as stationary",
            "evidence": (
                f"X92 returned stationary=true for {n_nonpositive_false_passes}/"
                f"{len(nonpositive)} predeclared zero/negative cases; X97 rejected "
                f"{n_nonpositive_x97_rejections}/{len(nonpositive)}."
            ),
            "remediation": "Require every finite C_T sample to be strictly positive before statistical assessment.",
        },
        {
            "id": "X97-F2",
            "severity": "medium",
            "likelihood": "medium for object-array or exact-rational ingestion paths",
            "affected_scope": "legal real sequences whose container dtype is object or whose elements are Fraction",
            "title": "X92 falsely rejects valid real object and Fraction inputs",
            "evidence": (
                f"X92 rejected {n_legal_false_rejections}/{len(legal_inputs)} legal real "
                f"inputs that match the positive float control; X97 accepted and matched "
                f"{n_legal_x97_matches}/{len(legal_inputs)}."
            ),
            "remediation": "Validate original element types, then normalize accepted real values to float64 before dtype-specific checks.",
        },
        {
            "id": "X97-F3",
            "severity": "medium",
            "likelihood": "medium when evidence is parsed by duplicate-key-permitting consumers",
            "affected_scope": "X92 JSON evidence integrity and downstream first-key/last-key semantics",
            "title": "X92 evidence check accepts duplicate JSON keys",
            "evidence": (
                f"X92 check_evidence accepted {n_duplicate_x92_accepts}/"
                f"{len(duplicate_keys)} duplicate-key mutations; the strict loader rejected "
                f"{n_duplicate_strict_rejections}/{len(duplicate_keys)}."
            ),
            "remediation": "Use an object_pairs_hook that rejects duplicate keys and reject non-finite JSON constants.",
        },
    ]
    return {
        "schema": "suboff-accuracy/x97/stationarity-contract-audit/v1",
        "run_id": RUN_ID,
        "reviewed_commit": _reviewed_commit(),
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "nonpositive_cases": len(nonpositive),
            "legal_input_cases": len(legal_inputs),
            "duplicate_key_cases": len(duplicate_keys),
            "invalid_calls": len(invalid),
            "baseline_cases": len(baseline),
            "archived_runs": archived["n_runs"],
            "x97_source_sha256": _sha256_file(Path(__file__)),
            "x92_source_sha256": _sha256_file(X92_PATH),
            "x86_source_sha256": _sha256_file(X92.X86_PATH),
            "x92_evidence_sha256": _sha256_file(X92_EVIDENCE),
            "x92_prereg_sha256": _sha256_file(X92_PREREG),
            "x97_prereg_sha256": _sha256_file(X97_PREREG),
        },
        "summary": {
            "n_defect_classes_reproduced": sum(
                count > 0
                for count in (
                    n_nonpositive_false_passes,
                    n_legal_false_rejections,
                    n_duplicate_x92_accepts,
                )
            ),
            "n_nonpositive_cases": len(nonpositive),
            "n_nonpositive_x92_false_passes": n_nonpositive_false_passes,
            "n_nonpositive_x97_rejections": n_nonpositive_x97_rejections,
            "n_legal_input_cases": len(legal_inputs),
            "n_legal_x92_false_rejections": n_legal_false_rejections,
            "n_legal_x97_control_matches": n_legal_x97_matches,
            "n_duplicate_key_cases": len(duplicate_keys),
            "n_duplicate_key_x92_false_passes": n_duplicate_x92_accepts,
            "n_duplicate_key_strict_rejections": n_duplicate_strict_rejections,
            "n_invalid_calls": len(invalid),
            "n_invalid_x97_rejections": n_invalid_rejections,
            "n_invalid_x97_crashes": n_invalid_crashes,
            "n_baseline_cases": len(baseline),
            "n_baseline_classification_agreements": n_baseline_agreements,
            "n_baseline_expected_matches": n_baseline_expected,
            "n_archived_runs": archived["n_runs"],
            "n_archived_classification_agreements": archived[
                "n_x92_x97_classification_agreements"
            ],
            "n_archived_x46_agreements": archived["n_x97_x46_classification_agreements"],
            "n_archived_x97_rejections": archived["n_x97_rejections"],
        },
        "acceptance": acceptance,
        "all_acceptance_pass": all(acceptance.values()),
        "findings": findings,
        "nonpositive_cases": nonpositive,
        "legal_input_cases": legal_inputs,
        "duplicate_key_cases": duplicate_keys,
        "invalid_calls": invalid,
        "baseline_cases": baseline,
        "archived": archived,
        "disposition": "request_changes_to_x92_before_production_use; x97_pending_independent_review",
        "limitations": [
            "No flow-solver step, physical C_T accuracy, grid-convergence, or experimental comparison is claimed.",
            "The positivity requirement is a physical-domain contract for total drag coefficient evidence; the frozen statistical protocol does not itself state the sign check.",
            "X97 reuses X92 for unchanged block-count, split-half, confidence-interval, and full-window-trend logic; the audit isolates the three new contract defects.",
            "A numeric ndarray already coerced by its caller cannot reveal whether a boolean was present before coercion; X97 closes the original-sequence and object-array paths.",
            "All four archived series contain non-positive samples and are rejected by X97; their 4/4 agreement is fail-closed eligibility (effective stationary=false), not a claim that invalid physical evidence was statistically reproduced.",
            "Same-agent implementation and execution; independent review remains pending.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X97 - adversarial audit of the X92 stationarity contract",
        "",
        "## Scope and method",
        "",
        f"Reviewed commit: `{payload['reviewed_commit']}`. Run id: `{payload['run_id']}`.",
        "",
        "X97 independently exercises X92 through three predeclared failure modes: non-positive C_T evidence, legal real object/Fraction inputs, and duplicate-key JSON evidence. It supplies a read-only strict reference gate that requires finite strictly positive real samples, normalizes accepted real inputs to float64, and loads evidence with duplicate-key and non-finite-constant rejection. No solver step or remote compute is used.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} - {finding['severity']}: {finding['title']}",
                "",
                f"Likelihood: {finding['likelihood']}. Affected scope: {finding['affected_scope']}.",
                "",
                finding["evidence"],
                "",
                f"Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Non-positive C_T counterexamples",
            "",
            "| case | X92 | X97 | X92 false pass | X97 rejected |",
            "|---|---|---|---:|---:|",
        ]
    )
    for row in payload["nonpositive_cases"]:
        x92 = row["x92"]["result"]["stationarity_verdict"] if row["x92"]["accepted"] else f"rejected:{row['x92']['error_type']}"
        x97 = row["x97"]["result"]["stationarity_verdict"] if row["x97"]["accepted"] else f"rejected:{row['x97']['error_type']}"
        lines.append(f"| {row['name']} | {x92} | {x97} | {row['x92_false_pass']} | {row['x97_rejected']} |")
    lines.extend(
        [
            "",
            "## Legal real-input compatibility",
            "",
            "| input | X92 | X97 | float-control match |",
            "|---|---|---|---:|",
        ]
    )
    for row in payload["legal_input_cases"]:
        x92 = row["x92"]["result"]["stationarity_verdict"] if row["x92"]["accepted"] else f"rejected:{row['x92']['error_type']}"
        x97 = row["x97"]["result"]["stationarity_verdict"] if row["x97"]["accepted"] else f"rejected:{row['x97']['error_type']}"
        lines.append(f"| {row['name']} | {x92} | {x97} | {row['x97_matches_control']} |")
    lines.extend(
        [
            "",
            "## Duplicate-key evidence mutations",
            "",
            "| mutation | first-key value | X92 check | strict loader rejected |",
            "|---|---|---:|---:|",
        ]
    )
    for row in payload["duplicate_key_cases"]:
        lines.append(f"| {row['name']} | `{row['first_key_value']}` | {row['x92_check_accepted']} | {row['x97_strict_loader_rejected']} |")
    lines.extend(
        [
            "",
            "## Regression and fail-closed checks",
            "",
            f"- X97 invalid-call rejections: **{summary['n_invalid_x97_rejections']}/{summary['n_invalid_calls']}**; crashes: **{summary['n_invalid_x97_crashes']}**.",
            f"- X92/X97 baseline classification agreements: **{summary['n_baseline_classification_agreements']}/{summary['n_baseline_cases']}**; expected matches: **{summary['n_baseline_expected_matches']}/{summary['n_baseline_cases']}**.",
            f"- X92/X97 archived effective-classification agreements: **{summary['n_archived_classification_agreements']}/{summary['n_archived_runs']}**; X97/X46 agreements: **{summary['n_archived_x46_agreements']}/{summary['n_archived_runs']}**; X97 physical-input rejections: **{summary['n_archived_x97_rejections']}/{summary['n_archived_runs']}**.",
            f"- All predeclared acceptance gates pass: **{payload['all_acceptance_pass']}**.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x97_stationarity_contract_audit.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x97_test_stationarity_contract_audit.py",
            "```",
            "",
            "## Interpretation and limits",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.extend(["", f"Disposition: **{payload['disposition']}**.", ""])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path, md_out: Path) -> bool:
    try:
        saved = load_json_strict(out)
        fresh = build_payload()
        return bool(
            _canonical(saved) == _canonical(fresh)
            and md_out.read_text(encoding="utf-8") == render_markdown(fresh)
            and fresh["all_acceptance_pass"]
        )
    except Exception:
        return False


def selftest() -> bool:
    payload = build_payload()
    ok = bool(payload["all_acceptance_pass"])
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return ok


def main(argv: SequenceABC[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    if args.check:
        ok = check_evidence(args.out, args.md_out)
        print("CHECK PASS" if ok else "CHECK FAIL")
        return 0 if ok else 1
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(f"WROTE {args.out}")
    print(f"WROTE {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
