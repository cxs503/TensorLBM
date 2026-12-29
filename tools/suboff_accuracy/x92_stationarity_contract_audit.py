#!/usr/bin/env python3
"""X92 - adversarial audit of the X86 stationarity contract.

X92 isolates two failure modes in the X86 strict gate:

* NumPy can promote a mixed boolean/real sequence to a real dtype before
  X86 inspects the dtype, so a boolean sample can bypass the type contract.
* X86 fits the second half of the sampling window but multiplies the slope
  by the half-window length.  Protocol section 4 calls for the slope times
  the sampling-window length.

The corrected reference path in this module rejects booleans in the original
sequence and recomputes the trend with the full post-warm-up window length.
X86 is executed unchanged as the audit target.  No solver step or remote job
is used.

Usage:
    PYTHONPATH=. python3 tools/suboff_accuracy/x92_stationarity_contract_audit.py
    PYTHONPATH=. python3 tools/suboff_accuracy/x92_stationarity_contract_audit.py --check
    PYTHONPATH=. python3 tools/suboff_accuracy/x92_stationarity_contract_audit.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import numbers
from collections.abc import Sequence as SequenceABC
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
X86_PATH = Path(__file__).with_name("x86_stationarity_contract.py")
X46_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X46_bench_stationarity.json"
X92_PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X92_prereg.json"
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X92_stationarity_contract_audit.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X92_stationarity_contract_audit.md"


def _load_x86() -> Any:
    spec = importlib.util.spec_from_file_location("_x92_x86_audit_target", X86_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the X86 audit target")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X86 = _load_x86()


class StationarityContractError(ValueError):
    """Raised when an input cannot be interpreted under the frozen protocol."""


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1.0e-30 else 1.0e-30


def _full_window_trend_pct(values: Sequence[float]) -> float:
    """Second-half fitted slope times the full sampling-window length."""
    n = len(values)
    if n < 2:
        return math.inf
    half = values[n // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x_mean = (m - 1) / 2.0
    denominator = math.fsum((index - x_mean) ** 2 for index in range(m))
    if denominator <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = math.fsum(
        (index - x_mean) * (value - y_mean) for index, value in enumerate(half)
    ) / denominator
    return abs(slope) * n / _scale(values) * 100.0


def _validate_original_values(values: Any) -> Any:
    """Reject non-real samples before NumPy can promote mixed sequences."""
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
            for value in values.tolist():
                if not _is_real(value):
                    raise StationarityContractError(
                        "values must contain only real numbers, not booleans or strings"
                    )
            return values
        if values.dtype.kind not in "iuf":
            raise StationarityContractError(
                "values must contain real numbers, not booleans or strings"
            )
        return values
    if isinstance(values, np.generic) or not isinstance(values, SequenceABC):
        raise StationarityContractError("values must be a one-dimensional sequence")
    materialized = list(values)
    for value in materialized:
        if not _is_real(value):
            raise StationarityContractError(
                "values must contain only real numbers, not booleans or strings"
            )
    return materialized


def assess_stationarity_x92(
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
    """Assess stationarity with original-type and full-window-trend checks."""
    normalized = _validate_original_values(values)
    result = X86.assess_stationarity_strict(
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
    post = [float(value) for value in np.asarray(normalized)[int(warmup_steps) :]]
    full_trend = _full_window_trend_pct(post)
    half_trend = float(result["trend_pct"])
    trend_ok = full_trend <= float(trend_threshold_pct)
    stationary = bool(result["stationary"] and trend_ok)
    reasons = list(result["reasons"])
    if not trend_ok and "split_or_trend_exceeds_threshold" not in reasons:
        reasons.append("split_or_trend_exceeds_threshold")
    result.update(
        {
            "stationary": stationary,
            "stationarity_verdict": "stationary" if stationary else "not_stationary",
            "protocol_contract": "suboff-stationarity/frozen-v1+x92-full-window-trend",
            "trend_pct": full_trend,
            "trend_pct_x86_half_window": half_trend,
            "trend_window_steps": len(post),
            "trend_fit_steps": len(post) - len(post) // 2,
            "item2_split_half_le_2pct_and_trend_le_1pct": bool(
                result["item2_split_half_le_2pct_and_trend_le_1pct"] and trend_ok
            ),
            "reasons": reasons,
        }
    )
    return result


def build_counterexamples() -> list[dict[str, Any]]:
    base = 0.003142
    ramp = [base] * 8 + [base + base * 0.001 * (index - 3.5) for index in range(8)]
    ramp_control = [base] * 8 + [
        base + base * 0.0005 * (index - 3.5) for index in range(8)
    ]
    return [
        {
            "finding_id": "X92-F1",
            "defect_class": "mixed_boolean_type_promotion",
            "name": "mixed_bool_float_warmup",
            "values": [True] + [base] * 23,
            "total_steps": 24,
            "warmup_steps": 8,
            "flow_through_steps": 2.0,
            "expected_x86": "accepted_stationary",
            "expected_x92": "rejected",
        },
        {
            "finding_id": "X92-F1",
            "defect_class": "mixed_boolean_type_promotion",
            "name": "mixed_numpy_bool_float_warmup",
            "values": [np.bool_(True)] + [base] * 23,
            "total_steps": 24,
            "warmup_steps": 8,
            "flow_through_steps": 2.0,
            "expected_x86": "accepted_stationary",
            "expected_x92": "rejected",
        },
        {
            "finding_id": "X92-F1",
            "defect_class": "mixed_boolean_type_promotion",
            "name": "mixed_bool_float_post_warmup",
            "values": [base] * 8 + [True] + [base] * 15,
            "total_steps": 24,
            "warmup_steps": 8,
            "flow_through_steps": 2.0,
            "expected_x86": "accepted",
            "expected_x92": "rejected",
        },
        {
            "finding_id": "X92-F2",
            "defect_class": "full_window_trend_length",
            "name": "full_window_trend_false_positive",
            "values": [base] * 8 + ramp,
            "total_steps": 24,
            "warmup_steps": 8,
            "flow_through_steps": 2.0,
            "expected_x86": "stationary",
            "expected_x92": "not_stationary",
        },
        {
            "finding_id": "X92-C1",
            "defect_class": "positive_control",
            "name": "full_window_trend_positive_control",
            "values": [base] * 8 + ramp_control,
            "total_steps": 24,
            "warmup_steps": 8,
            "flow_through_steps": 2.0,
            "expected_x86": "stationary",
            "expected_x92": "stationary",
        },
    ]


def _run_x86(case: dict[str, Any]) -> dict[str, Any]:
    try:
        result = X86.assess_stationarity_strict(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
        )
        return {"accepted": True, "result": result, "error_type": None}
    except Exception as exc:
        return {"accepted": False, "result": None, "error_type": type(exc).__name__}


def _run_x92(case: dict[str, Any]) -> dict[str, Any]:
    try:
        result = assess_stationarity_x92(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
        )
        return {"accepted": True, "result": result, "error_type": None}
    except Exception as exc:
        return {"accepted": False, "result": None, "error_type": type(exc).__name__}


def _json_safe(values: Any) -> list[Any]:
    return [value.item() if isinstance(value, np.generic) else value for value in values]


def audit_counterexamples() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in build_counterexamples():
        target = _run_x86(case)
        corrected = _run_x92(case)
        expected_x86 = case["expected_x86"]
        if expected_x86 == "rejected":
            x86_matches = not target["accepted"]
        elif expected_x86 == "accepted":
            x86_matches = target["accepted"]
        elif expected_x86 == "accepted_stationary":
            x86_matches = bool(
                target["accepted"] and target["result"]["stationary"] is True
            )
        else:
            x86_matches = bool(
                target["accepted"]
                and target["result"]["stationary"] == (expected_x86 == "stationary")
            )
        expected_x92 = case["expected_x92"]
        if expected_x92 == "rejected":
            x92_holds = not corrected["accepted"]
        else:
            x92_holds = bool(
                corrected["accepted"]
                and corrected["result"]["stationary"] == (expected_x92 == "stationary")
            )
        rows.append(
            {
                "finding_id": case["finding_id"],
                "defect_class": case["defect_class"],
                "name": case["name"],
                "values": _json_safe(case["values"]),
                "total_steps": case["total_steps"],
                "warmup_steps": case["warmup_steps"],
                "flow_through_steps": case["flow_through_steps"],
                "expected_x86": expected_x86,
                "expected_x92": expected_x92,
                "x86": target,
                "x92": corrected,
                "x86_matches_expected": x86_matches,
                "x92_contract_holds": x92_holds,
            }
        )
    return rows


def audit_baseline_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in X86.X59.build_cases():
        target = _run_x86(case)
        corrected = _run_x92(case)
        if not target["accepted"] or not corrected["accepted"]:
            raise ArithmeticError(f"baseline case failed to execute: {case['name']}")
        expected = bool(case["expected_stationary"])
        rows.append(
            {
                "name": case["name"],
                "expected_stationary": expected,
                "x86_stationary": target["result"]["stationary"],
                "x92_stationary": corrected["result"]["stationary"],
                "x86_matches_expected": target["result"]["stationary"] == expected,
                "x92_matches_expected": corrected["result"]["stationary"] == expected,
                "classification_agrees": target["result"]["stationary"]
                == corrected["result"]["stationary"],
                "x86_trend_pct": target["result"]["trend_pct"],
                "x92_trend_pct": corrected["result"]["trend_pct"],
                "x86_ci95_pct": target["result"]["ci95_pct_ftt_blocks"],
                "x92_ci95_pct": corrected["result"]["ci95_pct_ftt_blocks"],
            }
        )
    return rows


def audit_invalid_calls() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in X86.build_invalid_calls():
        try:
            assess_stationarity_x92(
                case["values"],
                total_steps=case["kwargs"]["total_steps"],
                warmup_steps=case["kwargs"]["warmup_steps"],
                flow_through_steps=case["kwargs"]["flow_through_steps"],
                **{
                    key: value
                    for key, value in case["kwargs"].items()
                    if key not in {"total_steps", "warmup_steps", "flow_through_steps"}
                },
            )
            accepted = True
            error_type = None
        except Exception as exc:
            accepted = False
            error_type = type(exc).__name__
        rows.append(
            {
                "name": case["name"],
                "x92_accepted": accepted,
                "x92_error_type": error_type,
                "x92_rejected": not accepted,
            }
        )
    return rows


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def audit_archived() -> dict[str, Any]:
    x46 = json.loads(X46_EVIDENCE.read_text(encoding="utf-8"))
    paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not paths:
        raise FileNotFoundError("no archived solver runs found")
    runs: dict[str, Any] = {}
    for path in paths:
        blob = json.loads(path.read_text(encoding="utf-8"))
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
        flow_through_steps = nx / lattice_speed
        values = [float(row["ct_cv"]) for row in series]
        case = {
            "values": values,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "flow_through_steps": flow_through_steps,
        }
        target = _run_x86(case)
        corrected = _run_x92(case)
        if not target["accepted"] or not corrected["accepted"]:
            raise ArithmeticError(f"archived case failed to execute: {run_id}")
        reference = bool(x46["runs"][run_id]["stationary"])
        runs[run_id] = {
            "source_path": _relative(path),
            "source_sha256": _sha256_file(path),
            "series_sha256": hashlib.sha256(_canonical(values).encode("utf-8")).hexdigest(),
            "flow_through_steps": flow_through_steps,
            "x46_classification": reference,
            "x86": target["result"],
            "x92": corrected["result"],
            "x86_x92_classification_agrees": target["result"]["stationary"]
            == corrected["result"]["stationary"],
            "x92_x46_classification_agrees": corrected["result"]["stationary"] == reference,
        }
    return {
        "n_runs": len(runs),
        "n_stationary": sum(row["x92"]["stationary"] for row in runs.values()),
        "n_not_stationary": sum(not row["x92"]["stationary"] for row in runs.values()),
        "n_x86_x92_classification_agreements": sum(
            row["x86_x92_classification_agrees"] for row in runs.values()
        ),
        "n_x92_x46_classification_agreements": sum(
            row["x92_x46_classification_agrees"] for row in runs.values()
        ),
        "runs": runs,
    }


def build_payload() -> dict[str, Any]:
    baseline = audit_baseline_cases()
    counterexamples = audit_counterexamples()
    invalid = audit_invalid_calls()
    archived = audit_archived()
    defect_classes = sorted(
        {
            row["defect_class"]
            for row in counterexamples
            if row["finding_id"].startswith("X92-F") and row["x86_matches_expected"]
        }
    )
    return {
        "schema": "suboff-accuracy/x92/stationarity-contract-audit/v1",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "baseline_cases": len(baseline),
            "counterexamples": len(counterexamples),
            "invalid_calls": len(invalid),
            "archived_runs": archived["n_runs"],
            "x92_source_sha256": _sha256_file(Path(__file__)),
            "x86_source_sha256": _sha256_file(X86_PATH),
            "x59_source_sha256": _sha256_file(X86.X59_PATH),
            "x46_evidence_sha256": _sha256_file(X46_EVIDENCE),
            "prereg_sha256": _sha256_file(X92_PREREG),
        },
        "summary": {
            "n_baseline_cases": len(baseline),
            "n_x86_baseline_matches": sum(row["x86_matches_expected"] for row in baseline),
            "n_x92_baseline_matches": sum(row["x92_matches_expected"] for row in baseline),
            "n_baseline_classification_agreements": sum(
                row["classification_agrees"] for row in baseline
            ),
            "n_counterexamples": len(counterexamples),
            "n_x86_expected_reproductions": sum(
                row["x86_matches_expected"] for row in counterexamples
            ),
            "n_x92_contract_holds": sum(row["x92_contract_holds"] for row in counterexamples),
            "n_defect_classes_reproduced": len(defect_classes),
            "defect_classes_reproduced": defect_classes,
            "n_invalid_calls": len(invalid),
            "n_x92_invalid_rejections": sum(row["x92_rejected"] for row in invalid),
            "n_x92_invalid_false_accepts": sum(not row["x92_rejected"] for row in invalid),
            "n_archived_runs": archived["n_runs"],
            "n_archived_x86_x92_agreements": archived["n_x86_x92_classification_agreements"],
            "n_archived_x92_x46_agreements": archived["n_x92_x46_classification_agreements"],
        },
        "baseline_cases": baseline,
        "counterexamples": counterexamples,
        "invalid_calls": invalid,
        "archived": archived,
        "findings": [
            {
                "id": "X92-F1",
                "severity": "high",
                "likelihood": "medium for mixed JSON/CSV/object ingestion",
                "affected_scope": "any caller passing a Python sequence with mixed boolean and real C_T samples",
                "title": "Mixed boolean samples bypass X86 dtype validation through NumPy promotion",
                "evidence": "A 24-sample series with True in the warm-up and 0.003142 elsewhere is accepted by X86 and reported stationary; X92 rejects it before NumPy conversion.",
                "remediation": "Inspect original sequence elements before np.asarray, or require a numeric ndarray created under an explicit validated ingestion path.",
            },
            {
                "id": "X92-F2",
                "severity": "high",
                "likelihood": "high for any nonzero second-half trend near the threshold",
                "affected_scope": "the protocol trend item and the protocol-named item2 boolean",
                "title": "X86 multiplies the second-half slope by the half-window length",
                "evidence": "The predeclared ramp has X86 trend_pct=0.8% and stationary=true; the same fitted slope times the full 16-step window is 1.6%, so X92 reports not_stationary.",
                "remediation": "Multiply the second-half fitted slope by len(post_warmup_window), and bind the output field name to that definition.",
            },
        ],
        "disposition": "request_changes_to_x86_before_production_use; x92_pending_independent_review",
        "limitations": [
            "No flow-solver step, physical C_T accuracy, grid-convergence, or experimental comparison is claimed.",
            "X92 reuses X86 for unchanged validation, block-count, split-half, and Student-t interval logic; the audit isolates the two new defects rather than reimplementing every protocol item.",
            "The full-window trend reading follows the frozen protocol wording; if the protocol owner intended the fitted half-window length, the wording and output contract should be clarified explicitly.",
            "A numeric ndarray already coerced by its caller cannot reveal whether a boolean was present before coercion; X92 closes the mixed Python-sequence path only.",
            "Same-agent implementation and execution; independent review remains pending.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X92 - adversarial audit of the X86 stationarity contract",
        "",
        "## Scope and method",
        "",
        "X92 executes X86 unchanged and compares it with a corrected reference path. The reference path inspects original sequence elements before NumPy dtype promotion and recomputes the second-half fitted slope times the full post-warm-up sampling-window length. The audit replays the 13 X59/X86 baseline cases, four archived benchmark series, five targeted counterexamples/controls, and the 18 X86 invalid calls. It runs no solver steps and requests no remote compute.",
        "",
        "## Baseline reproduction",
        "",
        f"- X86 expectation matches: **{summary['n_x86_baseline_matches']}/{summary['n_baseline_cases']}**.",
        f"- X92 expectation matches: **{summary['n_x92_baseline_matches']}/{summary['n_baseline_cases']}**.",
        f"- X86/X92 classification agreements: **{summary['n_baseline_classification_agreements']}/{summary['n_baseline_cases']}**.",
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
            "## Counterexample evidence",
            "",
            "| finding | case | X86 | X86 trend % | X92 | X92 trend % | contract holds |",
            "|---|---|---|---:|---|---:|---:|",
        ]
    )
    for row in payload["counterexamples"]:
        x86_result = (
            row["x86"]["result"]["stationarity_verdict"]
            if row["x86"]["accepted"]
            else f"rejected:{row['x86']['error_type']}"
        )
        x86_trend = row["x86"]["result"]["trend_pct"] if row["x86"]["accepted"] else "null"
        x92_result = (
            row["x92"]["result"]["stationarity_verdict"]
            if row["x92"]["accepted"]
            else f"rejected:{row['x92']['error_type']}"
        )
        x92_trend = row["x92"]["result"]["trend_pct"] if row["x92"]["accepted"] else "null"
        lines.append(
            f"| {row['finding_id']} | {row['name']} | {x86_result} | {x86_trend} | {x92_result} | {x92_trend} | {row['x92_contract_holds']} |"
        )
    lines.extend(
        [
            "",
            f"X86 expected reproductions: **{summary['n_x86_expected_reproductions']}/{summary['n_counterexamples']}** across **{summary['n_defect_classes_reproduced']}** defect classes.",
            f"X92 contract holds: **{summary['n_x92_contract_holds']}/{summary['n_counterexamples']}**.",
            f"X92 invalid-call rejections: **{summary['n_x92_invalid_rejections']}/{summary['n_invalid_calls']}**; false accepts: **{summary['n_x92_invalid_false_accepts']}**.",
            "",
            "## Archived benchmark cross-check",
            "",
            f"- X86/X92 classification agreements: **{summary['n_archived_x86_x92_agreements']}/{summary['n_archived_runs']}**.",
            f"- X92/X46 classification agreements: **{summary['n_archived_x92_x46_agreements']}/{summary['n_archived_runs']}**.",
            f"- X92 stationary: **{payload['archived']['n_stationary']}**; not stationary: **{payload['archived']['n_not_stationary']}**.",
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
        saved = json.loads(out.read_text(encoding="utf-8"))
        fresh = build_payload()
        if _canonical(saved) != _canonical(fresh):
            return False
        if md_out.read_text(encoding="utf-8") != render_markdown(fresh):
            return False
        summary = fresh["summary"]
        return (
            summary["n_x86_baseline_matches"] == summary["n_baseline_cases"]
            and summary["n_x92_baseline_matches"] == summary["n_baseline_cases"]
            and summary["n_baseline_classification_agreements"] == summary["n_baseline_cases"]
            and summary["n_x86_expected_reproductions"] == summary["n_counterexamples"]
            and summary["n_x92_contract_holds"] == summary["n_counterexamples"]
            and summary["n_defect_classes_reproduced"] >= 2
            and summary["n_x92_invalid_rejections"] == summary["n_invalid_calls"]
            and summary["n_x92_invalid_false_accepts"] == 0
            and summary["n_archived_x86_x92_agreements"] == summary["n_archived_runs"]
            and summary["n_archived_x92_x46_agreements"] == summary["n_archived_runs"]
        )
    except Exception:
        return False


def selftest() -> bool:
    payload = build_payload()
    summary = payload["summary"]
    ok = (
        summary["n_x86_baseline_matches"] == summary["n_baseline_cases"]
        and summary["n_x92_baseline_matches"] == summary["n_baseline_cases"]
        and summary["n_baseline_classification_agreements"] == summary["n_baseline_cases"]
        and summary["n_x86_expected_reproductions"] == summary["n_counterexamples"]
        and summary["n_x92_contract_holds"] == summary["n_counterexamples"]
        and summary["n_defect_classes_reproduced"] >= 2
        and summary["n_x92_invalid_rejections"] == summary["n_invalid_calls"]
        and summary["n_x92_invalid_false_accepts"] == 0
        and summary["n_archived_x86_x92_agreements"] == summary["n_archived_runs"]
        and summary["n_archived_x92_x46_agreements"] == summary["n_archived_runs"]
    )
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return ok


def main(argv: Sequence[str] | None = None) -> int:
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
