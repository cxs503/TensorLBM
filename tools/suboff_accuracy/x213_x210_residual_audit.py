#!/usr/bin/env python3
"""X213 residual adversarial audit of the X210 stationarity input gate.

The audit challenges X210's implicit float64 coercion with twelve
predeclared single-concept mutations and proposes a fail-closed wrapper that
binds numeric dtype, positive C_T values, mask semantics, flow-through timing,
and derived finite arithmetic before delegating to X210.

No solver steps, remote jobs, or physical resistance claims are made.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import numbers
import shutil
import sys
import tempfile
import warnings
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from tools.suboff_accuracy.x06_stationarity import check_stationarity as x06_check
from tools.suboff_accuracy.x201_x06_stationarity_fix import (
    check_stationarity_fixed as x201_check,
    synthetic_cases as x201_cases,
)
from tools.suboff_accuracy.x210_stationarity_input_audit import (
    _base_case as x210_base_case,
    check_stationarity_strict as x210_check,
)
from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity as x53_check

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X213_x210_residual_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X213_x210_residual_audit.md"
TARGET_COMMIT = "cef72cc386bc1776591226d97ddaa81d1729ceb2"
PREREG_CREATED_AT = "2026-12-30T16:59:03.762440+00:00"
X213_PATH = "tools/suboff_accuracy/x213_x210_residual_audit.py"
X210_PATH = "tools/suboff_accuracy/x210_stationarity_input_audit.py"

# The runtime gate is intentionally pinned to the exact implementations it
# audits.  A later lane must re-audit and re-pin after any dependency change.
DEPENDENCY_SHA256 = {
    X210_PATH: "3b19edf656c388386b1f2181736bd10445300884989f13389d24c0d62934b061",
    "tools/suboff_accuracy/x201_x06_stationarity_fix.py": "4832ff36de4d3ce351b32b42d6fbf02d92a57da6bfbb7c1ff45c7096beba6983",
    "tools/suboff_accuracy/x06_stationarity.py": "ff905f950256cf91712af4708441446190bcc8ada7524b29fff3147fdbd774eb",
    "tools/suboff_accuracy/x53_stationarity_audit.py": "14e47e063e0a31e26fda9f8fcd8f5e5cff53f9cc68d96f84fc1027e162af8e6f",
}

SOURCE_PATHS = (
    X213_PATH,
    "tools/suboff_accuracy/x213_test_x210_residual_audit.py",
    "docs/suboff_accuracy/X213_prereg.json",
    X210_PATH,
    "tools/suboff_accuracy/x210_test_stationarity_input_audit.py",
    "tools/suboff_accuracy/x201_x06_stationarity_fix.py",
    "tools/suboff_accuracy/x201_test_x06_stationarity_fix.py",
    "tools/suboff_accuracy/x06_stationarity.py",
    "tools/suboff_accuracy/x53_stationarity_audit.py",
    "docs/suboff_accuracy/X210_x201_stationarity_input_audit.json",
    "docs/suboff_accuracy/X210_x201_stationarity_input_audit.md",
)

LEGAL_STRICTER_CONTROLS = (
    {"min_blocks": 9},
    {"min_window_fraction": 0.30},
    {"ci_threshold_pct": 0.5},
    {"half_window_diff_threshold_pct": 1.0},
    {"trend_threshold_pct": 0.5},
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_manifest(repo: Path) -> dict[str, str]:
    return {relative: _sha256_file(repo / relative) for relative in SOURCE_PATHS}


def _verify_dependency_identity(repo: Path = REPO_ROOT) -> None:
    for relative, expected in DEPENDENCY_SHA256.items():
        actual = _sha256_file(repo / relative)
        if actual != expected:
            raise ValueError(f"dependency identity mismatch: {relative}")


def _real_positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, not bool")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _validated_series(ct_series: Any, total_steps: int) -> np.ndarray:
    if np.ma.isMaskedArray(ct_series):
        raise ValueError("ct_series must not be a masked array")
    raw = np.asarray(ct_series)
    if raw.dtype.kind != "f":
        raise ValueError("ct_series must have a real floating dtype")
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("ct_series must be one-dimensional")
    if len(values) != total_steps:
        raise ValueError("len(ct_series) must equal total_steps")
    if not np.all(np.isfinite(values)):
        raise ValueError("ct_series must contain only finite values")
    if not np.all(values > 0.0):
        raise ValueError("ct_series must contain only strictly positive C_T values")
    return values


def check_stationarity_strict_x213(
    ct_series: np.ndarray,
    total_steps: int,
    warmup_steps: int,
    flow_through_time: float,
    dt: float = 1.0,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Fail closed on X210 residual dtype, sign, mask, and timing gaps."""
    _verify_dependency_identity()
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer, not bool")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
        raise ValueError("warmup_steps must be an integer, not bool")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")

    ftt = _real_positive("flow_through_time", flow_through_time)
    step = _real_positive("dt", dt)
    steps_per_ftt = ftt / step
    if not math.isfinite(steps_per_ftt) or steps_per_ftt < 1.0:
        raise ValueError("flow_through_time/dt must be finite and at least one lattice step")
    if not math.isfinite(2.0 * ftt):
        raise ValueError("2*flow_through_time must be finite")
    derived_flow_through = total_steps * step / ftt
    if not math.isfinite(derived_flow_through):
        raise ValueError("derived flow-through must be finite")

    values = _validated_series(ct_series, total_steps)
    return x210_check(
        values,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        flow_through_time=ftt,
        dt=step,
        ci_threshold_pct=ci_threshold_pct,
        half_window_diff_threshold_pct=half_window_diff_threshold_pct,
        trend_threshold_pct=trend_threshold_pct,
        min_blocks=min_blocks,
        min_window_fraction=min_window_fraction,
    )


def _base_case() -> tuple[np.ndarray, dict[str, Any]]:
    total_steps = 3000
    base = 0.003142
    values = np.asarray(
        [
            base
            * (
                1.0
                + 0.0008 * math.sin(2.0 * math.pi * i / 17.0)
                + 0.0003 * math.cos(2.0 * math.pi * i / 31.0)
            )
            for i in range(total_steps)
        ],
        dtype=np.float64,
    )
    kwargs = {
        "total_steps": total_steps,
        "warmup_steps": 600,
        "flow_through_time": 100.0,
        "dt": 0.5,
    }
    return values, kwargs


def _mutations() -> list[dict[str, Any]]:
    values, kwargs = _base_case()
    n = len(values)
    return [
        {
            "name": "bool_series",
            "category": "non_floating_dtype",
            "values": np.ones(n, dtype=bool),
            "overrides": {},
        },
        {
            "name": "complex_series",
            "category": "non_real_dtype",
            "values": values.astype(np.complex128) + 1j * values * 0.001,
            "overrides": {},
        },
        {
            "name": "string_series",
            "category": "non_numeric_dtype",
            "values": np.asarray([format(value, ".17g") for value in values]),
            "overrides": {},
        },
        {
            "name": "zero_series",
            "category": "non_positive_ct",
            "values": np.zeros_like(values),
            "overrides": {},
        },
        {
            "name": "negative_series",
            "category": "non_positive_ct",
            "values": -values,
            "overrides": {},
        },
        {
            "name": "masked_series",
            "category": "masked_semantics",
            "values": np.ma.array(values, mask=np.arange(n) % 17 == 0),
            "overrides": {},
        },
        {
            "name": "object_series",
            "category": "non_numeric_dtype",
            "values": np.asarray([Decimal(str(value)) for value in values], dtype=object),
            "overrides": {},
        },
        {
            "name": "datetime_series",
            "category": "non_numeric_dtype",
            "values": np.full(n, np.datetime64("2026-01-01"), dtype="datetime64[D]"),
            "overrides": {},
        },
        {
            "name": "negative_zero_series",
            "category": "non_positive_ct",
            "values": np.full(n, -0.0, dtype=np.float64),
            "overrides": {},
        },
        {
            "name": "substep_ftt",
            "category": "timing_domain",
            "values": values,
            "overrides": {"flow_through_time": 0.1, "dt": 0.5},
        },
        {
            "name": "overflow_ftt",
            "category": "derived_overflow",
            "values": values,
            "overrides": {"flow_through_time": 1e-308, "dt": 1.0},
        },
        {
            "name": "overflow_dt",
            "category": "derived_overflow",
            "values": values,
            "overrides": {"flow_through_time": 1e306, "dt": 1e306},
        },
    ]


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0.0 else "-Infinity"
    return value


def _outcome(function: Any, values: np.ndarray, kwargs: dict[str, Any]) -> dict[str, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function(values, **kwargs)
        except Exception as exc:  # evidence records the exact public failure class
            return {
                "status": "raised",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "warnings": [
                    {"type": type(item.message).__name__, "message": str(item.message)}
                    for item in caught
                ],
            }
    return _jsonable(
        {
            "status": "returned",
            "stationary": bool(result["stationary"]),
            "n_blocks": int(result["n_blocks"]),
            "ci95_pct": result["ci95_pct"],
            "flow_through": result["flow_through"],
            "note": result["note"],
            "warnings": [
                {"type": type(item.message).__name__, "message": str(item.message)}
                for item in caught
            ],
        }
    )


def _kwargs_for(base_kwargs: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(base_kwargs)
    kwargs.update(overrides)
    return kwargs


def _canonical_regression() -> list[dict[str, Any]]:
    rows = []
    for case in x201_cases():
        values = np.asarray(case["values"], dtype=np.float64)
        kwargs = {
            "total_steps": case["total_steps"],
            "warmup_steps": case["warmup_steps"],
            "flow_through_time": case["flow_through_time"],
            "dt": case["dt"],
        }
        x210 = x210_check(values, **kwargs)
        x213 = check_stationarity_strict_x213(values, **kwargs)
        reference = x53_check(
            values,
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_time"] / case["dt"],
        )
        rows.append(
            {
                "name": case["name"],
                "expected_stationary": bool(case["expected_stationary"]),
                "x06_stationary": bool(x06_check(values, **kwargs)["stationary"]),
                "x210_stationary": bool(x210["stationary"]),
                "x213_stationary": bool(x213["stationary"]),
                "x53_stationary": bool(reference["stationary"]),
                "x213_ci95_pct": x213["ci95_pct"],
                "x213_n_blocks": x213["n_blocks"],
            }
        )
    return rows


def _legal_controls() -> list[dict[str, Any]]:
    values, base_kwargs = x210_base_case()
    rows = []
    for overrides in LEGAL_STRICTER_CONTROLS:
        kwargs = _kwargs_for(base_kwargs, overrides)
        result = check_stationarity_strict_x213(values, **kwargs)
        rows.append(
            {
                "overrides": overrides,
                "stationary": bool(result["stationary"]),
                "ci95_pct": result["ci95_pct"],
                "n_blocks": result["n_blocks"],
            }
        )
    return rows


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _temp_repo_with_tools() -> tuple[tempfile.TemporaryDirectory[str], Path]:
    temporary = tempfile.TemporaryDirectory(prefix="x213_audit_")
    root = Path(temporary.name)
    (root / "tools").mkdir()
    shutil.copytree(
        REPO_ROOT / "tools" / "suboff_accuracy",
        root / "tools" / "suboff_accuracy",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for relative in ("docs", "src", "benchmarks"):
        (root / relative).symlink_to(REPO_ROOT / relative, target_is_directory=True)
    return temporary, root


def _probe_x210_self_hash_gap() -> dict[str, Any]:
    temporary, root = _temp_repo_with_tools()
    try:
        path = root / X210_PATH
        text = path.read_text(encoding="utf-8")
        old = (
            '    if values.ndim != 1:\n'
            '        raise ValueError("ct_series must be one-dimensional")\n'
        )
        new = (
            '    if values.ndim == 2 and values.shape[1] == 1:\n'
            '        values = values[:, 0]\n'
            '    if values.ndim != 1:\n'
            '        raise ValueError("ct_series must be one-dimensional")\n'
        )
        if old not in text:
            raise RuntimeError("X210 self-drift probe anchor not found")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        module = _load_module("x213_x210_self_drift", path)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            check_rc = module.main(["--check"])
        values, kwargs = _base_case()
        result = module.check_stationarity_strict(values.reshape(-1, 1), **kwargs)
        evidence = json.loads(
            (root / "docs" / "suboff_accuracy" / "X210_x201_stationarity_input_audit.json").read_text(
                encoding="utf-8"
            )
        )
        return {
            "x210_report_binds_own_tool": X210_PATH in evidence["source_sha256"],
            "x210_check_rc_after_self_drift": int(check_rc),
            "x210_check_accepts_self_drift": check_rc == 0,
            "new_2d_input_stationary_after_drift": bool(result["stationary"]),
        }
    finally:
        temporary.cleanup()


def _evidence_matches(result: dict[str, Any], repo: Path = REPO_ROOT) -> bool:
    committed = json.loads((repo / "docs" / "suboff_accuracy" / "X213_x210_residual_audit.json").read_text(encoding="utf-8"))
    return committed == result


def _probe_x213_self_hash_binding() -> dict[str, Any]:
    temporary, root = _temp_repo_with_tools()
    try:
        path = root / X213_PATH
        baseline_module = _load_module("x213_self_baseline", path)
        baseline = baseline_module.run_audit(include_source_probes=False)
        text = path.read_text(encoding="utf-8")
        path.write_text(text + "\n# X213 source-drift probe\n", encoding="utf-8")
        module = _load_module("x213_self_drift", path)
        drifted = module.run_audit(include_source_probes=False)
        return {
            "x213_report_binds_own_tool": X213_PATH in drifted["source_sha256"],
            "x213_self_hash_changed": drifted["source_sha256"][X213_PATH]
            != baseline["source_sha256"][X213_PATH],
            "x213_check_rejects_self_drift": drifted != baseline,
        }
    finally:
        temporary.cleanup()


def run_audit(repo: Path = REPO_ROOT, *, include_source_probes: bool = True) -> dict[str, Any]:
    repo = repo.resolve()
    values, base_kwargs = _base_case()
    base_sha256 = hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
    mutation_rows = []
    for mutation in _mutations():
        kwargs = _kwargs_for(base_kwargs, mutation["overrides"])
        x210 = _outcome(x210_check, mutation["values"], kwargs)
        x213 = _outcome(check_stationarity_strict_x213, mutation["values"], kwargs)
        mutation_rows.append(
            {
                "name": mutation["name"],
                "category": mutation["category"],
                "overrides": mutation["overrides"],
                "x210": x210,
                "x213": x213,
            }
        )

    canonical = _canonical_regression()
    legal = _legal_controls()
    x210_false_accepts = sum(
        1
        for row in mutation_rows
        if row["x210"]["status"] == "returned" and row["x210"]["stationary"]
    )
    x213_rejections = sum(
        1
        for row in mutation_rows
        if row["x213"]["status"] == "raised" and row["x213"]["error_type"] == "ValueError"
    )
    canonical_mismatches = sum(
        1
        for row in canonical
        if row["x210_stationary"] != row["x213_stationary"]
        or row["x213_stationary"] != row["x53_stationary"]
    )
    legal_accepted = sum(1 for row in legal if row["stationary"])
    if include_source_probes:
        source_integrity = {
            **_probe_x210_self_hash_gap(),
            **_probe_x213_self_hash_binding(),
        }
    else:
        source_integrity = {
            "x210_report_binds_own_tool": None,
            "x210_check_rc_after_self_drift": None,
            "x210_check_accepts_self_drift": None,
            "new_2d_input_stationary_after_drift": None,
            "x213_report_binds_own_tool": None,
            "x213_self_hash_changed": None,
            "x213_check_rejects_self_drift": None,
        }

    result = {
        "schema": "suboff-acc/x213-x210-residual-audit/v1",
        "lane": "X213",
        "target": "X210 stationarity input contract residual audit",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "source_sha256": _source_manifest(repo),
        "dependency_sha256": dict(DEPENDENCY_SHA256),
        "base_case": {
            "description": "independent deterministic low-noise positive C_T control",
            "total_steps": base_kwargs["total_steps"],
            "warmup_steps": base_kwargs["warmup_steps"],
            "flow_through_time": base_kwargs["flow_through_time"],
            "dt": base_kwargs["dt"],
            "series_sha256_le_f64": base_sha256,
        },
        "summary": {
            "n_mutations": len(mutation_rows),
            "x210_false_accepts": x210_false_accepts,
            "x213_strict_rejections": x213_rejections,
            "n_canonical_cases": len(canonical),
            "canonical_mismatches": canonical_mismatches,
            "n_legal_stricter_controls": len(legal),
            "legal_controls_accepted": legal_accepted,
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "mutations": mutation_rows,
        "canonical_regression": canonical,
        "legal_stricter_controls": legal,
        "source_integrity": source_integrity,
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "title": "X210 silently coerces non-floating and non-real series to float64",
                "evidence": "bool, complex, string, object, and datetime series all returned stationary=True; complex input additionally emitted ComplexWarning.",
                "affected_scope": "Any archived force history with ambiguous dtype semantics.",
                "remediation": "Require an unmasked real floating dtype before conversion; reject bool, complex, object, string, datetime, and timedelta arrays.",
            },
            {
                "id": "F2",
                "severity": "HIGH",
                "title": "X210 accepts zero, negative, and negative-zero C_T series as stationary",
                "evidence": "zero_series, negative_series, and negative_zero_series returned stationary=True with CI95=0.0%.",
                "affected_scope": "Malformed resistance histories can satisfy every statistical criterion.",
                "remediation": "Require every sampled C_T value to be finite and strictly positive before stationarity analysis.",
            },
            {
                "id": "F3",
                "severity": "HIGH",
                "title": "X210 drops masked-array semantics without rejection",
                "evidence": "masked_series returned stationary=True because np.asarray discarded the mask.",
                "affected_scope": "Missing or invalid samples can be hidden while the underlying buffer is analyzed.",
                "remediation": "Reject masked arrays explicitly rather than silently stripping their mask.",
            },
            {
                "id": "F4",
                "severity": "HIGH",
                "title": "X210 accepts sub-step FTT timing and infinite derived flow-through",
                "evidence": "substep_ftt produced 2400 one-step blocks; overflow_ftt and overflow_dt returned stationary=True with flow_through=Infinity.",
                "affected_scope": "Invalid timing metadata can alias blocks and invalidate the frozen stationarity account.",
                "remediation": "Require finite flow_through_time/dt >= 1, finite 2*flow_through_time, and finite derived flow-through before delegation.",
            },
            {
                "id": "F5",
                "severity": "MEDIUM",
                "title": "X210 evidence does not bind the X210 tool itself",
                "evidence": "A temporary self-edit that newly accepts 2-D column input left X210 --check at rc=0 and the new input stationary=True.",
                "affected_scope": "Behavior-changing edits outside the existing mutation campaign are not detected by the evidence check.",
                "remediation": "Include the audit tool and all runtime dependencies in source_sha256; X213 implements this and rejects its own source drift.",
            },
        ],
        "checks_not_run": [
            "No solver step or physical C_T computation.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model independent review.",
            "No concurrency, persistence, permission, retry, or rollback behavior; this is a pure numerical gate.",
        ],
        "independence_limitations": [
            "The audit was executed by the same worker family as the target implementation.",
            "The six-case regression reuses X201 fixtures; the twelve residual mutations use an independently constructed base series.",
            "X53 is a same-repository reference implementation, not an external standard.",
            "The source-drift probe is a temporary-copy reproduction and does not modify the repository.",
        ],
        "overstated_claims": [
            "X210 selfcheck_pass establishes only its committed fixtures and mutation campaign; it does not establish a complete malformed-input contract.",
            "No engineering-acceptance, physical stationarity, or experimental-accuracy claim is made by this audit.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X210_BEFORE_GENERAL_REUSE",
    }
    return _jsonable(result)


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    integrity = result["source_integrity"]
    lines = [
        "# X213 — residual adversarial audit of the X210 stationarity input gate",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic container-only replay; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X53 is an in-repository reference, not an external standard.",
        "",
        "## Result",
        "",
        f"X210 falsely accepted **{summary['x210_false_accepts']}/{summary['n_mutations']}** predeclared residual mutations. "
        f"X213 rejected **{summary['x213_strict_rejections']}/{summary['n_mutations']}**. "
        f"The six canonical cases had **{summary['canonical_mismatches']}** mismatches, and "
        f"**{summary['legal_controls_accepted']}/{summary['n_legal_stricter_controls']}** legal stricter controls remained accepted.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in result["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}: {finding['title']}",
                "",
                f"- Evidence: {finding['evidence']}",
                f"- Affected scope: {finding['affected_scope']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Mutation evidence",
            "",
            "| Mutation | X210 | X213 |",
            "|---|---|---|",
        ]
    )
    for row in result["mutations"]:
        x210 = row["x210"]
        x213 = row["x213"]
        x210_text = (
            f"stationary=True; flow_through={x210.get('flow_through')}"
            if x210["status"] == "returned" and x210.get("stationary")
            else x210["status"]
        )
        x213_text = (
            f"rejected:{x213.get('error_type')}" if x213["status"] == "raised" else "returned"
        )
        lines.append(f"| `{row['name']}` | {x210_text} | {x213_text} |")
    lines.extend(
        [
            "",
            "## Canonical regression",
            "",
            "| Case | X06 | X210 | X213 | X53 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in result["canonical_regression"]:
        lines.append(
            f"| `{row['name']}` | {row['x06_stationary']} | {row['x210_stationary']} | "
            f"{row['x213_stationary']} | {row['x53_stationary']} |"
        )
    lines.extend(
        [
            "",
            "## Source integrity",
            "",
            f"- X210 report binds its own tool: `{integrity['x210_report_binds_own_tool']}`.",
            f"- X210 `--check` rc after temporary self-drift: `{integrity['x210_check_rc_after_self_drift']}`.",
            f"- New 2-D input stationary after X210 self-drift: `{integrity['new_2d_input_stationary_after_drift']}`.",
            f"- X213 report binds its own tool: `{integrity['x213_report_binds_own_tool']}`.",
            f"- X213 self-hash changed under drift: `{integrity['x213_self_hash_changed']}`.",
            f"- X213 evidence rejects self-drift: `{integrity['x213_check_rejects_self_drift']}`.",
            "",
            "## Checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X213 wrapper is a repair proposal only; no existing file or test assertion was modified.",
            "",
            "This audit does not compute or validate a physical resistance coefficient and does not replace professional review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(result: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    OUT_MD.write_text(_render_markdown(result), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    summary = result["summary"]
    integrity = result["source_integrity"]
    ok = (
        summary["n_mutations"] == 12
        and summary["x210_false_accepts"] >= 10
        and summary["x213_strict_rejections"] == 12
        and summary["canonical_mismatches"] == 0
        and summary["legal_controls_accepted"] == summary["n_legal_stricter_controls"] == 5
        and integrity["x210_check_accepts_self_drift"] is True
        and integrity["new_2d_input_stationary_after_drift"] is True
        and integrity["x213_report_binds_own_tool"] is True
        and integrity["x213_self_hash_changed"] is True
        and integrity["x213_check_rejects_self_drift"] is True
    )
    if args.write:
        write_evidence(result)
    if args.check and not _evidence_matches(result):
        print("X213 evidence mismatch", file=sys.stderr)
        return 1
    if args.selftest or args.write or args.check:
        print(
            json.dumps(
                {"summary": summary, "source_integrity": integrity},
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
