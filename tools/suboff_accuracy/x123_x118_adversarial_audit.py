#!/usr/bin/env python3
"""X123 — independent adversarial audit of the X118 normalization repair.

The audit replays the ordinary X118 API matrix, challenges its evidence
validator with predeclared mutations, and probes finite-number boundaries that
are not covered by the original 18 invalid cases.  It also supplies a strict
reference validator and a Decimal-based normalization reference.

Usage::

    PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --run
    PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --check
    PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --selftest
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import hashlib
import importlib.util
import io
import json
import math
import numbers
import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
SNAPSHOT_PATH = DOC_DIR / "X123_target_snapshot.json"
PREREG_PATH = DOC_DIR / "X123_prereg.json"
DEFAULT_OUT = DOC_DIR / "X123_x118_adversarial_audit.json"
DEFAULT_MD = DOC_DIR / "X123_x118_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x123-x118-adversarial-audit/v1"
REL_TOL = 1.0e-12
ABS_TOL = 1.0e-15
PI_DECIMAL = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286"
)


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=reject_constant,
    )


def _snapshot_evidence(snapshot: dict[str, Any]) -> dict[str, Any]:
    return json.loads(snapshot["files"]["docs/suboff_accuracy/X118_normalization_fix.json"]["content"])


def _snapshot_markdown(snapshot: dict[str, Any]) -> str:
    return snapshot["files"]["docs/suboff_accuracy/X118_normalization_fix.md"]["content"]


@contextlib.contextmanager
def materialize_target(snapshot: dict[str, Any]) -> Iterator[tuple[Path, Any]]:
    """Materialize the exact reviewed snapshot and import its X118 module."""
    with tempfile.TemporaryDirectory(prefix="x123_") as tmp:
        root = Path(tmp)
        for relative, item in snapshot["files"].items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(item["content"], encoding="utf-8")
        if str(REPO_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "src"))
        module_path = root / "tools/suboff_accuracy/x118_x10_normalization_fix.py"
        spec = importlib.util.spec_from_file_location("_x123_x118_target", module_path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load X118 snapshot")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        production_path = Path(module.production.__file__).resolve()
        expected_production = snapshot["files"]["src/tensorlbm/suboff_fast_cpu.py"]["sha256"]
        if hashlib.sha256(production_path.read_bytes()).hexdigest() != expected_production:
            raise RuntimeError("imported production source does not match the reviewed snapshot")
        yield root, module


def _relative_error(actual: float, expected: float) -> float:
    scale = max(abs(actual), abs(expected))
    if scale == 0.0:
        return 0.0
    return abs(actual - expected) / scale


def _tree_errors(actual: Any, expected: Any, where: str = "$") -> list[str]:
    """Compare a stored JSON tree with a freshly recomputed tree."""
    errors: list[str] = []
    if isinstance(actual, bool) or isinstance(expected, bool):
        if actual is not expected:
            errors.append(f"{where}: boolean mismatch")
        return errors
    if isinstance(actual, numbers.Real) and isinstance(expected, numbers.Real):
        if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
            errors.append(f"{where}: non-finite number")
        elif not math.isclose(
            float(actual), float(expected), rel_tol=REL_TOL, abs_tol=ABS_TOL
        ):
            errors.append(f"{where}: numeric mismatch")
        return errors
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual) != set(expected):
            errors.append(f"{where}: key mismatch")
            return errors
        for key in sorted(expected):
            errors.extend(_tree_errors(actual[key], expected[key], f"{where}.{key}"))
        return errors
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            errors.append(f"{where}: length mismatch")
            return errors
        for index, (left, right) in enumerate(zip(actual, expected)):
            errors.extend(_tree_errors(left, right, f"{where}[{index}]"))
        return errors
    if actual != expected:
        errors.append(f"{where}: value mismatch")
    return errors


def _nonfinite_paths(value: Any, where: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{where}: non-finite float")
    elif isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_nonfinite_paths(item, f"{where}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            errors.extend(_nonfinite_paths(item, f"{where}[{index}]"))
    return errors


def _decimal_real(value: Any, name: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, (bool, numbers.Integral)) and not isinstance(value, bool):
        # Large integers are real, but the public API is float-based.  Convert
        # explicitly so overflow becomes a typed validation error.
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} is outside the finite float range") from exc
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    result = Decimal.from_float(converted)
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _decimal_to_float(value: Decimal, name: str, *, positive: bool = False) -> float:
    if not value.is_finite():
        raise ValueError(f"{name} is non-finite")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} overflows the finite float range")
    if value != 0 and converted == 0.0:
        raise ValueError(f"{name} underflows the positive float range")
    if positive and converted <= 0.0:
        raise ValueError(f"{name} must be positive")
    return converted


def reference_dynamic_pressure(u_in: Any, rho0: Any = 1.0) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        speed = _decimal_real(u_in, "u_in", positive=True)
        density = _decimal_real(rho0, "rho0", positive=True)
        q = Decimal("0.5") * density * speed * speed
        return _decimal_to_float(q, "dynamic_pressure", positive=True)


def reference_area_analytical(L: Any, area_ratio: Any) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        length = _decimal_real(L, "L", positive=True)
        ratio = _decimal_real(area_ratio, "area_ratio", positive=True)
        area = ratio * length * length
        return _decimal_to_float(area, "analytic area", positive=True)


def reference_area_pidl(r_over_l: Any, L: Any) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        radius_ratio = _decimal_real(r_over_l, "r_over_l", positive=True)
        length = _decimal_real(L, "L", positive=True)
        area = PI_DECIMAL * Decimal(2) * radius_ratio * length * length
        return _decimal_to_float(area, "piDL area", positive=True)


def reference_ct(
    fx: Any,
    *,
    area: str,
    r_over_l: Any = None,
    L: Any,
    u_in: Any,
    rho0: Any = 1.0,
    area_ratio: Any = 0.315764851302,
) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        force = _decimal_real(fx, "fx")
        length = _decimal_real(L, "L", positive=True)
        speed = _decimal_real(u_in, "u_in", positive=True)
        density = _decimal_real(rho0, "rho0", positive=True)
        q = Decimal("0.5") * density * speed * speed
        if area == "analytical":
            ratio = _decimal_real(area_ratio, "area_ratio", positive=True)
            wet_area = ratio * length * length
        elif area == "pidl":
            radius_ratio = _decimal_real(r_over_l, "r_over_l", positive=True)
            wet_area = PI_DECIMAL * Decimal(2) * radius_ratio * length * length
        else:
            raise ValueError("area must be analytical or pidl")
        if q <= 0 or wet_area <= 0:
            raise ValueError("dynamic pressure and area must be positive")
        coefficient = force / (q * wet_area)
        return _decimal_to_float(coefficient, "C_T")


def reference_pair(**kwargs: Any) -> dict[str, float]:
    return {
        "dynamic_pressure": reference_dynamic_pressure(kwargs["u_in"], kwargs.get("rho0", 1.0)),
        "area_analytic_lu2": reference_area_analytical(
            kwargs["L"], kwargs.get("area_ratio", 0.315764851302)
        ),
        "area_pidl_lu2": reference_area_pidl(kwargs["r_over_l"], kwargs["L"]),
        "C_T_analytical": reference_ct(
            kwargs["fx"], area="analytical", L=kwargs["L"],
            u_in=kwargs["u_in"], rho0=kwargs.get("rho0", 1.0),
            area_ratio=kwargs.get("area_ratio", 0.315764851302),
        ),
        "C_T_pidl": reference_ct(
            kwargs["fx"], area="pidl", r_over_l=kwargs["r_over_l"],
            L=kwargs["L"], u_in=kwargs["u_in"], rho0=kwargs.get("rho0", 1.0),
        ),
    }


def replay_api(target: Any, snapshot: dict[str, Any]) -> dict[str, Any]:
    stored = _snapshot_evidence(snapshot)["api_matrix"]
    fresh = target.api_matrix()
    rows: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(zip(stored, fresh)):
        errors = _tree_errors(left, right, f"api_matrix[{index}]")
        with localcontext() as ctx:
            ctx.prec = 100
            force = Decimal.from_float(float(right["fx"]))
            length = Decimal.from_float(float(right["L"]))
            speed = Decimal.from_float(float(right["u_in"]))
            density = Decimal.from_float(float(right["rho0"]))
            ratio = Decimal.from_float(float(right["area_ratio"]))
            radius = Decimal.from_float(float(right["r_over_l"]))
            q = Decimal("0.5") * density * speed * speed
            expected_analytic = force / (q * ratio * length * length)
            expected_pidl = force / (q * PI_DECIMAL * Decimal(2) * radius * length * length)
            analytic_error = _relative_error(
                float(right["correct_C_T_analytical"]), float(expected_analytic)
            )
            pidl_error = _relative_error(
                float(right["correct_C_T_pidl"]), float(expected_pidl)
            )
        rows.append(
            {
                "index": index,
                "stored_vs_fresh_errors": errors,
                "decimal_analytic_rel_error": analytic_error,
                "decimal_pidl_rel_error": pidl_error,
                "passed": not errors and analytic_error <= REL_TOL and pidl_error <= REL_TOL,
            }
        )
    return {
        "n_cases": len(rows),
        "n_passed": sum(row["passed"] for row in rows),
        "max_decimal_rel_error": max(
            max(row["decimal_analytic_rel_error"], row["decimal_pidl_rel_error"])
            for row in rows
        ),
        "rows": rows,
    }


def replay_invalid(target: Any, snapshot: dict[str, Any]) -> dict[str, Any]:
    stored = _snapshot_evidence(snapshot)["invalid_inputs"]
    fresh = target.evaluate_invalid_cases()
    errors = _tree_errors(stored, fresh, "invalid_inputs")
    return {
        "n_cases": len(fresh),
        "n_rejected": sum(row["rejected"] for row in fresh),
        "stored_vs_fresh_errors": errors,
        "passed": not errors and all(row["rejected"] for row in fresh),
    }


def _mutate_evidence(name: str, evidence: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(evidence)
    if name == "api_correct_ct_analytical":
        mutated["api_matrix"][0]["correct_C_T_analytical"] = 123.0
    elif name == "api_passed_flag":
        mutated["api_matrix"][0]["passed"] = False
    elif name == "api_summary_max_error":
        mutated["summary"]["max_api_rel_error"] = 123.0
    elif name == "micro_ct_pidl_series":
        mutated["micro_runs"][0]["ct_series_pidl"][0] = 123.0
    elif name == "micro_force_step":
        mutated["micro_runs"][0]["force_history"][0]["step"] = 999
    elif name == "micro_force_fy":
        mutated["micro_runs"][0]["force_history"][0]["fy"] = 123.0
    elif name == "micro_file_tail_mean":
        mutated["micro_runs"][0]["solver"]["file_tail_mean"] = 123.0
    elif name == "micro_normalization_fx":
        mutated["micro_runs"][0]["normalization"]["fx"] = 123.0
    elif name == "micro_summary_tail_error":
        mutated["micro_runs"][0]["solver"]["summary_tail_rel_error"] = 123.0
    elif name == "micro_config_re":
        mutated["micro_runs"][0]["config"]["Re"] = 123.0
    elif name == "invalid_error_type":
        mutated["invalid_inputs"][0]["error_type"] = "ValueError"
    else:
        raise ValueError(f"unknown evidence mutation: {name}")
    return mutated


MUTATION_NAMES = (
    "api_correct_ct_analytical",
    "api_passed_flag",
    "api_summary_max_error",
    "micro_ct_pidl_series",
    "micro_force_step",
    "micro_force_fy",
    "micro_file_tail_mean",
    "micro_normalization_fx",
    "micro_summary_tail_error",
    "micro_config_re",
    "invalid_error_type",
    "markdown_append",
)


def strict_validate_bundle(
    target: Any,
    snapshot: dict[str, Any],
    evidence: Any,
    *,
    markdown: str | None = None,
) -> list[str]:
    """Fail-closed reference validation for the exact X118 evidence bundle."""
    errors: list[str] = []
    if not isinstance(evidence, dict):
        return ["evidence must be a JSON object"]
    if evidence.get("schema") != target.SCHEMA:
        errors.append("schema mismatch")
    errors.extend(_nonfinite_paths(evidence))
    try:
        if evidence.get("sources") != target.source_hashes():
            errors.append("source hash mismatch")
    except OSError as exc:
        errors.append(f"source hash failure: {type(exc).__name__}")

    original = _snapshot_evidence(snapshot)
    try:
        prereg = target.load_json_strict(target.PREREG_SNAPSHOT)
        binding = evidence.get("prereg", {})
        if binding.get("object") != prereg:
            errors.append("prereg object mismatch")
        if binding.get("canonical_sha256") != target._canonical_sha256(prereg):
            errors.append("prereg hash mismatch")
    except (OSError, ValueError) as exc:
        errors.append(f"prereg load failure: {type(exc).__name__}")

    matrix = evidence.get("api_matrix")
    if not isinstance(matrix, list) or len(matrix) != 24:
        errors.append("api_matrix must contain 24 rows")
    else:
        for index, row in enumerate(matrix):
            try:
                recomputed = target.audit_one(
                    float(row["fx"]), r_over_l=float(row["r_over_l"]),
                    L=float(row["L"]), u_in=float(row["u_in"]),
                    rho0=float(row["rho0"]), area_ratio=float(row["area_ratio"]),
                )
                errors.extend(_tree_errors(row, recomputed, f"api_matrix[{index}]"))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                errors.append(f"api_matrix[{index}] invalid: {type(exc).__name__}")

    invalid = evidence.get("invalid_inputs")
    if not isinstance(invalid, list) or len(invalid) != 18:
        errors.append("invalid_inputs must contain 18 rows")
    else:
        errors.extend(_tree_errors(invalid, target.evaluate_invalid_cases(), "invalid_inputs"))

    micro_runs = evidence.get("micro_runs")
    if not isinstance(micro_runs, list) or len(micro_runs) != 2:
        errors.append("micro_runs must contain 2 rows")
    else:
        for index, run in enumerate(micro_runs):
            try:
                config = run["config"]
                length = float(config["L"])
                speed = float(config["u_in"])
                density = float(config["rho0"])
                radius_ratio = float(config["r_over_l"])
                steps = int(config["steps"])
                warmup = int(config["warm_steps"])
                ftt = float(config["flow_through_steps"])
                history = run["force_history"]
                if len(history) != steps:
                    errors.append(f"micro_runs[{index}] force history length mismatch")
                if [row.get("step") for row in history] != list(range(1, steps + 1)):
                    errors.append(f"micro_runs[{index}] force steps are not 1..N")
                fx_values = [float(row["fx"]) for row in history]
                ct_analytic = [
                    target.compute_ct_analytical(fx, length, speed, density)
                    for fx in fx_values
                ]
                ct_pidl = [
                    target.compute_ct_pidl(fx, radius_ratio, length, speed, density)
                    for fx in fx_values
                ]
                errors.extend(_tree_errors(run["ct_series_analytical"], ct_analytic, f"micro_runs[{index}].ct_series_analytical"))
                errors.extend(_tree_errors(run["ct_series_pidl"], ct_pidl, f"micro_runs[{index}].ct_series_pidl"))
                tail_count = max(1, len(fx_values) // 10)
                tail_mean = math.fsum(fx_values[-tail_count:]) / tail_count
                solver = run["solver"]
                if solver.get("tail_samples") != tail_count:
                    errors.append(f"micro_runs[{index}] tail sample count mismatch")
                if solver.get("n_logged_samples") != steps:
                    errors.append(f"micro_runs[{index}] logged sample count mismatch")
                if solver.get("normalization_force_source") != "file_tail_mean":
                    errors.append(f"micro_runs[{index}] force source mismatch")
                errors.extend(_tree_errors(solver.get("file_tail_mean"), tail_mean, f"micro_runs[{index}].solver.file_tail_mean"))
                normalization = target.audit_one(
                    tail_mean, r_over_l=radius_ratio, L=length,
                    u_in=speed, rho0=density,
                )
                errors.extend(_tree_errors(run["normalization"], normalization, f"micro_runs[{index}].normalization"))
                stationarity = target.STATIONARITY.assess_stationarity_strict(
                    ct_analytic, total_steps=steps, warmup_steps=warmup,
                    flow_through_steps=ftt,
                )
                errors.extend(_tree_errors(run["stationarity"], stationarity, f"micro_runs[{index}].stationarity"))
                if stationarity["stationary"] is not False:
                    errors.append(f"micro_runs[{index}] unexpectedly stationary")
                if run.get("valid_ct_claim") is not False:
                    errors.append(f"micro_runs[{index}] asserts a valid C_T")
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                errors.append(f"micro_runs[{index}] invalid: {type(exc).__name__}")

    summary = evidence.get("summary", {})
    expected_summary = {
        "n_api_cases": 24,
        "n_api_passed": 24,
        "n_invalid_cases": 18,
        "n_invalid_rejected": 18,
        "n_micro_runs": 2,
        "n_stationary": 0,
        "n_not_stationary": 2,
        "all_valid_ct_claims_false": True,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            errors.append(f"summary.{key} mismatch")
    if isinstance(matrix, list) and len(matrix) == 24:
        max_error = max(
            max(
                row["analytic_identity_rel_error"],
                row["pidl_identity_rel_error"],
                row["repair_vs_independent_analytic_rel_error"],
                row["repair_vs_independent_pidl_rel_error"],
                row["repair_vs_production_pidl_rel_error"],
            )
            for row in matrix
        )
        errors.extend(_tree_errors(summary.get("max_api_rel_error"), max_error, "summary.max_api_rel_error"))

    expected_md = target.render_markdown(evidence)
    actual_md = _snapshot_markdown(snapshot) if markdown is None else markdown
    if actual_md != expected_md:
        errors.append("Markdown does not match rendered evidence")
    if _canonical_sha256(evidence) != _canonical_sha256(original):
        errors.append("evidence differs from the reviewed snapshot")
    return errors


def evaluate_mutations(target: Any, snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    original = _snapshot_evidence(snapshot)
    original_md = _snapshot_markdown(snapshot)
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        if name == "markdown_append":
            mutated_md = original_md + "\nX123 tamper marker\n"
            target.DEFAULT_MD.write_text(mutated_md, encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
                target_rc = target.main(["--check"])
            target.DEFAULT_MD.write_text(original_md, encoding="utf-8")
            target_accepted = target_rc == 0
            strict_errors = strict_validate_bundle(
                target, snapshot, original, markdown=mutated_md
            )
            rows.append(
                {
                    "name": name,
                    "target_accepted": target_accepted,
                    "target_check_rc": target_rc,
                    "strict_rejected": bool(strict_errors),
                    "strict_error_count": len(strict_errors),
                    "strict_errors": strict_errors[:3],
                }
            )
        else:
            mutated = _mutate_evidence(name, original)
            target_errors = target.validate_evidence(mutated)
            strict_errors = strict_validate_bundle(target, snapshot, mutated)
            rows.append(
                {
                    "name": name,
                    "target_accepted": not target_errors,
                    "target_error_count": len(target_errors),
                    "strict_rejected": bool(strict_errors),
                    "strict_error_count": len(strict_errors),
                    "strict_errors": strict_errors[:3],
                }
            )
    return rows


NUMERIC_EDGE_CASES: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "denominator_overflow_returns_zero",
        {"fx": 1.0e200, "r_over_l": 1.0 / 17.14, "L": 1.0e100, "u_in": 1.0e100, "rho0": 2.0},
    ),
    (
        "denominator_underflow_untyped",
        {"fx": 1.0e-200, "r_over_l": 1.0 / 17.14, "L": 1.0e-100, "u_in": 1.0e-100, "rho0": 2.0},
    ),
    (
        "huge_integer_untyped_overflow",
        {"fx": 10**1000, "r_over_l": 1.0 / 17.14, "L": 40.0, "u_in": 0.06, "rho0": 1.0},
    ),
    (
        "dynamic_pressure_intermediate_underflow",
        {"fx": 1.0, "r_over_l": 1.0 / 17.14, "L": 40.0, "u_in": 1.0e162, "rho0": 5.0e-324},
    ),
)


def _behavior(call: Any) -> dict[str, Any]:
    try:
        value = call()
    except Exception as exc:  # audit intentionally records the exact public type
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)[:160]}
    return {"status": "accepted", "value": value}


def evaluate_numeric_edges(target: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, kwargs in NUMERIC_EDGE_CASES:
        target_behavior = _behavior(lambda kwargs=kwargs: target.compute_ct_pair(**kwargs))
        reference_behavior = _behavior(lambda kwargs=kwargs: reference_pair(**kwargs))
        if name == "huge_integer_untyped_overflow":
            reference_ok = (
                reference_behavior["status"] == "raised"
                and reference_behavior["error_type"] == "ValueError"
            )
            target_defect = target_behavior.get("error_type") == "OverflowError"
        else:
            reference_ok = (
                reference_behavior["status"] == "accepted"
                and reference_behavior["value"]["C_T_analytical"] != 0.0
                and math.isfinite(reference_behavior["value"]["C_T_analytical"])
            )
            if name == "denominator_overflow_returns_zero":
                target_defect = (
                    target_behavior["status"] == "accepted"
                    and target_behavior["value"]["C_T_analytical"] == 0.0
                )
            elif name == "denominator_underflow_untyped":
                target_defect = target_behavior.get("error_type") == "ZeroDivisionError"
            else:
                target_defect = (
                    target_behavior["status"] == "raised"
                    and target_behavior["error_type"] == "ValueError"
                )
        rows.append(
            {
                "name": name,
                "inputs": {key: (str(value) if isinstance(value, int) and value > 2**63 else value) for key, value in kwargs.items()},
                "target": target_behavior,
                "reference": reference_behavior,
                "target_defect": target_defect,
                "reference_handled": reference_ok,
            }
        )
    return rows


def build_audit(snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    if snapshot is None:
        snapshot = load_json_strict(SNAPSHOT_PATH)
    prereg = load_json_strict(PREREG_PATH)
    with materialize_target(snapshot) as (_, target):
        api = replay_api(target, snapshot)
        invalid = replay_invalid(target, snapshot)
        mutations = evaluate_mutations(target, snapshot)
        numeric_edges = evaluate_numeric_edges(target)
        original_errors = strict_validate_bundle(
            target, snapshot, _snapshot_evidence(snapshot), markdown=_snapshot_markdown(snapshot)
        )
    n_target_accepted = sum(row["target_accepted"] for row in mutations)
    n_numeric_defects = sum(row["target_defect"] for row in numeric_edges)
    strict_reference_pass = (
        not original_errors
        and all(row["strict_rejected"] for row in mutations)
        and all(row["reference_handled"] for row in numeric_edges)
    )
    target_gate_pass = (
        api["n_passed"] == api["n_cases"]
        and invalid["passed"]
        and n_target_accepted == 0
        and n_numeric_defects == 0
    )
    return {
        "schema": SCHEMA,
        "target": {
            "commit": snapshot["target_commit"],
            "parent": snapshot["target_parent"],
            "snapshot_sha256": _sha256_text(json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
            "source_hashes": {name: item["sha256"] for name, item in snapshot["files"].items()},
        },
        "prereg": {"object": prereg, "canonical_sha256": _canonical_sha256(prereg)},
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
            "independence_limitation": "Implemented and executed by one agent; no second model or external reviewer has repeated it.",
        },
        "api_replay": api,
        "invalid_replay": invalid,
        "mutations": mutations,
        "numeric_edges": numeric_edges,
        "summary": {
            "n_api_cases": api["n_cases"],
            "n_api_passed": api["n_passed"],
            "max_api_decimal_rel_error": api["max_decimal_rel_error"],
            "n_invalid_cases": invalid["n_cases"],
            "n_invalid_rejected": invalid["n_rejected"],
            "n_mutations": len(mutations),
            "n_target_false_accepts": n_target_accepted,
            "n_strict_rejections": sum(row["strict_rejected"] for row in mutations),
            "n_numeric_edges": len(numeric_edges),
            "n_numeric_defects": n_numeric_defects,
            "n_reference_handled": sum(row["reference_handled"] for row in numeric_edges),
            "strict_reference_pass": strict_reference_pass,
            "target_gate_pass": target_gate_pass,
        },
        "disposition": "request_changes_to_X118_before_integration",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X123 — independent adversarial audit of X118",
        "",
        "## 1. Case and contract",
        "",
        f"Reviewed X118 commit `{audit['target']['commit']}` (parent `{audit['target']['parent']}`). "
        "The target claims a strict dynamic-pressure repair and a `--check` mode that replays all quantitative evidence. "
        "The frozen coefficient is `C_T = fx / (0.5*rho0*u_in^2*S_lu2)`; only total force is in scope.",
        "",
        "## 2. Method",
        "",
        "- Materialized the exact 11-file target snapshot and replayed the 24-case API matrix and 18 invalid cases.",
        "- Recomputed ordinary coefficients independently with 100-digit Decimal algebra and a high-precision pi.",
        "- Applied 12 predeclared evidence mutations and compared X118 validation with a strict reference validator.",
        "- Probed four finite-number boundaries: denominator overflow, denominator underflow, huge integer conversion, and dynamic-pressure intermediate underflow.",
        "- No solver step, remote job, GPU job, or physical accuracy claim was made.",
        "",
        "## 3. Results",
        "",
        f"- API replay: **{summary['n_api_passed']}/{summary['n_api_cases']}**; maximum Decimal relative error **{summary['max_api_decimal_rel_error']:.3e}**.",
        f"- Original invalid inputs: **{summary['n_invalid_rejected']}/{summary['n_invalid_cases']} rejected**.",
        f"- X118 false accepts: **{summary['n_target_false_accepts']}/{summary['n_mutations']}**; strict reference rejections: **{summary['n_strict_rejections']}/{summary['n_mutations']}**.",
        f"- Finite-number defects: **{summary['n_numeric_defects']}/{summary['n_numeric_edges']}**; reference handled: **{summary['n_reference_handled']}/{summary['n_numeric_edges']}**.",
        "",
        "| mutation | X118 accepted | strict rejected |",
        "|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(f"| {row['name']} | {row['target_accepted']} | {row['strict_rejected']} |")
    lines.extend(
        [
            "",
            "| numeric edge | X118 behavior | reference behavior | defect |",
            "|---|---|---|---:|",
        ]
    )
    for row in audit["numeric_edges"]:
        target = row["target"]
        reference = row["reference"]
        if target["status"] == "accepted":
            target_text = f"accepted C_T={target['value']['C_T_analytical']:.6e}"
        else:
            target_text = target["error_type"]
        if reference["status"] == "accepted":
            reference_text = f"C_T={reference['value']['C_T_analytical']:.6e}"
        else:
            reference_text = reference["error_type"]
        lines.append(f"| {row['name']} | {target_text} | {reference_text} | {row['target_defect']} |")
    lines.extend(
        [
            "",
            "## 4. Severity-ranked findings",
            "",
            "1. **High / blocking — evidence validator is fail-open.** X118 accepts all 12 predeclared mutations, including changes to reported coefficients, the piDL series, force-history metadata, tail means, configuration, and Markdown. The strict reference rejects 12/12.",
            "2. **High / blocking — denominator overflow silently returns zero.** With finite positive inputs, X118 returns `C_T=0` although the Decimal reference is nonzero and representable.",
            "3. **Medium — denominator underflow escapes as `ZeroDivisionError`.** The public strict API does not convert this numerical failure to a typed validation error.",
            "4. **Medium — huge integers escape as `OverflowError`.** This violates the advertised typed invalid-input contract.",
            "5. **Medium — dynamic-pressure intermediate underflow falsely rejects a representable result.** Evaluation order matters; the Decimal reference computes the nonzero coefficient.",
            "",
            "## 5. Error judgment and limitations",
            "",
            "The ordinary 24-case normalization identity passes at `<=1e-12`; this audit does **not** dispute the core formula. "
            "The blocking issue is the claim that `--check` validates the full evidence bundle. "
            "Physical error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.",
            "",
            "Independence limitation: the audit was designed and executed by one agent. Source hashes bind the exact reviewed snapshot but do not replace external review.",
            "",
            "## 6. Disposition and reproduction",
            "",
            "**Request changes to X118 before integration.** Bind every reported field to recomputation or to an immutable snapshot hash, validate Markdown, and use overflow/underflow-safe arithmetic with typed errors.",
            "",
            "```bash",
            "PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --run",
            "PYTHONPATH=. python3 tools/suboff_accuracy/x123_x118_adversarial_audit.py --check",
            "PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x123_test_x118_adversarial_audit.py",
            "```",
            "",
            "Status: **pending independent review**.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(audit: dict[str, Any], output: Path = DEFAULT_OUT, markdown: Path = DEFAULT_MD) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown.write_text(render_markdown(audit), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    fresh = build_audit()
    if args.selftest:
        ok = fresh["summary"]["strict_reference_pass"]
        print(json.dumps({"ok": ok, "summary": fresh["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    if args.run:
        write_evidence(fresh)
        print(json.dumps({"ok": True, "summary": fresh["summary"], "disposition": fresh["disposition"]}, ensure_ascii=False, sort_keys=True))
        return 0
    stored = load_json_strict(DEFAULT_OUT)
    errors = _tree_errors(stored, fresh, "audit")
    gate_pass = bool(stored.get("summary", {}).get("target_gate_pass"))
    print(json.dumps({"ok": not errors, "gate_pass": gate_pass, "errors": errors[:5], "summary": stored.get("summary")}, ensure_ascii=False, sort_keys=True))
    return 0 if not errors and gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
