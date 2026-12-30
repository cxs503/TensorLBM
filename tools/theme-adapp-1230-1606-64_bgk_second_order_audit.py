"""Independent adversarial audit of the BGK GEMM second-order AD evidence bundle.

The original harness records scalar losses, gradients, HVPs, finite-difference
references and derived errors.  This tool does not trust its stored ``pass``
flags or summary: it recomputes every derived quantity from the raw scalars,
binds the record to the harness and solver sources, and audits the Markdown
report for rows that are absent from the JSON evidence.

Run from the repository root with ``PYTHONPATH=src``::

    python3 tools/theme-adapp-1230-1606-64_bgk_second_order_audit.py \
        --check docs/theme-adapp-1230-1529-46/results.json

    python3 tools/theme-adapp-1230-1606-64_bgk_second_order_audit.py \
        --audit --json docs/theme-adapp-1230-1529-46/results.json \
        --report docs/theme-adapp-1230-1529-46/report.md \
        --output docs/theme-adapp-1230-1606-64
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_HARNESS = ROOT / "examples" / "theme_adapp_1230_1529_46_bgk_gemm_second_order.py"
ORIGINAL_JSON = ROOT / "docs" / "theme-adapp-1230-1529-46" / "results.json"
ORIGINAL_REPORT = ROOT / "docs" / "theme-adapp-1230-1529-46" / "report.md"

SCHEMA = "tensorlbm.adapp.bgk-gemm-second-order/v1"
AUDIT_SCHEMA = "tensorlbm.adapp.bgk-gemm-second-order-audit/v1"
FORMS = ("split", "packed")
SCOPES = ("periodic", "soft-band", "boundaries")
PARAMETERS = {
    "periodic": ("tau", 0.85),
    "soft-band": ("sphere_radius", 1.2),
    "boundaries": ("inlet_ux", 0.03),
}
EXPECTED_CONFIG = {
    "shape_nzyx": [6, 8, 10],
    "steps": 2,
    "seed": 46,
    "probe_mix": 0.17,
    "fd_epsilon": 1.0e-4,
    "fd_method": "central-gradient-h, central-gradient-h/2, Richardson",
    "scopes": list(SCOPES),
    "forms": list(FORMS),
}
EXPECTED_THRESHOLDS = {
    "forward_relative_error": 1.0e-10,
    "gradient_relative_error": 1.0e-10,
    "hvp_eager_relative_error": 1.0e-10,
    "hvp_fd_relative_error": 1.0e-6,
    "form_hvp_relative_error": 1.0e-12,
}
SOURCE_PATHS = {
    "autograd_path.py": ROOT / "src" / "tensorlbm" / "autograd_path.py",
    "gemm_step.py": ROOT / "src" / "tensorlbm" / "gemm_step.py",
    "soft_geometry.py": ROOT / "src" / "tensorlbm" / "soft_geometry.py",
}
TOP_KEYS = {
    "schema",
    "provenance",
    "config",
    "thresholds",
    "rows",
    "supplemental_full_band",
    "summary",
}
PROVENANCE_KEYS = {"harness_sha256", "device", "dtype", "torch_version", "source_sha256"}
MAIN_ROW_KEYS = {
    "scope",
    "form",
    "parameter",
    "parameter_value",
    "loss",
    "gradient",
    "hvp",
    "eager_loss",
    "eager_gradient",
    "eager_hvp",
    "fd_h",
    "fd_richardson",
    "forward_relative_error",
    "gradient_relative_error",
    "hvp_eager_relative_error",
    "hvp_fd_relative_error",
    "finite",
    "pass",
    "form_hvp_relative_error",
}
SUPPLEMENTAL_KEYS = {
    "form",
    "parameter",
    "parameter_value",
    "band_full",
    "loss",
    "gradient",
    "hvp",
    "hvp_fd",
    "hvp_fd_relative_error",
    "finite",
    "pass",
    "form_hvp_relative_error",
}
SUMMARY_KEYS = {
    "main_combinations",
    "main_passed",
    "supplemental_passed",
    "max_hvp_eager_relative_error",
    "max_hvp_fd_relative_error",
    "all_passed",
    "exit_code",
}
RECOMPUTE_ABS_TOL = 1.0e-12
REPORT_DISPLAY_RTOL = 5.0e-4


class EvidenceError(ValueError):
    """Raised when an evidence record violates the predeclared contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_evidence(path: Path) -> dict[str, Any]:
    """Load strict JSON, rejecting duplicate keys and non-finite constants."""
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except EvidenceError:
        raise
    except Exception as exc:
        raise EvidenceError(f"cannot parse JSON: {type(exc).__name__}") from exc
    if not isinstance(payload, dict):
        raise EvidenceError("top-level JSON value must be an object")
    return payload


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise EvidenceError(f"{label} keys mismatch: missing={missing}, extra={extra}")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceError(f"{label} must be finite")
    return result


def _bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise EvidenceError(f"{label} must be a JSON boolean")
    return value


def _close(got: Any, expected: float, label: str, *, abs_tol: float = RECOMPUTE_ABS_TOL) -> float:
    value = _number(got, label)
    if not math.isclose(value, expected, rel_tol=1.0e-12, abs_tol=abs_tol):
        raise EvidenceError(f"{label} mismatch: got={value!r}, expected={expected!r}")
    return value


def _exact_number(got: Any, expected: float, label: str) -> float:
    return _close(got, expected, label, abs_tol=0.0)


def _relative_scalar(got: float, reference: float) -> float:
    difference = abs(got - reference)
    return difference / abs(reference) if reference != 0.0 else difference


def _expected_provenance() -> dict[str, Any]:
    import torch

    return {
        "harness_sha256": _sha256(ORIGINAL_HARNESS),
        "device": "cpu",
        "dtype": "float64",
        "torch_version": torch.__version__,
        "source_sha256": {name: _sha256(path) for name, path in SOURCE_PATHS.items()},
    }


def _validate_config(config: Any) -> None:
    cfg = _exact_keys(config, set(EXPECTED_CONFIG), "config")
    for key, expected in EXPECTED_CONFIG.items():
        if key == "shape_nzyx":
            value = cfg[key]
            if not isinstance(value, list) or len(value) != 3:
                raise EvidenceError("config.shape_nzyx must contain three integers")
            for index, (got, want) in enumerate(zip(value, expected, strict=True)):
                _exact_number(got, float(want), f"config.shape_nzyx[{index}]")
        elif key in ("scopes", "forms"):
            if cfg[key] != expected:
                raise EvidenceError(f"config.{key} mismatch")
        elif key in ("steps", "seed"):
            _exact_number(cfg[key], float(expected), f"config.{key}")
        elif key == "fd_method":
            if cfg[key] != expected:
                raise EvidenceError("config.fd_method mismatch")
        else:
            _exact_number(cfg[key], float(expected), f"config.{key}")


def _validate_thresholds(thresholds: Any) -> None:
    values = _exact_keys(thresholds, set(EXPECTED_THRESHOLDS), "thresholds")
    for key, expected in EXPECTED_THRESHOLDS.items():
        _exact_number(values[key], expected, f"thresholds.{key}")


def _validate_main_rows(rows: Any) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    if not isinstance(rows, list):
        raise EvidenceError("rows must be a list")
    expected_keys = {(scope, form) for scope in SCOPES for form in FORMS}
    mapping: dict[tuple[str, str], dict[str, Any]] = {}
    for index, row in enumerate(rows):
        _exact_keys(row, MAIN_ROW_KEYS, f"rows[{index}]")
        scope = row["scope"]
        form = row["form"]
        if scope not in SCOPES or form not in FORMS:
            raise EvidenceError(f"rows[{index}] has unknown scope/form")
        key = (scope, form)
        if key in mapping:
            raise EvidenceError(f"duplicate main row: {key}")
        mapping[key] = row
    if set(mapping) != expected_keys:
        raise EvidenceError(f"main row set mismatch: missing={sorted(expected_keys-set(mapping))}")

    recomputed: dict[tuple[str, str], dict[str, Any]] = {}
    max_abs_diff = 0.0
    for key, row in mapping.items():
        scope, form = key
        parameter, parameter_value = PARAMETERS[scope]
        if row["parameter"] != parameter:
            raise EvidenceError(f"{key} parameter mismatch")
        _exact_number(row["parameter_value"], parameter_value, f"{key}.parameter_value")
        raw_names = (
            "loss",
            "gradient",
            "hvp",
            "eager_loss",
            "eager_gradient",
            "eager_hvp",
            "fd_h",
            "fd_richardson",
        )
        raw = {name: _number(row[name], f"{key}.{name}") for name in raw_names}
        metrics = {
            "forward_relative_error": _relative_scalar(raw["loss"], raw["eager_loss"]),
            "gradient_relative_error": _relative_scalar(raw["gradient"], raw["eager_gradient"]),
            "hvp_eager_relative_error": _relative_scalar(raw["hvp"], raw["eager_hvp"]),
            "hvp_fd_relative_error": _relative_scalar(raw["hvp"], raw["fd_richardson"]),
        }
        for name, expected in metrics.items():
            stored = _number(row[name], f"{key}.{name}")
            if stored < 0.0:
                raise EvidenceError(f"{key}.{name} must be non-negative")
            max_abs_diff = max(max_abs_diff, abs(stored - expected))
            _close(stored, expected, f"{key}.{name}")
        finite = _bool(row["finite"], f"{key}.finite")
        if finite is not True:
            raise EvidenceError(f"{key}.finite must be true for the canonical record")
        recomputed[key] = {"raw": raw, "metrics": metrics}

    for scope in SCOPES:
        split = recomputed[(scope, "split")]["raw"]["hvp"]
        packed = recomputed[(scope, "packed")]["raw"]["hvp"]
        form_error = _relative_scalar(packed, split)
        for form in FORMS:
            key = (scope, form)
            row = mapping[key]
            stored = _number(row["form_hvp_relative_error"], f"{key}.form_hvp_relative_error")
            if stored < 0.0:
                raise EvidenceError(f"{key}.form_hvp_relative_error must be non-negative")
            max_abs_diff = max(max_abs_diff, abs(stored - form_error))
            _close(stored, form_error, f"{key}.form_hvp_relative_error")
            recomputed[key]["form_hvp_relative_error"] = form_error

    for key, row in mapping.items():
        item = recomputed[key]
        expected_pass = all(
            item["metrics"][name] <= EXPECTED_THRESHOLDS[name]
            for name in (
                "forward_relative_error",
                "gradient_relative_error",
                "hvp_eager_relative_error",
                "hvp_fd_relative_error",
            )
        ) and item["form_hvp_relative_error"] <= EXPECTED_THRESHOLDS["form_hvp_relative_error"]
        if _bool(row["pass"], f"{key}.pass") is not expected_pass:
            raise EvidenceError(f"{key}.pass flag is inconsistent with recomputed gates")
        item["pass"] = expected_pass
    return mapping, {"max_abs_metric_diff": max_abs_diff, "rows": recomputed}


def _validate_supplemental(rows: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if not isinstance(rows, list):
        raise EvidenceError("supplemental_full_band must be a list")
    mapping: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        _exact_keys(row, SUPPLEMENTAL_KEYS, f"supplemental_full_band[{index}]")
        form = row["form"]
        if form not in FORMS or form in mapping:
            raise EvidenceError(f"invalid or duplicate supplemental form: {form!r}")
        mapping[form] = row
    if set(mapping) != set(FORMS):
        raise EvidenceError("supplemental_full_band must contain split and packed exactly once")

    recomputed: dict[str, dict[str, Any]] = {}
    max_abs_diff = 0.0
    for form, row in mapping.items():
        if row["parameter"] != "logit(fluid_weight)":
            raise EvidenceError(f"supplemental {form} parameter mismatch")
        _exact_number(row["parameter_value"], 0.0, f"supplemental {form}.parameter_value")
        if _bool(row["band_full"], f"supplemental {form}.band_full") is not True:
            raise EvidenceError(f"supplemental {form}.band_full must be true")
        raw = {
            name: _number(row[name], f"supplemental {form}.{name}")
            for name in ("loss", "gradient", "hvp", "hvp_fd")
        }
        error = _relative_scalar(raw["hvp"], raw["hvp_fd"])
        stored = _number(row["hvp_fd_relative_error"], f"supplemental {form}.hvp_fd_relative_error")
        if stored < 0.0:
            raise EvidenceError(f"supplemental {form}.hvp_fd_relative_error must be non-negative")
        max_abs_diff = max(max_abs_diff, abs(stored - error))
        _close(stored, error, f"supplemental {form}.hvp_fd_relative_error")
        if _bool(row["finite"], f"supplemental {form}.finite") is not True:
            raise EvidenceError(f"supplemental {form}.finite must be true")
        recomputed[form] = {"raw": raw, "hvp_fd_relative_error": error}

    form_error = _relative_scalar(
        recomputed["packed"]["raw"]["hvp"], recomputed["split"]["raw"]["hvp"]
    )
    for form, row in mapping.items():
        stored = _number(row["form_hvp_relative_error"], f"supplemental {form}.form_hvp_relative_error")
        if stored < 0.0:
            raise EvidenceError(f"supplemental {form}.form_hvp_relative_error must be non-negative")
        max_abs_diff = max(max_abs_diff, abs(stored - form_error))
        _close(stored, form_error, f"supplemental {form}.form_hvp_relative_error")
        expected_pass = (
            recomputed[form]["hvp_fd_relative_error"] <= EXPECTED_THRESHOLDS["hvp_fd_relative_error"]
            and form_error <= EXPECTED_THRESHOLDS["form_hvp_relative_error"]
        )
        if _bool(row["pass"], f"supplemental {form}.pass") is not expected_pass:
            raise EvidenceError(f"supplemental {form}.pass flag is inconsistent with recomputed gates")
        recomputed[form]["form_hvp_relative_error"] = form_error
        recomputed[form]["pass"] = expected_pass
    return mapping, {"max_abs_metric_diff": max_abs_diff, "rows": recomputed}


def _validate_summary(
    summary: Any,
    main: dict[tuple[str, str], dict[str, Any]],
    supplemental: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    values = _exact_keys(summary, SUMMARY_KEYS, "summary")
    main_passed = sum(bool(item["pass"]) for item in main.values())
    supplemental_passed = sum(bool(item["pass"]) for item in supplemental.values())
    max_eager = max(item["metrics"]["hvp_eager_relative_error"] for item in main.values())
    max_fd = max(item["metrics"]["hvp_fd_relative_error"] for item in main.values())
    all_passed = main_passed == len(main) and supplemental_passed == len(supplemental)
    expected = {
        "main_combinations": len(main),
        "main_passed": main_passed,
        "supplemental_passed": supplemental_passed,
        "max_hvp_eager_relative_error": max_eager,
        "max_hvp_fd_relative_error": max_fd,
        "all_passed": all_passed,
        "exit_code": 0 if all_passed else 1,
    }
    for key, want in expected.items():
        if key in ("all_passed",):
            if _bool(values[key], f"summary.{key}") is not want:
                raise EvidenceError(f"summary.{key} mismatch")
        else:
            _close(values[key], float(want), f"summary.{key}")
    return expected


def validate_payload(payload: dict[str, Any], *, check_sources: bool = True) -> dict[str, Any]:
    """Recompute the complete evidence contract and return audited values."""
    _exact_keys(payload, TOP_KEYS, "payload")
    if payload["schema"] != SCHEMA:
        raise EvidenceError("schema mismatch")
    provenance = _exact_keys(payload["provenance"], PROVENANCE_KEYS, "provenance")
    expected_provenance = _expected_provenance()
    for key in ("harness_sha256", "device", "dtype", "torch_version"):
        if provenance[key] != expected_provenance[key]:
            raise EvidenceError(f"provenance.{key} mismatch")
    sources = _exact_keys(
        provenance["source_sha256"], set(SOURCE_PATHS), "provenance.source_sha256"
    )
    for name, path in SOURCE_PATHS.items():
        expected = _sha256(path) if check_sources else expected_provenance["source_sha256"][name]
        if sources[name] != expected:
            raise EvidenceError(f"provenance.source_sha256.{name} mismatch")
    _validate_config(payload["config"])
    _validate_thresholds(payload["thresholds"])
    main, main_audit = _validate_main_rows(payload["rows"])
    supplemental, supplemental_audit = _validate_supplemental(payload["supplemental_full_band"])
    summary = _validate_summary(
        payload["summary"], main_audit["rows"], supplemental_audit["rows"]
    )
    main_json_rows = []
    for (scope, form), item in main_audit["rows"].items():
        main_json_rows.append(
            {
                "scope": scope,
                "form": form,
                "raw": item["raw"],
                "metrics": item["metrics"],
                "form_hvp_relative_error": item["form_hvp_relative_error"],
                "pass": item["pass"],
            }
        )
    supplemental_json_rows = []
    for form, item in supplemental_audit["rows"].items():
        supplemental_json_rows.append({"form": form, **item})
    return {
        "status": "ok",
        "main": {"max_abs_metric_diff": main_audit["max_abs_metric_diff"], "rows": main_json_rows},
        "supplemental": {
            "max_abs_metric_diff": supplemental_audit["max_abs_metric_diff"],
            "rows": supplemental_json_rows,
        },
        "summary": summary,
        "max_abs_metric_diff": max(
            main_audit["max_abs_metric_diff"], supplemental_audit["max_abs_metric_diff"]
        ),
        "provenance": expected_provenance,
    }


def legacy_accept(payload: dict[str, Any]) -> bool:
    """Model the pre-audit consumer that trusts only the stored summary flag."""
    summary = payload.get("summary")
    return isinstance(summary, dict) and summary.get("all_passed") is True


def _mutate(path: tuple[str, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def apply(payload: dict[str, Any]) -> None:
        node = payload
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return apply


def _add(path: tuple[str, ...], delta: float) -> Callable[[dict[str, Any]], None]:
    def apply(payload: dict[str, Any]) -> None:
        node = payload
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = float(node[path[-1]]) + delta

    return apply


MUTATIONS: tuple[tuple[str, str, Callable[[dict[str, Any]], None]], ...] = (
    ("main_hvp_raw", "alter a raw GEMM HVP", _add(("rows", 0, "hvp"), 1.0e-3)),
    ("main_eager_hvp_raw", "alter the eager HVP reference", _add(("rows", 0, "eager_hvp"), 1.0e-3)),
    ("main_fd_raw", "alter the Richardson finite-difference reference", _add(("rows", 0, "fd_richardson"), 1.0e-3)),
    ("main_loss_raw", "alter a raw forward loss", _add(("rows", 0, "loss"), 1.0e-3)),
    ("main_gradient_raw", "alter a raw first derivative", _add(("rows", 0, "gradient"), 1.0e-3)),
    ("stored_metric", "replace a stored error metric with zero", _mutate(("rows", 0, "hvp_fd_relative_error"), 0.0)),
    ("pass_flag", "set a row pass flag to false", _mutate(("rows", 0, "pass"), False)),
    ("finite_flag", "set a row finite flag to false", _mutate(("rows", 0, "finite"), False)),
    ("form_metric", "replace a stored split/packed error with one", _mutate(("rows", 0, "form_hvp_relative_error"), 1.0)),
    ("threshold_relax", "relax the predeclared HVP/FD threshold", _mutate(("thresholds", "hvp_fd_relative_error"), 1.0)),
    ("config_seed", "change the declared random seed", _mutate(("config", "seed"), 47)),
    ("source_hash", "replace a solver source hash", _mutate(("provenance", "source_sha256", "gemm_step.py"), "0" * 64)),
    ("harness_hash", "replace the harness hash", _mutate(("provenance", "harness_sha256"), "0" * 64)),
    ("supplemental_hvp", "alter a raw full-band HVP", _add(("supplemental_full_band", 0, "hvp"), 1.0e-3)),
    ("supplemental_fd", "alter a full-band finite-difference reference", _add(("supplemental_full_band", 0, "hvp_fd"), 1.0e-3)),
    ("summary_count", "alter a stored summary count", _mutate(("summary", "main_passed"), 5)),
)


def _reverse_rows(payload: dict[str, Any]) -> None:
    payload["rows"].reverse()


def _reverse_supplemental(payload: dict[str, Any]) -> None:
    payload["supplemental_full_band"].reverse()


def _integral_float_counts(payload: dict[str, Any]) -> None:
    payload["config"]["steps"] = 2.0
    payload["summary"]["main_combinations"] = 6.0
    payload["summary"]["main_passed"] = 6.0
    payload["summary"]["supplemental_passed"] = 2.0
    payload["summary"]["exit_code"] = 0.0


def _negative_zero(payload: dict[str, Any]) -> None:
    payload["rows"][0]["forward_relative_error"] = -0.0


CONTROLS: tuple[tuple[str, str, Callable[[dict[str, Any]], None]], ...] = (
    ("reverse_main_rows", "row order is not semantic", _reverse_rows),
    ("reverse_supplemental", "supplemental order is not semantic", _reverse_supplemental),
    ("integral_float_counts", "integral floats are numerically equivalent", _integral_float_counts),
    ("negative_zero", "negative zero is numerically equivalent to zero", _negative_zero),
)


def run_mutations(payload: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name, description, mutator in MUTATIONS:
        mutated = copy.deepcopy(payload)
        mutator(mutated)
        legacy = legacy_accept(mutated)
        try:
            validate_payload(mutated)
            strict = True
            error = None
        except EvidenceError as exc:
            strict = False
            error = str(exc)
        rows.append(
            {
                "name": name,
                "description": description,
                "legacy_accepted": legacy,
                "strict_accepted": strict,
                "strict_error": error,
            }
        )
    return {
        "total": len(rows),
        "legacy_accepted": sum(row["legacy_accepted"] for row in rows),
        "strict_accepted": sum(row["strict_accepted"] for row in rows),
        "strict_rejected": sum(not row["strict_accepted"] for row in rows),
        "rows": rows,
    }


def run_controls(payload: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for name, description, mutator in CONTROLS:
        mutated = copy.deepcopy(payload)
        mutator(mutated)
        try:
            validate_payload(mutated)
            accepted = True
            error = None
        except EvidenceError as exc:
            accepted = False
            error = str(exc)
        rows.append(
            {
                "name": name,
                "description": description,
                "strict_accepted": accepted,
                "strict_error": error,
            }
        )
    return {
        "total": len(rows),
        "accepted": sum(row["strict_accepted"] for row in rows),
        "rows": rows,
    }


def _markdown_table(text: str, header_prefix: str) -> list[list[str]]:
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith(header_prefix):
            start = index
            break
    if start is None:
        return []
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def _display_number(value: str) -> float | None:
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def audit_report(report_text: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Bind Markdown table rows to the JSON evidence and report all mismatches."""
    main_rows = _markdown_table(report_text, "| Scope | 形式 |")
    supplemental_rows = _markdown_table(report_text, "| 形式 | band.full |")
    problems: list[dict[str, Any]] = []
    main_keys = [(row[0], row[1]) for row in main_rows if len(row) >= 2]
    supplemental_forms = [row[0] for row in supplemental_rows if row]
    expected_main = {(scope, form) for scope in SCOPES for form in FORMS}
    main_counts = Counter(main_keys)
    supplemental_counts = Counter(supplemental_forms)
    if len(main_rows) != len(expected_main):
        problems.append(
            {
                "kind": "main_row_count",
                "reported": len(main_rows),
                "expected": len(expected_main),
            }
        )
    if len(supplemental_rows) != len(FORMS):
        problems.append(
            {
                "kind": "supplemental_row_count",
                "reported": len(supplemental_rows),
                "expected": len(FORMS),
            }
        )
    duplicate_main = {f"{scope}/{form}": count for (scope, form), count in main_counts.items() if count > 1}
    duplicate_supplemental = {form: count for form, count in supplemental_counts.items() if count > 1}
    if duplicate_main:
        problems.append({"kind": "duplicate_main_keys", "counts": duplicate_main})
    if duplicate_supplemental:
        problems.append({"kind": "duplicate_supplemental_forms", "counts": duplicate_supplemental})
    missing_main = sorted(expected_main - set(main_keys))
    if missing_main:
        problems.append({"kind": "missing_main_keys", "keys": missing_main})
    if set(supplemental_forms) != set(FORMS):
        problems.append({"kind": "supplemental_form_set", "forms": supplemental_forms})

    value_mismatches: list[dict[str, Any]] = []
    json_main = {(row["scope"], row["form"]): row for row in payload["rows"]}
    for cells in main_rows:
        if len(cells) < 7:
            value_mismatches.append({"kind": "main_malformed_row", "cells": cells})
            continue
        key = (cells[0], cells[1])
        if key not in json_main:
            continue
        reference = json_main[key]
        fields = (
            "forward_relative_error",
            "gradient_relative_error",
            "hvp_eager_relative_error",
            "hvp_fd_relative_error",
            "form_hvp_relative_error",
        )
        for cell, field in zip(cells[2:7], fields, strict=True):
            shown = _display_number(cell)
            if shown is None or not math.isclose(
                shown, float(reference[field]), rel_tol=REPORT_DISPLAY_RTOL, abs_tol=0.0
            ):
                value_mismatches.append(
                    {"kind": "main_value", "key": f"{key[0]}/{key[1]}", "field": field, "shown": cell}
                )
    json_supplemental = {row["form"]: row for row in payload["supplemental_full_band"]}
    for cells in supplemental_rows:
        if len(cells) < 5:
            value_mismatches.append({"kind": "supplemental_malformed_row", "cells": cells})
            continue
        form = cells[0]
        if form not in json_supplemental:
            continue
        reference = json_supplemental[form]
        for cell, field in zip(cells[2:5], ("hvp", "hvp_fd", "hvp_fd_relative_error"), strict=True):
            shown = _display_number(cell)
            if shown is None or not math.isclose(
                shown, float(reference[field]), rel_tol=REPORT_DISPLAY_RTOL, abs_tol=0.0
            ):
                value_mismatches.append(
                    {"kind": "supplemental_value", "form": form, "field": field, "shown": cell}
                )
    if value_mismatches:
        problems.append({"kind": "value_mismatch", "count": len(value_mismatches)})
    return {
        "ok": not problems,
        "reported_main_rows": len(main_rows),
        "expected_main_rows": len(expected_main),
        "reported_supplemental_rows": len(supplemental_rows),
        "expected_supplemental_rows": len(FORMS),
        "duplicate_main_keys": duplicate_main,
        "duplicate_supplemental_forms": duplicate_supplemental,
        "value_mismatches": value_mismatches,
        "problems": problems,
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def run_audit(json_path: Path, report_path: Path) -> dict[str, Any]:
    json_path = json_path.resolve()
    report_path = report_path.resolve()
    payload = load_evidence(json_path)
    validation = validate_payload(payload)
    mutations = run_mutations(payload)
    controls = run_controls(payload)
    report = audit_report(report_path.read_text(encoding="utf-8"), payload)
    report["report_sha256"] = _sha256(report_path)
    report["json_sha256"] = _sha256(json_path)
    return {
        "schema": AUDIT_SCHEMA,
        "audit_tool_sha256": _sha256(Path(__file__)),
        "input": {
            "json": _display_path(json_path),
            "report": _display_path(report_path),
        },
        "validation": validation,
        "mutations": mutations,
        "controls": controls,
        "report_audit": report,
        "summary": {
            "canonical_json_accepted": True,
            "max_abs_metric_diff": validation["max_abs_metric_diff"],
            "legacy_mutation_accepts": mutations["legacy_accepted"],
            "mutation_total": mutations["total"],
            "strict_mutation_rejects": mutations["strict_rejected"],
            "legal_controls_accepted": controls["accepted"],
            "legal_control_total": controls["total"],
            "report_row_count_mismatches": sum(
                problem["kind"] in ("main_row_count", "supplemental_row_count")
                for problem in report["problems"]
            ),
            "report_ok": report["ok"],
        },
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    mutations = audit["mutations"]
    controls = audit["controls"]
    report = audit["report_audit"]
    lines = [
        "# BGK GEMM second-order AD evidence audit",
        "",
        "All numbers in this report are injected from `results.json`; none are hand-copied.",
        "",
        "## Scope",
        "",
        "The audit independently recomputes the six main and two full-band supplemental "
        "rows from raw scalar losses, gradients, HVPs and finite-difference references. "
        "It also binds the record to the original harness and solver source hashes.",
        "",
        "## Canonical JSON",
        "",
        f"- Strict JSON acceptance: {summary['canonical_json_accepted']}",
        f"- Maximum absolute difference between stored and recomputed metrics: "
        f"{summary['max_abs_metric_diff']:.3e}",
        "",
        "## Legacy summary-only gate",
        "",
        f"- Predeclared mutations: {summary['mutation_total']}",
        f"- Accepted by the legacy `summary.all_passed` gate: "
        f"{summary['legacy_mutation_accepts']}/{summary['mutation_total']}",
        f"- Rejected by the strict gate: {summary['strict_mutation_rejects']}/"
        f"{summary['mutation_total']}",
        f"- Legal controls accepted: {summary['legal_controls_accepted']}/"
        f"{summary['legal_control_total']}",
        "",
        "| mutation | legacy accepted | strict accepted | strict rejection reason |",
        "|---|---:|---:|---|",
    ]
    for row in mutations["rows"]:
        reason = (row["strict_error"] or "").replace("|", "\\|")
        lines.append(
            f"| {row['name']} | {row['legacy_accepted']} | {row['strict_accepted']} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## Markdown report binding",
            "",
            f"- Main table rows: reported {report['reported_main_rows']}, "
            f"JSON evidence {report['expected_main_rows']}",
            f"- Supplemental table rows: reported {report['reported_supplemental_rows']}, "
            f"JSON evidence {report['expected_supplemental_rows']}",
            f"- Row-count mismatches: {summary['report_row_count_mismatches']}/2",
            f"- Report accepted: {summary['report_ok']}",
            "",
            "The original report duplicates scope/form keys with different values. "
            "Those extra rows are not present in the JSON evidence and must not be "
            "cited as measured results.",
            "",
            "## Reference qualification and limits",
            "",
            "The FP64 eager AD chain is the numerical reference; the Richardson finite "
            "difference is a derivative consistency check.  This audit does not compare "
            "SUBOFF drag with experiments and does not establish mesh convergence, "
            "turbulence-model adequacy or engineering usability.  Independent engineering "
            "verification remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", type=Path, help="strictly validate one JSON evidence record")
    parser.add_argument("--audit", action="store_true", help="run mutation, control and report audits")
    parser.add_argument("--json", type=Path, default=ORIGINAL_JSON, help="canonical JSON evidence")
    parser.add_argument("--report", type=Path, default=ORIGINAL_REPORT, help="Markdown report to audit")
    parser.add_argument("--output", type=Path, help="directory for audit artifacts")
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            validation = validate_payload(load_evidence(args.check))
        except EvidenceError as exc:
            print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True))
            return 1
        print(
            json.dumps(
                {
                    "status": "ok",
                    "max_abs_metric_diff": validation["max_abs_metric_diff"],
                    "summary": validation["summary"],
                },
                sort_keys=True,
            )
        )
        return 0
    if not args.audit or args.output is None:
        parser.error("--audit requires --output")
    audit = run_audit(args.json, args.report)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_json(args.output / "results.json", audit)
    _write_json(args.output / "mutation_report.json", audit["mutations"])
    _write_json(args.output / "report_audit.json", audit["report_audit"])
    _write_json(
        args.output / "validation.json",
        {
            "status": "ok",
            "max_abs_metric_diff": audit["validation"]["max_abs_metric_diff"],
            "canonical_json_accepted": audit["summary"]["canonical_json_accepted"],
        },
    )
    (args.output / "README.md").write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps(audit["summary"], sort_keys=True))
    expected = (
        audit["summary"]["legacy_mutation_accepts"] >= 12
        and audit["summary"]["strict_mutation_rejects"] == audit["summary"]["mutation_total"]
        and audit["summary"]["legal_controls_accepted"] == audit["summary"]["legal_control_total"]
        and audit["summary"]["report_row_count_mismatches"] == 2
    )
    return 0 if expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
