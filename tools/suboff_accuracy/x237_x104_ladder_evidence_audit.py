"""Adversarial evidence-contract audit for the X104 C_T(Re) ladder.

The legacy checker rebuilds a report from current source and never validates the
archived JSON.  This module binds the archived report to frozen source hashes,
recomputes all six bare-hull points with Decimal arithmetic, and requires a
canonical whole-report match.  It performs no solver step and no remote work.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Callable

from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14
from tools.suboff_accuracy import x104_ct_re_ladder as x104

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "docs/suboff_accuracy/X237_x104_ladder_evidence_audit.json"
OUT_MD = REPO / "docs/suboff_accuracy/X237_x104_ladder_evidence_audit.md"
PREREG = REPO / "docs/suboff_accuracy/X237_prereg.json"
TARGET_COMMIT = "e3036cf9ffd6b8646b7fb5551965aba459e900ac"
PREREG_CREATED_AT = "2026-12-30T19:16:08.260930+00:00"
KNOT_TO_MPS = Decimal("0.514444")

TARGET_SOURCE_SHA256 = {
    "tools/suboff_accuracy/x104_ct_re_ladder.py": "08dfeef3a752b7144662d92ef7ab32e95edadbeb6cf86c36f8c3f9f5657e50a2",
    "tools/suboff_accuracy/x104_test_ct_re_ladder.py": "a4018abeebb96c4a8c3d6706515f119b27a85f838061971d6388edfe8697e6ed",
    "docs/suboff_accuracy/X104_ct_re_ladder.json": "2704e9a6af93785a9055f342e1e3a9ae3306110cf958bea6d4c293f9c3deb756",
    "docs/suboff_accuracy/X104_ct_re_ladder.md": "7d54e2479795ccd29bf954a2f419aaa4cd95c2b2dbf5078ed3016a2ea7c17b62",
    "src/tensorlbm/suboff_reference_data.py": "dc0c55111a34ce66ec43dbd29a01864011fdebd3ab36308df9bbaed5297fd314",
    "src/tensorlbm/suboff_cad.py": "9e97470f291fa62f1ba1eefc68d6385283f473480ae4f469f5150be8152b832b",
}

MUTATION_SPECS = (
    ("M01_rho_water", ("inputs", "rho_water_kg_m3"), "mul", 1.01),
    ("M02_nu_water", ("inputs", "nu_water_m2_s"), "mul", 1.01),
    ("M03_model_length", ("inputs", "length_m"), "add", 0.1),
    ("M04_wetted_area", ("inputs", "wetted_area_m2"), "add", 0.1),
    ("M05_source_identity", ("inputs", "source"), "set", "unbound.source"),
    ("M06_raw_resistance", ("points", 0, "resistance_n"), "add", 1.0),
    ("M07_raw_speed", ("points", 1, "speed_knots"), "add", 0.1),
    ("M08_derived_speed_mps", ("points", 2, "speed_mps"), "mul", 1.01),
    ("M09_derived_re", ("points", 3, "re"), "mul", 1.01),
    ("M10_derived_cf", ("points", 4, "c_f"), "mul", 1.01),
    ("M11_summary_spread", ("form_factor_stats", "spread_max_minus_min"), "add", 0.01),
    ("M12_anchor_re", ("main_anchor", "re_computed"), "add", 1000.0),
)


class ContractError(ValueError):
    """Raised when evidence violates the frozen X237 contract."""


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO / relative_path).read_bytes()).hexdigest()


def _source_manifest() -> dict[str, str]:
    paths = (
        "tools/suboff_accuracy/x237_x104_ladder_evidence_audit.py",
        "tools/suboff_accuracy/x237_test_x104_ladder_evidence_audit.py",
        "docs/suboff_accuracy/X237_prereg.json",
        *TARGET_SOURCE_SHA256,
    )
    return {relative: _sha256_file(relative) for relative in paths}


def verify_target_sources() -> None:
    for relative_path, expected in TARGET_SOURCE_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ContractError(f"target source hash mismatch: {relative_path}")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_constant(token: str) -> None:
    raise ContractError(f"non-finite JSON constant: {token}")


def _assert_finite_tree(value: Any, path: str = "$") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"non-finite number at {path}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"non-string JSON key at {path}")
            _assert_finite_tree(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite_tree(item, f"{path}[{index}]")
        return
    raise ContractError(f"unsupported JSON value at {path}: {type(value).__name__}")


def load_json_strict(text: str) -> Any:
    value = json.loads(
        text,
        object_pairs_hook=_reject_duplicate_pairs,
        parse_constant=_reject_nonfinite_constant,
    )
    _assert_finite_tree(value)
    return value


def _canonical(value: Any) -> Any:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("number", Decimal(value).normalize())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("non-finite number in canonicalization")
        return ("number", Decimal(str(value)).normalize())
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("null",)
    if isinstance(value, dict):
        return ("dict", tuple((key, _canonical(value[key])) for key in sorted(value)))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canonical(item) for item in value))
    raise ContractError(f"unsupported canonical value: {type(value).__name__}")


def _first_difference(actual: Any, expected: Any, path: str = "$") -> str | None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return path
        if set(actual) != set(expected):
            return f"{path}.keys"
        for key in sorted(expected):
            difference = _first_difference(actual[key], expected[key], f"{path}.{key}")
            if difference is not None:
                return difference
        return None
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return path
        for index, (left, right) in enumerate(zip(actual, expected)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference is not None:
                return difference
        return None
    if _canonical(actual) != _canonical(expected):
        return path
    return None


def _decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise ContractError(f"not a decimal-compatible value: {type(value).__name__}")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ContractError("non-finite decimal value")
    return result


def _relative_error(actual: Decimal, expected: Decimal) -> Decimal:
    scale = abs(expected) if expected != 0 else Decimal(1)
    return abs(actual - expected) / scale


def independent_recompute(report: dict[str, Any]) -> dict[str, Any]:
    """Recompute the six Table 14 points without using X104 arithmetic."""

    inputs = report["inputs"]
    source_points = sorted(
        (point for point in SUBOFF_TOW_TANK_RESISTANCE_TABLE14 if point.hull_type == "bare_hull"),
        key=lambda point: point.speed_knots,
    )
    archived_points = report["points"]
    if len(source_points) != 6 or len(archived_points) != 6:
        raise ContractError("expected six bare-hull Table 14 points")

    rows: list[dict[str, Any]] = []
    max_error = Decimal(0)
    with localcontext() as context:
        context.prec = 60
        rho = _decimal(inputs["rho_water_kg_m3"])
        nu = _decimal(inputs["nu_water_m2_s"])
        length = _decimal(inputs["length_m"])
        area = _decimal(inputs["wetted_area_m2"])
        if min(rho, nu, length, area) <= 0:
            raise ContractError("physical constants must be positive")

        for source, archived in zip(source_points, archived_points):
            speed_kn = _decimal(source.speed_knots)
            resistance = _decimal(source.resistance_n)
            speed_mps = speed_kn * KNOT_TO_MPS
            reynolds = speed_mps * length / nu
            ct = resistance / (Decimal("0.5") * rho * speed_mps * speed_mps * area)
            cf = Decimal("0.075") / ((reynolds.log10() - Decimal(2)) ** 2)
            form_factor = ct / cf
            computed = {
                "speed_knots": speed_kn,
                "resistance_n": resistance,
                "speed_mps": speed_mps,
                "re": reynolds,
                "c_t": ct,
                "c_f": cf,
                "form_factor": form_factor,
            }
            errors: dict[str, str] = {}
            for key, expected in computed.items():
                error = _relative_error(_decimal(archived[key]), expected)
                errors[key] = str(error)
                max_error = max(max_error, error)
            rows.append(
                {
                    "speed_knots": str(speed_kn),
                    "computed": {key: str(value) for key, value in computed.items()},
                    "relative_errors": errors,
                }
            )

        anchor = min(source_points, key=lambda point: abs(point.speed_knots - 5.92))
        anchor_speed = _decimal(anchor.speed_knots) * KNOT_TO_MPS
        anchor_re = anchor_speed * length / nu
        anchor_ct = _decimal(anchor.resistance_n) / (
            Decimal("0.5") * rho * anchor_speed * anchor_speed * area
        )
        anchor_ref = Decimal("0.003142")
        anchor_rel_err_pct = (anchor_ct - anchor_ref) / anchor_ref * Decimal(100)

    if max_error > Decimal("1e-12"):
        raise ContractError(f"independent recomputation error exceeds 1e-12: {max_error}")
    return {
        "method": "60-digit Decimal from repository Table 14 source and canonical physical inputs",
        "n_points": len(rows),
        "max_relative_error": str(max_error),
        "max_relative_error_float": float(max_error),
        "threshold": "1e-12",
        "points": rows,
        "main_anchor": {
            "re": str(anchor_re),
            "c_t": str(anchor_ct),
            "c_t_ref": str(anchor_ref),
            "rel_err_pct": str(anchor_rel_err_pct),
        },
    }


def validate_report(
    report: Any, *, expected: dict[str, Any] | None = None, verify_sources: bool = True
) -> dict[str, Any]:
    if verify_sources:
        verify_target_sources()
    if not isinstance(report, dict):
        raise ContractError("X104 report must be a JSON object")
    _assert_finite_tree(report)
    if expected is None:
        expected = x104.build_report()
    difference = _first_difference(report, expected)
    if difference is not None:
        raise ContractError(f"non-canonical X104 report at {difference}")
    return independent_recompute(report)


def _get_path(report: dict[str, Any], path: tuple[Any, ...]) -> Any:
    value: Any = report
    for key in path:
        value = value[key]
    return value


def _set_path(report: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    parent: Any = report
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value


def build_mutations(base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if base is None:
        base = load_json_strict((REPO / "docs/suboff_accuracy/X104_ct_re_ladder.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for name, path, operation, operand in MUTATION_SPECS:
        mutated = copy.deepcopy(base)
        old = _get_path(mutated, path)
        if operation == "mul":
            new = old * operand
        elif operation == "add":
            new = old + operand
        elif operation == "set":
            new = operand
        else:  # pragma: no cover - frozen table guard
            raise AssertionError(operation)
        _set_path(mutated, path, new)
        rows.append({"name": name, "path": list(path), "operation": operation, "report": mutated})
    return rows


def _legacy_check(report: dict[str, Any]) -> dict[str, Any]:
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        exit_code = x104._check(report)
    return {"exit_code": int(exit_code), "output": captured.getvalue().strip()}


def _strict_outcome(report: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    try:
        validate_report(report, expected=expected)
    except ContractError as exc:
        return {"accepted": False, "error_type": type(exc).__name__, "message": str(exc)}
    return {"accepted": True, "error_type": None, "message": None}


def _reverse_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_keys(item) for item in value]
    return value


def build_legal_controls(base: dict[str, Any]) -> list[dict[str, Any]]:
    compact = json.dumps(base, ensure_ascii=False, separators=(",", ":"))
    sorted_text = json.dumps(base, ensure_ascii=True, sort_keys=True, indent=4)
    reversed_text = json.dumps(_reverse_keys(base), ensure_ascii=False, indent=1)
    exponent_text = json.dumps(base, ensure_ascii=False, indent=2).replace(
        '"c_t_ref": 0.003142', '"c_t_ref": 3.142e-3'
    )
    unicode_text = json.dumps(base, ensure_ascii=True, separators=(", ", ": "))
    trailing_text = json.dumps(base, ensure_ascii=False, indent=2) + "\n\n"
    return [
        {"name": "L01_compact", "text": compact},
        {"name": "L02_sorted_ascii", "text": sorted_text},
        {"name": "L03_reversed_keys", "text": reversed_text},
        {"name": "L04_exponent_number", "text": exponent_text},
        {"name": "L05_unicode_escapes", "text": unicode_text},
        {"name": "L06_trailing_whitespace", "text": trailing_text},
    ]


def run_audit() -> dict[str, Any]:
    verify_target_sources()
    prereg = load_json_strict(PREREG.read_text(encoding="utf-8"))
    if prereg.get("lane") != "X237" or prereg.get("kind") != "audit":
        raise ContractError("invalid X237 preregistration identity")
    canonical = load_json_strict(
        (REPO / "docs/suboff_accuracy/X104_ct_re_ladder.json").read_text(encoding="utf-8")
    )
    expected = x104.build_report()
    recomputation = validate_report(canonical, expected=expected)

    mutations: list[dict[str, Any]] = []
    for case in build_mutations(canonical):
        legacy = _legacy_check(case["report"])
        strict = _strict_outcome(case["report"], expected)
        mutations.append(
            {
                "name": case["name"],
                "path": case["path"],
                "operation": case["operation"],
                "x104": legacy,
                "x104_false_accept": legacy["exit_code"] == 0,
                "x237": strict,
                "x237_rejected": not strict["accepted"],
            }
        )

    legal_controls: list[dict[str, Any]] = []
    for case in build_legal_controls(canonical):
        parsed = load_json_strict(case["text"])
        strict = _strict_outcome(parsed, expected)
        legal_controls.append(
            {
                "name": case["name"],
                "x237": strict,
                "x237_accepted": strict["accepted"],
            }
        )

    summary = {
        "n_mutations": len(mutations),
        "x104_false_accepts": sum(row["x104_false_accept"] for row in mutations),
        "x237_rejections": sum(row["x237_rejected"] for row in mutations),
        "n_legal_controls": len(legal_controls),
        "x237_legal_control_accepts": sum(row["x237_accepted"] for row in legal_controls),
        "independent_points_reproduced": recomputation["n_points"],
        "independent_max_relative_error": recomputation["max_relative_error"],
        "solver_steps": 0,
        "remote_jobs": 0,
        "node_hours": 0.0,
    }
    if summary["x104_false_accepts"] != 12 or summary["x237_rejections"] != 12:
        raise ContractError("predeclared mutation acceptance criteria not met")
    if summary["x237_legal_control_accepts"] != 6:
        raise ContractError("legal-control acceptance criteria not met")

    return {
        "schema": "x237-x104-ladder-evidence-audit/v1",
        "lane": "X237",
        "target": "X104 C_T(Re) ladder evidence contract",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "scope": "deterministic local evidence-contract audit",
        "target_source_sha256": dict(TARGET_SOURCE_SHA256),
        "source_sha256": _source_manifest(),
        "target_hashes_ok": {path: True for path in TARGET_SOURCE_SHA256},
        "independent_recomputation": recomputation,
        "summary": summary,
        "mutations": mutations,
        "legal_controls": legal_controls,
        "findings": [
            {
                "id": "X237-F1",
                "severity": "HIGH",
                "claim": "X104 --check rebuilds from source and does not validate the archived JSON; _check accepts source, raw-field, derived-field, summary, and anchor mutations.",
                "evidence": {"x104_false_accepts": summary["x104_false_accepts"], "n_mutations": 12},
            },
            {
                "id": "X237-F2",
                "severity": "HIGH",
                "claim": "The archived report is not bound to Table 14 source identity or physical-input semantics; coherent single-field changes remain accepted by the legacy checker.",
                "evidence": {"mutations": [row["name"] for row in mutations[:7]]},
            },
            {
                "id": "X237-F3",
                "severity": "MEDIUM",
                "claim": "Derived and summary fields are not independently recomputed by the legacy checker, so stored values can diverge from their defining inputs.",
                "evidence": {"mutations": [row["name"] for row in mutations[7:]]},
            },
            {
                "id": "X237-F4",
                "severity": "INFO",
                "claim": "The canonical six-point arithmetic is independently reproduced from the repository Table 14 source.",
                "evidence": {
                    "n_points": 6,
                    "max_relative_error": recomputation["max_relative_error"],
                },
            },
        ],
        "disposition": "REQUEST_CHANGES_TO_X104_ARCHIVED_EVIDENCE_CHECK_BEFORE_REUSE",
        "limitations": [
            "Same-executor audit; independent external review is pending.",
            "No solver run, stationarity analysis, grid convergence, or physical C_T accuracy claim is made.",
            "The wetted-area value is bound to the frozen analytic-area source hash and canonical report; it is not re-derived by an independent geometry method.",
            "The strict gate is a new-file proposal and does not modify X104.",
        ],
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    recomputation = result["independent_recomputation"]
    lines = [
        "# X237 — X104 C_T(Re) ladder evidence-contract audit",
        "",
        "## 1. Case and frozen criteria",
        "",
        "The target is the archived six-point AFF-1 bare-hull C_T(Re)/(1+k) ladder. "
        "The frozen source is the repository Table 14 transcription; no experimental "
        "value is re-transcribed and no solver is run.",
        "",
        "## 2. Method",
        "",
        "- Pin the X104 implementation, tests, archived JSON/Markdown, Table 14 source, and analytic-area source by SHA-256.",
        "- Rebuild the canonical report and compare the archived object field by field.",
        "- Recompute V, Re, C_T, ITTC-1957 C_F, and (1+k) with 60-digit Decimal arithmetic.",
        "- Apply 12 predeclared single-defect mutations to X104 `_check` and the X237 strict gate.",
        "- Accept six legal controls that change only JSON serialization.",
        "",
        "## 3. Results",
        "",
        f"- X104 false accepts: **{summary['x104_false_accepts']}/{summary['n_mutations']}**.",
        f"- X237 strict rejections: **{summary['x237_rejections']}/{summary['n_mutations']}**.",
        f"- X237 legal-control accepts: **{summary['x237_legal_control_accepts']}/{summary['n_legal_controls']}**.",
        f"- Independent points reproduced: **{summary['independent_points_reproduced']}/6**; "
        f"maximum relative error **{summary['independent_max_relative_error']}** (gate 1e-12).",
        "",
        "| mutation | path | X104 rc | X237 accepted |",
        "|---|---|---:|---:|",
    ]
    for row in result["mutations"]:
        lines.append(
            f"| {row['name']} | `{'.'.join(str(item) for item in row['path'])}` | "
            f"{row['x104']['exit_code']} | {row['x237']['accepted']} |"
        )
    lines.extend(
        [
            "",
            "### Independent anchor recomputation",
            "",
            f"- Re = {recomputation['main_anchor']['re']}",
            f"- C_T = {recomputation['main_anchor']['c_t']}",
            f"- frozen C_T reference = {recomputation['main_anchor']['c_t_ref']}",
            f"- relative difference = {recomputation['main_anchor']['rel_err_pct']}%",
            "",
            "## 4. Findings",
            "",
        ]
    )
    for finding in result["findings"]:
        lines.append(f"- **{finding['severity']} {finding['id']}** — {finding['claim']}")
    lines.extend(
        [
            "",
            "## 5. Limitations and error judgment",
            "",
            "- Same-executor limitation; independent review is pending.",
            "- No physical C_T error against experiment is evaluated; the answer to `<3%` is **not evaluated**, not passed.",
            "- The wetted-area value is source-hash bound but not independently re-derived.",
            "- No solver step, remote job, or node-hour was used.",
            "",
            "## 6. Disposition",
            "",
            f"`{result['disposition']}`",
            "",
            "Reproduce with `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x237_x104_ladder_evidence_audit.py --check`.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_files(json_path: Path, markdown_path: Path) -> dict[str, Any]:
    fresh = run_audit()
    archived = load_json_strict(json_path.read_text(encoding="utf-8"))
    difference = _first_difference(archived, fresh)
    if difference is not None:
        raise ContractError(f"archived X237 evidence differs from fresh audit at {difference}")
    markdown = markdown_path.read_text(encoding="utf-8")
    if markdown != _render_markdown(fresh):
        raise ContractError("Markdown evidence differs from fresh X237 rendering")
    return fresh


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="validate committed evidence")
    args = parser.parse_args(argv)

    if args.write:
        result = run_audit()
        OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(_render_markdown(result), encoding="utf-8")
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0

    result = validate_files(OUT_JSON, OUT_MD)
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
