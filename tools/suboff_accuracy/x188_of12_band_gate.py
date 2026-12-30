#!/usr/bin/env python3
"""X188: independent adversarial audit of the X181 OpenFOAM 12 reference-band artifact.

Recomputes every derived quantity of ``docs/suboff_accuracy/X181_of12_band.json`` from the
frozen repository inputs without importing ``x181_of12_band``; replays 16 predeclared
mutations (8 payload-only type-aliasing, 8 source-consistency) against the old
``--check``/generation path; validates the artifact with an independent type-strict,
identity-checked gate; and emits a corrected companion artifact (H2 ``rel_err_pct``
converted from an unsigned ratio to a signed percentage, stale row source digests
refreshed).  No solver was run and no remote job was submitted.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

LANE = "X188"
SCHEMA_AUDIT = "suboff-x188-of12-band-audit/v1"
SCHEMA_CORRECTED = "suboff-x188-of12-band-corrected/v1"
SCHEMA_ORIGINAL = "suboff-x181-of12-band/v1"

ARTIFACT_REL = "docs/suboff_accuracy/X181_of12_band.json"
AUDIT_REL = "docs/suboff_accuracy/X188_of12_band_audit.json"
CORRECTED_REL = "docs/suboff_accuracy/X188_of12_band_corrected.json"
TOOL_REL = "tools/suboff_accuracy/x181_of12_band.py"
SOURCE_REL = "docs/suboff_accuracy/X181_of12_band_source.json"
LIT_REL = "docs/suboff_accuracy/X02_literature_table.json"
RESULTS_REL = "benchmarks/LBM-SUBOFF-BENCH/results.json"
H2_REL = "docs/suboff_accuracy/H2_archived_reanalysis.json"
SP0_MD_REL = "docs/suboff_accuracy/SP0_state_of_the_art.md"
SP0_ANALYSIS_REL = "docs/suboff_accuracy/SP0_analysis.json"
EXAMPLE_REL = "examples/suboff_experimental_resistance.py"
REGISTRY_REL = "src/tensorlbm/suboff_reference_data.py"

TARGET_COMMIT = "67126b518cfec3f5dbdea63289b47dfdd0ed6466"
FROZEN_CT_REF = 0.003142
FROZEN_F_REF = 87.4
MIN_WARMUP_FLOW_THROUGH = 2.0
MAX_HALF_MEAN_DRIFT_PCT = 2.0
MAX_LINEAR_TREND_PCT = 1.0
MAX_CI95_PCT = 1.0
MIN_SAMPLE_FRACTION = 0.2
RE_IDENTITY_REL_TOL = 1e-9
CD_SUM_ABS_TOL = 2e-9
F_N_ROUNDTRIP_REL_TOL = 1e-4
REL_ERR_PCT_REL_TOL = 1e-9
FLOAT_REL_TOL = 1e-12
FLOAT_ABS_TOL = 1e-15

ORIGINAL_TITLE = (
    "SUBOFF AFF-1 OpenFOAM 12 reference band for the LBM accuracy "
    "campaign: normalization-safe conversion tool and comparison table "
    "(third attempt)"
)
ORIGINAL_LIMITATIONS = [
    "No solver was run and no experimental uncertainty was established for the RANS band.",
    "The RANS and LBM Reynolds numbers differ; no Re correction or direct anchor subtraction is performed.",
    "Only LBM archive rows with analytic_bare_wetted_area normalization use the SP0 canonical C_T basis; other rows retain their archived normalization and are marked non-canonical.",
    "Missing stationarity diagnostics remain WITHHELD; they are not imputed.",
]
RE_POLICY = (
    "RANS records at Re_L != 1.1647e7 are listed in parallel; no direct delta or error "
    "to the LBM anchor is computed."
)
COMPARISON_STATEMENT = (
    "The RANS wet-area C_T band and the archived LBM C_T values are reported side by side "
    "only.  Their Reynolds numbers, solvers, and evidence maturity differ; no validation "
    "verdict is inferred."
)
REL_ERR_DEFINITION = "100 * (C_T - C_T_ref) / C_T_ref (signed)"
REL_ERR_CONVENTION = "signed_percent_of_reference"

CORRECTION_NOTES = [
    "H2 rows: rel_err_pct converted from the source h2_analyze rel_err (unsigned ratio |C_T-C_T_ref|/C_T_ref) to the signed percentage convention shared with the X02 rows.",
    "X02 rows: row source_sha256 refreshed to the current on-disk digest; the X02 archive itself is left unchanged and still carries the historical digest.",
    "Every row carries rel_err_convention so the column unit is explicit.",
]


class GateError(ValueError):
    """Fail-closed validation error."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise GateError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _reject_constant(token: str) -> Any:
    raise GateError(f"non-finite JSON constant: {token}")


def load_json_strict(path: Path) -> Any:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise GateError(f"cannot read {path}: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except GateError:
        raise
    except json.JSONDecodeError as exc:
        raise GateError(f"invalid JSON in {path}: {exc}") from exc


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise GateError(f"{name} must be finite")
    if positive and out <= 0.0:
        raise GateError(f"{name} must be positive")
    return out


def _int_strict(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GateError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise GateError(f"{name} must be >= {minimum}")
    return value


def _bool_strict(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise GateError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def _str_strict(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str or (not allow_empty and not value):
        raise GateError(f"{name} must be a non-empty string")
    return value


def _sha_strict(value: Any, name: str) -> str:
    text = _str_strict(value, name)
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise GateError(f"{name} must be a lowercase SHA-256 digest")
    return text


def _commit_strict(value: Any, name: str) -> str:
    text = _str_strict(value, name)
    if len(text) != 40 or any(c not in "0123456789abcdef" for c in text):
        raise GateError(f"{name} must be a lowercase 40-character git commit")
    return text


def _rel_path_strict(value: Any, name: str) -> str:
    text = _str_strict(value, name)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts:
        raise GateError(f"{name} must stay inside the repository")
    return text


def _ast_assignment_value(tree: ast.Module, name: str) -> ast.AST:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None:
                return node.value
    raise GateError(f"assignment {name} not found")


def _ast_literal(tree: ast.Module, name: str) -> Any:
    node = _ast_assignment_value(tree, name)
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise GateError(f"{name} is not a literal assignment") from exc


def _hardcoded_table14_literal(node: ast.AST) -> list[tuple[Any, ...]]:
    if not isinstance(node, (ast.Tuple, ast.List)) or not node.elts:
        raise GateError("Table 14 registry must be a sequence literal")
    rows: list[tuple[Any, ...]] = []
    for element in node.elts:
        if isinstance(element, ast.Call) and isinstance(element.func, ast.Name):
            if element.func.id != "SuboffTowTankResistancePoint":
                raise GateError("Table 14 registry contains an unsupported call")
            if element.keywords or len(element.args) != 4:
                raise GateError("Table 14 registry row must have four positional fields")
            try:
                rows.append(tuple(ast.literal_eval(arg) for arg in element.args))
            except (ValueError, TypeError, SyntaxError) as exc:
                raise GateError("Table 14 registry contains a non-literal row") from exc
        else:
            raise GateError("Table 14 registry contains a non-call row")
    return rows


def _resolve_pointer(document: Any, pointer: str) -> Any:
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise GateError(f"invalid JSON pointer: {pointer!r}")
    node = document
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            try:
                node = node[int(token)]
            except (ValueError, IndexError) as exc:
                raise GateError(f"JSON pointer not found: {pointer}") from exc
        elif isinstance(node, dict) and token in node:
            node = node[token]
        else:
            raise GateError(f"JSON pointer not found: {pointer}")
    return node


def _close(a: float, b: float, *, rel: float = FLOAT_REL_TOL, abs_tol: float = FLOAT_ABS_TOL) -> bool:
    if a == b:
        return True
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def load_experimental(repo_root: Path) -> dict[str, Any]:
    example = repo_root / EXAMPLE_REL
    registry = repo_root / REGISTRY_REL
    try:
        example_text = example.read_text(encoding="utf-8")
        example_tree = ast.parse(example_text, filename=str(example))
    except (OSError, SyntaxError) as exc:
        raise GateError(f"cannot parse experimental example: {exc}") from exc
    length_m = _finite(_ast_literal(example_tree, "MODEL_LENGTH_M"), "MODEL_LENGTH_M", positive=True)
    knot_to_mps = _finite(_ast_literal(example_tree, "KNOT_TO_MPS"), "KNOT_TO_MPS", positive=True)
    imports_registry = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "tensorlbm.suboff_reference_data"
        and any(alias.name == "SUBOFF_TOW_TANK_RESISTANCE_TABLE14" for alias in node.names)
        for node in example_tree.body
    )
    if not imports_registry:
        raise GateError("experimental example does not import the Table 14 registry")
    try:
        registry_tree = ast.parse(
            registry.read_text(encoding="utf-8"), filename=str(registry)
        )
    except (OSError, SyntaxError) as exc:
        raise GateError(f"cannot parse experimental registry: {exc}") from exc
    table = _hardcoded_table14_literal(
        _ast_assignment_value(registry_tree, "SUBOFF_TOW_TANK_RESISTANCE_TABLE14")
    )
    points: list[dict[str, Any]] = []
    for entry in table:
        hull_type, configuration, speed_knots, resistance_n = entry
        if hull_type != "bare_hull" or configuration != 1:
            continue
        speed_knots = _finite(speed_knots, "speed_knots", positive=True)
        resistance_n = _finite(resistance_n, "resistance_n", positive=True)
        points.append(
            {
                "hull_type": hull_type,
                "configuration": configuration,
                "speed_knots": speed_knots,
                "speed_m_s": speed_knots * knot_to_mps,
                "resistance_n": resistance_n,
            }
        )
    if len(points) != 6:
        raise GateError(f"expected six AFF-1 experimental points, got {len(points)}")
    return {
        "length_m": length_m,
        "knot_to_mps": knot_to_mps,
        "points": points,
        "example_sha256": sha256_file(example),
        "registry_sha256": sha256_file(registry),
    }


def load_sp0(repo_root: Path) -> dict[str, Any]:
    document = repo_root / SP0_MD_REL
    analysis_path = repo_root / SP0_ANALYSIS_REL
    try:
        markdown = document.read_text(encoding="utf-8")
    except OSError as exc:
        raise GateError(f"cannot read SP0 document: {exc}") from exc
    for phrase in ("S_analytic", "C_T=R_T/(0.5 rho V² S_analytic)"):
        if phrase not in markdown:
            raise GateError(f"SP0 document does not state {phrase!r}")
    analysis = load_json_strict(analysis_path)
    normalization = analysis.get("normalization") if isinstance(analysis, dict) else None
    if not isinstance(normalization, dict):
        raise GateError("SP0 analysis is missing normalization")
    definition = _str_strict(normalization.get("canonical_definition"), "SP0.canonical_definition")
    if "C_T = R_T / (0.5 rho V^2 S)" not in definition:
        raise GateError("SP0 canonical definition is inconsistent")
    out = {
        "definition": definition,
        "length_m": _finite(normalization.get("length_m"), "SP0.length_m", positive=True),
        "speed_ms": _finite(normalization.get("speed_ms"), "SP0.speed_ms", positive=True),
        "rho_kg_m3": _finite(normalization.get("rho_kg_m3"), "SP0.rho_kg_m3", positive=True),
        "S_case_m2": _finite(normalization.get("S_case_m2"), "SP0.S_case_m2", positive=True),
        "S_analytic_m2": _finite(
            normalization.get("S_analytic_m2"), "SP0.S_analytic_m2", positive=True
        ),
        "C_T_ref_case": _finite(
            normalization.get("C_T_ref_case"), "SP0.C_T_ref_case", positive=True
        ),
        "C_T_ref_analytic": _finite(
            normalization.get("C_T_ref_analytic"), "SP0.C_T_ref_analytic", positive=True
        ),
        "frozen_gate_reference": _finite(
            normalization.get("frozen_gate_reference"), "SP0.frozen_gate_reference", positive=True
        ),
        "document_sha256": sha256_file(document),
        "analysis_sha256": sha256_file(analysis_path),
    }
    return out


_RAW_REQUIRED = {
    "OpenFOAM Foundation 12": {
        "grid",
        "cells",
        "final_iteration",
        "Cd",
        "reported_reference_deviation_pct",
        "pressure_Cd",
        "viscous_Cd",
    },
    "TensorFVM standalone": {
        "directory",
        "resolution",
        "cells",
        "steps",
        "Cd",
        "pressure_Cd",
        "viscous_Cd",
        "y_plus",
        "F_N",
        "reported_reference_deviation_pct",
    },
}
_VALUE_REQUIRED = {
    "OpenFOAM Foundation 12": {
        "cells",
        "final_iteration",
        "Cd",
        "reported_reference_deviation_pct",
        "pressure_Cd",
        "viscous_Cd",
    },
    "TensorFVM standalone": {
        "cells",
        "steps",
        "Cd",
        "pressure_Cd",
        "viscous_Cd",
        "F_N",
        "reported_reference_deviation_pct",
    },
}
_INT_VALUE_KEYS = {"cells", "final_iteration", "steps"}


def load_source_records(source_path: Path, repo_root: Path) -> dict[str, Any]:
    data = load_json_strict(source_path)
    if not isinstance(data, dict):
        raise GateError("reference source must be an object")
    _str_strict(data.get("schema"), "source.schema")
    source_repo = _str_strict(data.get("source_repo"), "source.source_repo")
    source_commit = _commit_strict(data.get("source_commit"), "source.source_commit")
    records = data.get("records")
    if not isinstance(records, list):
        raise GateError("source.records must be a list")
    counts = {"OpenFOAM Foundation 12": 0, "TensorFVM standalone": 0}
    seen: set[str] = set()
    parsed: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise GateError(f"record {index} must be an object")
        record_id = _str_strict(record.get("record_id"), f"record {index}.record_id")
        if record_id in seen:
            raise GateError(f"duplicate record_id {record_id}")
        seen.add(record_id)
        solver = _str_strict(record.get("solver"), f"{record_id}.solver")
        if solver not in counts:
            raise GateError(f"{record_id} has unsupported solver {solver!r}")
        counts[solver] += 1
        if record.get("source_repo") != source_repo:
            raise GateError(f"{record_id} source_repo mismatch")
        if record.get("source_commit") != source_commit:
            raise GateError(f"{record_id} source_commit mismatch")
        source_rel = _rel_path_strict(record.get("source_path"), f"{record_id}.source_path")
        source_sha = _sha_strict(record.get("source_sha256"), f"{record_id}.source_sha256")
        excerpt = _str_strict(record.get("source_excerpt"), f"{record_id}.source_excerpt")
        excerpt_sha = _sha_strict(
            record.get("source_excerpt_sha256"), f"{record_id}.source_excerpt_sha256"
        )
        if sha256_text(excerpt) != excerpt_sha:
            raise GateError(f"{record_id} source_excerpt digest mismatch")
        raw = record.get("raw")
        values = record.get("values")
        if not isinstance(raw, dict) or not _RAW_REQUIRED[solver].issubset(raw):
            raise GateError(f"{record_id} raw fields are incomplete")
        if not isinstance(values, dict) or not _VALUE_REQUIRED[solver].issubset(values):
            raise GateError(f"{record_id} numeric fields are incomplete")
        parsed_values: dict[str, Any] = {}
        for key in _VALUE_REQUIRED[solver]:
            raw_value = raw[key]
            if type(raw_value) is not str:
                raise GateError(f"{record_id} raw.{key} must be a string")
            if key in _INT_VALUE_KEYS:
                value = _int_strict(values[key], f"{record_id}.values.{key}", minimum=1)
                if int(raw_value.replace(",", "")) != value:
                    raise GateError(f"{record_id} raw/numeric mismatch for {key}")
                parsed_values[key] = value
            else:
                value = _finite(values[key], f"{record_id}.values.{key}")
                if float(raw_value.rstrip("%")) != value:
                    raise GateError(f"{record_id} raw/numeric mismatch for {key}")
                parsed_values[key] = value
        conditions = record.get("operating_conditions")
        if not isinstance(conditions, dict):
            raise GateError(f"{record_id} operating_conditions are required")
        allowed_conditions = {
            "L_m",
            "U_m_s",
            "rho_kg_m3",
            "mu_Pa_s",
            "D_m",
            "Re_L",
            "F_ref_N",
            "Cd_area_definition",
            "force_conversion",
        }
        unknown = set(conditions) - allowed_conditions
        if unknown:
            raise GateError(f"{record_id} operating_conditions has unknown keys {sorted(unknown)}")
        parsed_conditions: dict[str, Any] = {}
        for key in ("L_m", "U_m_s", "rho_kg_m3", "D_m", "Re_L", "F_ref_N"):
            parsed_conditions[key] = _finite(
                conditions.get(key), f"{record_id}.operating_conditions.{key}", positive=True
            )
        if "mu_Pa_s" in conditions:
            parsed_conditions["mu_Pa_s"] = _finite(
                conditions.get("mu_Pa_s"), f"{record_id}.operating_conditions.mu_Pa_s", positive=True
            )
        if "Cd_area_definition" in conditions:
            area_def = _str_strict(
                conditions.get("Cd_area_definition"), f"{record_id}.Cd_area_definition"
            )
            if area_def != "pi*D^2/4":
                raise GateError(f"{record_id} unsupported Cd_area_definition {area_def!r}")
            parsed_conditions["Cd_area_definition"] = area_def
        if "force_conversion" in conditions:
            parsed_conditions["force_conversion"] = _str_strict(
                conditions.get("force_conversion"), f"{record_id}.force_conversion"
            )
        cond_excerpt = _str_strict(
            record.get("operating_conditions_source_excerpt"),
            f"{record_id}.operating_conditions_source_excerpt",
        )
        cond_sha = _sha_strict(
            record.get("operating_conditions_source_excerpt_sha256"),
            f"{record_id}.operating_conditions_source_excerpt_sha256",
        )
        if sha256_text(cond_excerpt) != cond_sha:
            raise GateError(f"{record_id} operating-condition excerpt digest mismatch")
        # Semantic identities the old gate never checked (fail closed).
        if "mu_Pa_s" in parsed_conditions:
            re_implied = (
                parsed_conditions["rho_kg_m3"]
                * parsed_conditions["U_m_s"]
                * parsed_conditions["L_m"]
                / parsed_conditions["mu_Pa_s"]
            )
            re_rel = abs(re_implied - parsed_conditions["Re_L"]) / parsed_conditions["Re_L"]
            if re_rel > RE_IDENTITY_REL_TOL:
                raise GateError(
                    f"{record_id} Re_L inconsistent with rho*U*L/mu: "
                    f"Re_L={parsed_conditions['Re_L']!r}, implied={re_implied!r}, rel={re_rel:.3e}"
                )
        cd_sum = parsed_values["pressure_Cd"] + parsed_values["viscous_Cd"]
        if abs(parsed_values["Cd"] - cd_sum) > CD_SUM_ABS_TOL:
            raise GateError(
                f"{record_id} Cd != pressure_Cd + viscous_Cd: "
                f"{parsed_values['Cd']!r} vs {cd_sum!r}"
            )
        if not math.isclose(
            parsed_conditions["F_ref_N"], FROZEN_F_REF, rel_tol=0.0, abs_tol=0.0
        ):
            raise GateError(
                f"{record_id} F_ref_N={parsed_conditions['F_ref_N']!r} != frozen {FROZEN_F_REF}"
            )
        if solver == "TensorFVM standalone":
            q = 0.5 * parsed_conditions["rho_kg_m3"] * parsed_conditions["U_m_s"] ** 2
            frontal = math.pi * parsed_conditions["D_m"] ** 2 / 4.0
            from_cd = parsed_values["Cd"] * q * frontal
            reported = parsed_values["F_N"]
            rel = abs(reported - from_cd) / abs(from_cd)
            if rel > F_N_ROUNDTRIP_REL_TOL:
                raise GateError(
                    f"{record_id} F_N disagrees with Cd*0.5*rho*U^2*A_ref: rel={rel:.3e}"
                )
        parsed.append(
            {
                "record_id": record_id,
                "solver": solver,
                "source_path": source_rel,
                "source_sha256": source_sha,
                "source_table": record.get("source_table"),
                "source_line": record.get("source_line"),
                "source_excerpt_sha256": excerpt_sha,
                "raw": raw,
                "values": parsed_values,
                "operating_conditions": parsed_conditions,
            }
        )
    if counts != {"OpenFOAM Foundation 12": 4, "TensorFVM standalone": 4}:
        raise GateError(f"source record counts must be 4+4, got {counts}")
    for solver in counts:
        band = [r for r in parsed if r["solver"] == solver]
        reference = band[0]["operating_conditions"]
        for rec in band[1:]:
            if rec["operating_conditions"] != reference:
                raise GateError(
                    f"{rec['record_id']} operating conditions differ inside the {solver} band"
                )
    return {
        "source_repo": source_repo,
        "source_commit": source_commit,
        "records": parsed,
        "source_sha256": sha256_file(source_path),
    }


def _stationarity_category(
    triple: tuple[float | None, float | None, float | None],
    warmup_flow_through: float | None,
    sample_fraction: float | None,
) -> str:
    warmup_fail = (
        warmup_flow_through is not None and warmup_flow_through < MIN_WARMUP_FLOW_THROUGH
    )
    sample_fail = sample_fraction is not None and sample_fraction < MIN_SAMPLE_FRACTION
    if all(value is None for value in triple):
        return "non_stationary" if (warmup_fail or sample_fail) else "withheld"
    if any(value is None for value in triple):
        return "incomplete"
    half, trend, ci95 = triple  # type: ignore[misc]
    ok = (
        half <= MAX_HALF_MEAN_DRIFT_PCT
        and trend <= MAX_LINEAR_TREND_PCT
        and ci95 <= MAX_CI95_PCT
        and not warmup_fail
        and not sample_fail
    )
    return "stationary" if ok else "non_stationary"


def _status_consistent(row_id: str, status: str, category: str) -> bool:
    if category == "withheld":
        return status.upper() == "WITHHELD"
    if category == "non_stationary":
        return status == "未定常" or status.startswith("not_stationary")
    if category == "stationary":
        return status == "stationary"
    return status == "未定常" or status.startswith("not_stationary") or status == "stationary"


def _signed_rel_err_pct(ct: float, ct_ref: float) -> float:
    return (ct - ct_ref) / ct_ref * 100.0


def load_x02_rows(
    repo_root: Path, lit_path: Path, results_path: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    archive = load_json_strict(lit_path)
    if not isinstance(archive, dict):
        raise GateError("X02 archive must be an object")
    rows = archive.get("simulation_rows")
    if not isinstance(rows, list) or not rows:
        raise GateError("X02 archive must contain simulation_rows")
    archive_sha = sha256_file(lit_path)
    resolved_cache: dict[str, Any] = {}
    out: list[dict[str, Any]] = []
    observations: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise GateError(f"X02 row {index} must be an object")
        row_id = _str_strict(row.get("row_id"), f"X02 row {index}.row_id")
        ct = _finite(row.get("C_T"), f"{row_id}.C_T")
        re_l = _finite(row.get("Re"), f"{row_id}.Re", positive=True)
        ct_ref = _finite(row.get("C_T_ref"), f"{row_id}.C_T_ref", positive=True)
        rel_err_pct = _finite(row.get("rel_err_pct"), f"{row_id}.rel_err_pct")
        comparable = _bool_strict(
            row.get("comparable_to_main_anchor"), f"{row_id}.comparable_to_main_anchor"
        )
        normalization_class = _str_strict(
            row.get("normalization_class"), f"{row_id}.normalization_class"
        )
        if ct_ref != FROZEN_CT_REF:
            raise GateError(
                f"{row_id} C_T_ref={ct_ref!r} != frozen AFF-1 reference {FROZEN_CT_REF}"
            )
        expected_rel = _signed_rel_err_pct(ct, ct_ref)
        if abs(rel_err_pct - expected_rel) > max(
            FLOAT_ABS_TOL, REL_ERR_PCT_REL_TOL * max(abs(expected_rel), 1e-30)
        ):
            raise GateError(
                f"{row_id} rel_err_pct={rel_err_pct!r} inconsistent with signed "
                f"(C_T-C_T_ref)/C_T_ref*100 = {expected_rel!r}"
            )
        stationarity = row.get("stationarity")
        if not isinstance(stationarity, dict):
            raise GateError(f"{row_id}.stationarity is required")
        triple_raw = (
            stationarity.get("half_mean_drift_pct"),
            stationarity.get("linear_trend_pct"),
            stationarity.get("ci95_pct"),
        )
        triple: list[float | None] = []
        for key, value in zip(
            ("half_mean_drift_pct", "linear_trend_pct", "ci95_pct"), triple_raw
        ):
            if value is None:
                triple.append(None)
            else:
                triple.append(_finite(value, f"{row_id}.{key}"))
            # cross-check the flat copy when it exists
            if key in row:
                flat = row.get(key)
                if flat is None:
                    if value is not None:
                        raise GateError(f"{row_id}.{key} mismatch between copies")
                else:
                    flat_f = _finite(flat, f"{row_id}.flat.{key}")
                    if value is None or flat_f != value:
                        raise GateError(f"{row_id}.{key} mismatch between copies")
        status = _str_strict(stationarity.get("status"), f"{row_id}.status")
        missing_checks = stationarity.get("missing_checks", [])
        if not isinstance(missing_checks, list) or any(
            type(item) is not str for item in missing_checks
        ):
            raise GateError(f"{row_id}.missing_checks must be a list of strings")
        warmup_ft = row.get("warmup_flow_through")
        sample_fraction = row.get("sample_fraction")
        warmup_val = None if warmup_ft is None else _finite(warmup_ft, f"{row_id}.warmup_flow_through")
        sample_val = (
            None if sample_fraction is None else _finite(sample_fraction, f"{row_id}.sample_fraction")
        )
        category = _stationarity_category(
            (triple[0], triple[1], triple[2]), warmup_val, sample_val
        )
        if not _status_consistent(row_id, status, category):
            raise GateError(
                f"{row_id} stationarity status {status!r} contradicts frozen thresholds "
                f"(category {category!r})"
            )
        source = row.get("source")
        if not isinstance(source, dict):
            raise GateError(f"{row_id}.source is required")
        source_path = _rel_path_strict(source.get("path"), f"{row_id}.source.path")
        source_pointer = source.get("pointer")
        if type(source_pointer) is not str or not source_pointer.startswith("/"):
            raise GateError(f"{row_id}.source.pointer is required")
        source_sha = _sha_strict(source.get("sha256"), f"{row_id}.source.sha256")
        # Independent pointer binding against the current on-disk file.
        source_file = repo_root / source_path
        if not source_file.exists():
            raise GateError(f"{row_id} source file {source_path} is unavailable")
        if source_path not in resolved_cache:
            resolved_cache[source_path] = load_json_strict(source_file)
        archived_value = _resolve_pointer(resolved_cache[source_path], source_pointer)
        archived_ct = _finite(archived_value, f"{row_id}.archived_value")
        if archived_ct != ct:
            raise GateError(
                f"{row_id} C_T={ct!r} does not match archived pointer value {archived_ct!r}"
            )
        actual_sha = sha256_file(source_file)
        if source_sha != actual_sha:
            observations.append(
                f"{row_id}: row source_sha256 {source_sha[:12]}... != current file "
                f"{source_path} digest {actual_sha[:12]}..."
            )
        out.append(
            {
                "row_id": row_id,
                "family": row.get("family"),
                "configuration": row.get("configuration"),
                "C_T": ct,
                "Re": re_l,
                "normalization_class": normalization_class,
                "ct_normalization": row.get("ct_normalization"),
                "sp0_canonical": normalization_class == "analytic_bare_wetted_area",
                "comparable_to_main_anchor": comparable,
                "stationarity": {
                    "half_mean_drift_pct": triple[0],
                    "linear_trend_pct": triple[1],
                    "ci95_pct": triple[2],
                    "status": status,
                    "missing_checks": missing_checks,
                },
                "C_T_ref": ct_ref,
                "rel_err_pct": rel_err_pct,
                "arithmetic_only": True,
                "archive_path": LIT_REL,
                "archive_pointer": f"/simulation_rows/{index}",
                "archive_sha256": archive_sha,
                "source_path": source_path,
                "source_pointer": source_pointer,
                "source_sha256": source_sha,
            }
        )
    return out, observations


def load_h2_rows(h2_path: Path) -> list[dict[str, Any]]:
    archive = load_json_strict(h2_path)
    if not isinstance(archive, dict):
        raise GateError("H2 archive must be an object")
    records = archive.get("records")
    ct_normalization = archive.get("ct_normalization")
    if not isinstance(records, list) or not records:
        raise GateError("H2 archive must contain records")
    _str_strict(ct_normalization, "H2.ct_normalization")
    archive_sha = sha256_file(h2_path)
    out: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise GateError(f"H2 record {index} must be an object")
        run_id = _str_strict(record.get("run_id"), f"H2 record {index}.run_id")
        ct = _finite(record.get("C_T"), f"H2:{run_id}.C_T")
        ct_ref = _finite(record.get("C_T_ref"), f"H2:{run_id}.C_T_ref", positive=True)
        if ct_ref != FROZEN_CT_REF:
            raise GateError(f"H2:{run_id} C_T_ref={ct_ref!r} != frozen {FROZEN_CT_REF}")
        re_l = _finite(record.get("Re"), f"H2:{run_id}.Re", positive=True)
        stationary = _bool_strict(record.get("stationary"), f"H2:{run_id}.stationary")
        complete = _bool_strict(record.get("complete"), f"H2:{run_id}.complete")
        _finite(record.get("L"), f"H2:{run_id}.L", positive=True)
        _finite(record.get("nu_floor"), f"H2:{run_id}.nu_floor", positive=True)
        half = _finite(record.get("split_half_pct"), f"H2:{run_id}.split_half_pct")
        trend = _finite(record.get("trend_pct"), f"H2:{run_id}.trend_pct")
        ci95 = _finite(record.get("ci95_pct"), f"H2:{run_id}.ci95_pct")
        warmup = _finite(record.get("warmup_flow_throughs"), f"H2:{run_id}.warmup_flow_throughs")
        sample_fraction = _finite(
            record.get("sample_window_fraction"), f"H2:{run_id}.sample_window_fraction"
        )
        _finite(record.get("rel_err"), f"H2:{run_id}.rel_err")
        category = _stationarity_category((half, trend, ci95), warmup, sample_fraction)
        expected_stationary = category == "stationary"
        if stationary != expected_stationary:
            raise GateError(
                f"H2:{run_id} stationary={stationary!r} contradicts frozen thresholds"
            )
        category_out = "stationary" if stationary else "not_stationary"
        if not complete:
            category_out += "_incomplete"
        out.append(
            {
                "row_id": f"H2:{run_id}",
                "family": "H2",
                "configuration": f"L={record.get('L')} lu, nu_floor={record.get('nu_floor')}",
                "C_T": ct,
                "Re": re_l,
                "normalization_class": "archived_h2_wetted_area_lu2",
                "ct_normalization": ct_normalization,
                "sp0_canonical": False,
                "comparable_to_main_anchor": False,
                "stationarity": {
                    "half_mean_drift_pct": half,
                    "linear_trend_pct": trend,
                    "ci95_pct": ci95,
                    "status": category_out,
                    "missing_checks": [],
                },
                "C_T_ref": ct_ref,
                "rel_err_pct": _signed_rel_err_pct(ct, ct_ref),
                "arithmetic_only": True,
                "complete": complete,
                "note": record.get("note"),
                "archive_path": H2_REL,
                "archive_pointer": f"/records/{index}",
                "archive_sha256": archive_sha,
                "source_path": H2_REL,
                "source_pointer": f"/records/{index}",
                "source_sha256": archive_sha,
            }
        )
    return out


def force_to_ct(force_n: float, rho: float, speed: float, area: float) -> float:
    return force_n / (0.5 * rho * speed**2 * area)


def build_core(
    repo_root: Path,
    *,
    source_path: Path,
    lit_path: Path,
    results_path: Path,
    h2_path: Path,
    sp0_md_path: Path,
    sp0_analysis_path: Path,
    example_path: Path,
    registry_path: Path,
) -> dict[str, Any]:
    """Recompute every derived block of the reference band from the frozen inputs."""
    if example_path.resolve() != (repo_root / EXAMPLE_REL).resolve():
        raise GateError("experimental example path cannot be overridden")
    experimental = load_experimental(repo_root)
    sp0 = load_sp0(repo_root)
    if not math.isclose(
        experimental["length_m"], sp0["length_m"], rel_tol=0.0, abs_tol=1e-12
    ):
        raise GateError("experimental and SP0 model lengths disagree")
    source = load_source_records(source_path, repo_root)
    x02_rows, x02_observations = load_x02_rows(repo_root, lit_path, results_path)
    h2_rows = load_h2_rows(h2_path)

    rho = sp0["rho_kg_m3"]
    s_analytic = sp0["S_analytic_m2"]
    experimental_anchors = []
    for point in experimental["points"]:
        ct_case = force_to_ct(point["resistance_n"], rho, point["speed_m_s"], sp0["S_case_m2"])
        experimental_anchors.append({**point, "C_T_case_WSA": ct_case})
    if experimental_anchors[0]["C_T_case_WSA"] != sp0["C_T_ref_case"]:
        # allow numerical-tolerance equality only; anything else fails closed
        if not _close(experimental_anchors[0]["C_T_case_WSA"], sp0["C_T_ref_case"], rel=0.0, abs_tol=1e-15):
            raise GateError(
                "experimental anchor does not reproduce SP0 C_T_ref_case: "
                f"{experimental_anchors[0]['C_T_case_WSA']!r} vs {sp0['C_T_ref_case']!r}"
            )

    of12_records: list[dict[str, Any]] = []
    standalone_records: list[dict[str, Any]] = []
    for record in source["records"]:
        conditions = record["operating_conditions"]
        values = record["values"]
        q = 0.5 * conditions["rho_kg_m3"] * conditions["U_m_s"] ** 2
        frontal = math.pi * conditions["D_m"] ** 2 / 4.0
        provenance = {
            "source_repo": source["source_repo"],
            "source_commit": source["source_commit"],
            "source_path": record["source_path"],
            "source_sha256": record["source_sha256"],
            "source_table": record["source_table"],
            "source_line": record["source_line"],
            "source_excerpt_sha256": record["source_excerpt_sha256"],
        }
        if record["solver"] == "OpenFOAM Foundation 12":
            force_n = values["Cd"] * q * frontal
            ct = values["Cd"] * frontal / s_analytic
            of12_records.append(
                {
                    "record_id": record["record_id"],
                    "Re_L": conditions["Re_L"],
                    "re_matches_lbm_main_anchor": None,  # filled after the LBM anchor is known
                    "direct_delta_to_lbm_main_anchor": None,
                    "provenance": provenance,
                    "grid": record["raw"]["grid"],
                    "cells": values["cells"],
                    "final_iteration": values["final_iteration"],
                    "Cd_frontal": values["Cd"],
                    "pressure_Cd_frontal": values["pressure_Cd"],
                    "viscous_Cd_frontal": values["viscous_Cd"],
                    "F_N": force_n,
                    "relative_deviation_from_87_40_N_pct": (force_n / FROZEN_F_REF - 1.0) * 100.0,
                    "C_T_wetted_SP0": ct,
                    "conversion": "C_T = Cd * (pi*D^2/4) / S_analytic",
                }
            )
        else:
            force_n = values["F_N"]
            ct = force_to_ct(force_n, conditions["rho_kg_m3"], conditions["U_m_s"], s_analytic)
            force_from_cd = values["Cd"] * q * frontal
            standalone_records.append(
                {
                    "record_id": record["record_id"],
                    "Re_L": conditions["Re_L"],
                    "re_matches_lbm_main_anchor": None,
                    "direct_delta_to_lbm_main_anchor": None,
                    "provenance": provenance,
                    "directory": record["raw"]["directory"],
                    "resolution": record["raw"]["resolution"],
                    "cells": values["cells"],
                    "steps": values["steps"],
                    "Cd_frontal": values["Cd"],
                    "pressure_Cd_frontal": values["pressure_Cd"],
                    "viscous_Cd_frontal": values["viscous_Cd"],
                    "F_N": force_n,
                    "F_N_recomputed_from_Cd": force_from_cd,
                    "F_N_roundtrip_relative_difference": abs(force_n - force_from_cd)
                    / abs(force_from_cd),
                    "relative_deviation_from_87_40_N_pct": (force_n / FROZEN_F_REF - 1.0) * 100.0,
                    "C_T_wetted_SP0": ct,
                    "conversion": "C_T = F / (0.5*rho*U^2*S_analytic)",
                }
            )

    lbm_rows = x02_rows + h2_rows
    lbm_main = next((r for r in lbm_rows if r["row_id"] == "bench:S0-A1:primary"), None)
    if lbm_main is None:
        raise GateError("LBM main anchor row bench:S0-A1:primary is missing")
    for record in of12_records + standalone_records:
        record["re_matches_lbm_main_anchor"] = math.isclose(
            record["Re_L"], lbm_main["Re"], rel_tol=1e-12, abs_tol=0.0
        )

    def band_summary(records: list[dict[str, Any]]) -> dict[str, float]:
        cts = [row["C_T_wetted_SP0"] for row in records]
        forces = [row["F_N"] for row in records]
        return {
            "C_T_min": min(cts),
            "C_T_max": max(cts),
            "C_T_mean": sum(cts) / len(cts),
            "F_N_min": min(forces),
            "F_N_max": max(forces),
        }

    rec0 = source["records"][0]
    area_def = rec0["operating_conditions"]["Cd_area_definition"]
    d_m = rec0["operating_conditions"]["D_m"]
    inputs = {
        "source_json": {"path": SOURCE_REL, "sha256": source["source_sha256"]},
        "experimental_example": {
            "path": EXAMPLE_REL,
            "sha256": experimental["example_sha256"],
            "imported_registry": REGISTRY_REL,
            "imported_registry_sha256": experimental["registry_sha256"],
        },
        "sp0_document": {"path": SP0_MD_REL, "sha256": sp0["document_sha256"]},
        "sp0_analysis": {"path": SP0_ANALYSIS_REL, "sha256": sp0["analysis_sha256"]},
        "lbm_archive": {"path": LIT_REL, "sha256": sha256_file(lit_path)},
        "lbm_results": {"path": RESULTS_REL, "sha256": sha256_file(results_path)},
        "lbm_h2_archive": {"path": H2_REL, "sha256": sha256_file(h2_path)},
    }
    normalization = {
        "definition": sp0["definition"],
        "length_m": sp0["length_m"],
        "speed_ms": sp0["speed_ms"],
        "rho_kg_m3": sp0["rho_kg_m3"],
        "S_case_m2": sp0["S_case_m2"],
        "S_analytic_m2": sp0["S_analytic_m2"],
        "C_T_ref_case": sp0["C_T_ref_case"],
        "C_T_ref_analytic": sp0["C_T_ref_analytic"],
        "frozen_gate_reference": sp0["frozen_gate_reference"],
        "frontal_area_definition": f"A_ref = {area_def}, D = {d_m} m",
        "re_policy": RE_POLICY,
    }
    comparison = {
        "lbm_main_anchor": {
            "row_id": lbm_main["row_id"],
            "C_T": lbm_main["C_T"],
            "Re": lbm_main["Re"],
            "stationarity": lbm_main["stationarity"],
            "source_path": lbm_main["source_path"],
            "source_pointer": lbm_main["source_pointer"],
        },
        "rans_Re_L": rec0["operating_conditions"]["Re_L"],
        "Re_matches": math.isclose(
            rec0["operating_conditions"]["Re_L"], lbm_main["Re"], rel_tol=1e-12, abs_tol=0.0
        ),
        "direct_error_or_pass_fail": None,
        "statement": COMPARISON_STATEMENT,
    }
    return {
        "inputs": inputs,
        "normalization": normalization,
        "experimental_anchors": experimental_anchors,
        "openfoam12_band": {
            "solver": source["records"][0]["solver"],
            "operating_conditions": source["records"][0]["operating_conditions"],
            "records": of12_records,
            "summary": band_summary(of12_records),
        },
        "standalone_band": {
            "solver": source["records"][-1]["solver"],
            "operating_conditions": source["records"][-1]["operating_conditions"],
            "records": standalone_records,
            "summary": band_summary(standalone_records),
        },
        "lbm_archived_ct": lbm_rows,
        "comparison": comparison,
        "x02_observations": x02_observations,
        "source": source,
        "sp0": sp0,
    }


def _actual_source_sha_map(core: dict[str, Any], repo_root: Path) -> dict[str, str]:
    shas: dict[str, str] = {}
    for row in core["lbm_archived_ct"]:
        path = row["source_path"]
        if path not in shas and (repo_root / path).exists():
            shas[path] = sha256_file(repo_root / path)
    return shas


def build_corrected(core: dict[str, Any], artifact_sha: str, source_shas: dict[str, str]) -> dict[str, Any]:
    rows = []
    for row in core["lbm_archived_ct"]:
        fixed = copy.deepcopy(row)
        fixed["rel_err_convention"] = REL_ERR_CONVENTION
        fixed["source_sha256"] = source_shas.get(row["source_path"], row["source_sha256"])
        rows.append(fixed)
    normalization = dict(core["normalization"])
    normalization["rel_err_pct_definition"] = REL_ERR_DEFINITION
    return {
        "schema": SCHEMA_CORRECTED,
        "lane": LANE,
        "basis": {
            "source_artifact": ARTIFACT_REL,
            "source_artifact_sha256": artifact_sha,
            "source_commit": TARGET_COMMIT,
            "corrections": list(CORRECTION_NOTES),
        },
        "scope": {
            "solver_runs": 0,
            "remote_solver_jobs": 0,
            "physical_validation_verdict": None,
        },
        "inputs": copy.deepcopy(core["inputs"]),
        "normalization": normalization,
        "experimental_anchors": copy.deepcopy(core["experimental_anchors"]),
        "openfoam12_band": copy.deepcopy(core["openfoam12_band"]),
        "standalone_band": copy.deepcopy(core["standalone_band"]),
        "lbm_archived_ct": rows,
        "comparison": copy.deepcopy(core["comparison"]),
        "limitations": list(ORIGINAL_LIMITATIONS)
        + [
            "This corrected companion artifact is derived from the X181 artifact; the X181 artifact itself is left unchanged.",
            "H2 rows report a signed percentage; the unsigned ratio in the H2 archive is |C_T - C_T_ref| / C_T_ref.",
        ],
    }


def _cmp(actual: Any, expected: Any, path: str, violations: list[dict[str, str]]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            violations.append(
                {"code": "TYPE_MISMATCH", "path": path, "detail": f"expected object, got {type(actual).__name__}"}
            )
            return
        for key, exp_value in expected.items():
            if key not in actual:
                violations.append({"code": "MISSING_FIELD", "path": f"{path}/{key}", "detail": "missing"})
            else:
                _cmp(actual[key], exp_value, f"{path}/{key}", violations)
        for key in actual:
            if key not in expected:
                violations.append(
                    {"code": "UNEXPECTED_FIELD", "path": f"{path}/{key}", "detail": "unexpected field"}
                )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            violations.append(
                {"code": "TYPE_MISMATCH", "path": path, "detail": f"expected list, got {type(actual).__name__}"}
            )
            return
        if len(actual) != len(expected):
            violations.append(
                {
                    "code": "VALUE_MISMATCH",
                    "path": path,
                    "detail": f"list length {len(actual)} != {len(expected)}",
                }
            )
            return
        for index, (act_item, exp_item) in enumerate(zip(actual, expected)):
            _cmp(act_item, exp_item, f"{path}/{index}", violations)
        return
    if expected is None:
        if actual is not None:
            violations.append(
                {"code": "VALUE_MISMATCH", "path": path, "detail": f"expected null, got {actual!r}"}
            )
        return
    if isinstance(expected, bool):
        if type(actual) is not bool:
            violations.append(
                {
                    "code": "TYPE_ALIASING",
                    "path": path,
                    "detail": f"expected bool {expected!r}, got {type(actual).__name__} {actual!r}",
                }
            )
        elif actual != expected:
            violations.append(
                {"code": "VALUE_MISMATCH", "path": path, "detail": f"{actual!r} != {expected!r}"}
            )
        return
    if isinstance(expected, int):
        if type(actual) is not int:
            violations.append(
                {
                    "code": "TYPE_ALIASING",
                    "path": path,
                    "detail": f"expected int {expected!r}, got {type(actual).__name__} {actual!r}",
                }
            )
        elif actual != expected:
            violations.append(
                {"code": "VALUE_MISMATCH", "path": path, "detail": f"{actual!r} != {expected!r}"}
            )
        return
    if isinstance(expected, float):
        if type(actual) is not float:
            violations.append(
                {
                    "code": "TYPE_ALIASING",
                    "path": path,
                    "detail": f"expected float {expected!r}, got {type(actual).__name__} {actual!r}",
                }
            )
        elif not _close(actual, expected):
            violations.append(
                {"code": "VALUE_MISMATCH", "path": path, "detail": f"{actual!r} != {expected!r}"}
            )
        return
    if isinstance(expected, str):
        if type(actual) is not str or actual != expected:
            violations.append(
                {"code": "VALUE_MISMATCH", "path": path, "detail": f"{actual!r} != {expected!r}"}
            )
        return
    violations.append(
        {"code": "INTERNAL", "path": path, "detail": f"unsupported expected type {type(expected).__name__}"}
    )


def _expected_original(core: dict[str, Any], source_shas: dict[str, str]) -> dict[str, Any]:
    rows = []
    for row in core["lbm_archived_ct"]:
        exp = copy.deepcopy(row)
        exp["source_sha256"] = source_shas.get(row["source_path"], row["source_sha256"])
        rows.append(exp)
    return {
        "schema": SCHEMA_ORIGINAL,
        "lane": "X181",
        "title": ORIGINAL_TITLE,
        "scope": {
            "solver_runs": 0,
            "remote_solver_jobs": 0,
            "physical_validation_verdict": None,
            "source_root_checked_during_generation": False,
        },
        "inputs": copy.deepcopy(core["inputs"]),
        "normalization": copy.deepcopy(core["normalization"]),
        "experimental_anchors": copy.deepcopy(core["experimental_anchors"]),
        "openfoam12_band": copy.deepcopy(core["openfoam12_band"]),
        "standalone_band": copy.deepcopy(core["standalone_band"]),
        "lbm_archived_ct": rows,
        "comparison": copy.deepcopy(core["comparison"]),
        "limitations": list(ORIGINAL_LIMITATIONS),
    }


def _compare_lbm_rows(
    actual_rows: Any,
    expected_rows: list[dict[str, Any]],
    violations: list[dict[str, str]],
    *,
    corrected: bool,
) -> None:
    if not isinstance(actual_rows, list):
        violations.append(
            {"code": "TYPE_MISMATCH", "path": "/lbm_archived_ct", "detail": "expected list"}
        )
        return
    if len(actual_rows) != len(expected_rows):
        violations.append(
            {
                "code": "VALUE_MISMATCH",
                "path": "/lbm_archived_ct",
                "detail": f"rows {len(actual_rows)} != {len(expected_rows)}",
            }
        )
        return
    for index, (actual, expected) in enumerate(zip(actual_rows, expected_rows)):
        base = f"/lbm_archived_ct/{index}"
        if not isinstance(actual, dict):
            violations.append({"code": "TYPE_MISMATCH", "path": base, "detail": "row must be an object"})
            continue
        a_rest = {k: v for k, v in actual.items() if k not in ("rel_err_pct", "source_sha256")}
        e_rest = {k: v for k, v in expected.items() if k not in ("rel_err_pct", "source_sha256")}
        _cmp(a_rest, e_rest, base, violations)
        rid = expected["row_id"]
        exp_rel = expected["rel_err_pct"]
        act_rel = actual.get("rel_err_pct")
        if rid.startswith("H2:") and not corrected:
            if type(act_rel) is not float or not _close(act_rel, exp_rel):
                violations.append(
                    {
                        "code": "D1_H2_REL_ERR_PCT_UNIT",
                        "path": f"{base}/rel_err_pct",
                        "detail": (
                            f"{rid}: stored={act_rel!r}, expected signed percent={exp_rel!r}"
                        ),
                    }
                )
        else:
            _cmp(act_rel, exp_rel, f"{base}/rel_err_pct", violations)
        exp_sha = expected["source_sha256"]
        act_sha = actual.get("source_sha256")
        if type(act_sha) is not str:
            violations.append(
                {"code": "TYPE_MISMATCH", "path": f"{base}/source_sha256", "detail": "must be a string"}
            )
        elif act_sha != exp_sha:
            violations.append(
                {
                    "code": "D2_ROW_SOURCE_SHA_STALE",
                    "path": f"{base}/source_sha256",
                    "detail": f"{rid}: stored={act_sha[:12]}..., current={exp_sha[:12]}...",
                }
            )


def _source_paths(repo_root: Path, overrides: dict[str, Path] | None = None) -> dict[str, Path]:
    ov = overrides or {}
    return {
        "source_path": Path(ov.get("source", repo_root / SOURCE_REL)),
        "lit_path": Path(ov.get("lbm", repo_root / LIT_REL)),
        "results_path": repo_root / RESULTS_REL,
        "h2_path": Path(ov.get("h2", repo_root / H2_REL)),
        "sp0_md_path": repo_root / SP0_MD_REL,
        "sp0_analysis_path": repo_root / SP0_ANALYSIS_REL,
        "example_path": repo_root / EXAMPLE_REL,
        "registry_path": repo_root / REGISTRY_REL,
    }


def _source_sha_map(core: dict[str, Any], repo_root: Path) -> dict[str, str]:
    shas: dict[str, str] = {}
    for row in core["lbm_archived_ct"]:
        path = row["source_path"]
        if path not in shas and (repo_root / path).exists():
            shas[path] = sha256_file(repo_root / path)
    return shas


def validate_original(
    repo_root: Path,
    artifact: Any,
    *,
    overrides: dict[str, Path] | None = None,
) -> list[dict[str, str]]:
    if not isinstance(artifact, dict):
        return [{"code": "TYPE_MISMATCH", "path": "/", "detail": "artifact must be an object"}]
    try:
        core = build_core(repo_root, **_source_paths(repo_root, overrides))
    except GateError as exc:
        return [{"code": "SOURCE_INVALID", "path": "/sources", "detail": str(exc)}]
    expected = _expected_original(core, _source_sha_map(core, repo_root))
    if overrides:
        mapping = {"source": "source_json", "lbm": "lbm_archive", "h2": "lbm_h2_archive"}
        for key, input_key in mapping.items():
            path = overrides.get(key)
            if path is not None:
                expected["inputs"][input_key]["path"] = str(Path(path))
    violations: list[dict[str, str]] = []
    for key in (
        "schema",
        "lane",
        "title",
        "scope",
        "inputs",
        "normalization",
        "experimental_anchors",
        "openfoam12_band",
        "standalone_band",
        "comparison",
        "limitations",
    ):
        if key not in artifact:
            violations.append({"code": "MISSING_FIELD", "path": f"/{key}", "detail": "missing"})
        else:
            _cmp(artifact[key], expected[key], f"/{key}", violations)
    for key in artifact:
        if key not in expected:
            violations.append(
                {"code": "UNEXPECTED_FIELD", "path": f"/{key}", "detail": "unexpected field"}
            )
    _compare_lbm_rows(artifact.get("lbm_archived_ct"), expected["lbm_archived_ct"], violations, corrected=False)
    return violations


def validate_corrected(repo_root: Path, corrected: Any) -> list[dict[str, str]]:
    if not isinstance(corrected, dict):
        return [{"code": "TYPE_MISMATCH", "path": "/", "detail": "corrected artifact must be an object"}]
    try:
        core = build_core(repo_root, **_source_paths(repo_root))
    except GateError as exc:
        return [{"code": "SOURCE_INVALID", "path": "/sources", "detail": str(exc)}]
    expected = build_corrected(
        core, sha256_file(repo_root / ARTIFACT_REL), _source_sha_map(core, repo_root)
    )
    violations: list[dict[str, str]] = []
    for key in (
        "schema",
        "lane",
        "basis",
        "scope",
        "inputs",
        "normalization",
        "experimental_anchors",
        "openfoam12_band",
        "standalone_band",
        "comparison",
        "limitations",
    ):
        if key not in corrected:
            violations.append({"code": "MISSING_FIELD", "path": f"/{key}", "detail": "missing"})
        else:
            _cmp(corrected[key], expected[key], f"/{key}", violations)
    for key in corrected:
        if key not in expected:
            violations.append(
                {"code": "UNEXPECTED_FIELD", "path": f"/{key}", "detail": "unexpected field"}
            )
    _compare_lbm_rows(
        corrected.get("lbm_archived_ct"), expected["lbm_archived_ct"], violations, corrected=True
    )
    return violations


def _alias_mutations() -> list[tuple[str, str, Callable[[dict[str, Any]], None]]]:
    return [
        (
            "A1",
            "scope.solver_runs 0 (int) -> 0.0 (float)",
            lambda a: a["scope"].__setitem__("solver_runs", 0.0),
        ),
        (
            "A2",
            "scope.remote_solver_jobs 0 (int) -> 0.0 (float)",
            lambda a: a["scope"].__setitem__("remote_solver_jobs", 0.0),
        ),
        (
            "A3",
            "scope.source_root_checked_during_generation false (bool) -> 0.0 (float)",
            lambda a: a["scope"].__setitem__("source_root_checked_during_generation", 0.0),
        ),
        (
            "A4",
            "comparison.Re_matches false (bool) -> 0 (int)",
            lambda a: a["comparison"].__setitem__("Re_matches", 0),
        ),
        (
            "A5",
            "openfoam12_band.records[0].cells 382279 (int) -> 382279.0 (float)",
            lambda a: a["openfoam12_band"]["records"][0].__setitem__("cells", 382279.0),
        ),
        (
            "A6",
            "openfoam12_band.records[0].final_iteration 800 (int) -> 800.0 (float)",
            lambda a: a["openfoam12_band"]["records"][0].__setitem__("final_iteration", 800.0),
        ),
        (
            "A7",
            "lbm_archived_ct[0].sp0_canonical true (bool) -> 1 (int)",
            lambda a: a["lbm_archived_ct"][0].__setitem__("sp0_canonical", 1),
        ),
        (
            "A8",
            "lbm_archived_ct[0].comparable_to_main_anchor true (bool) -> 1 (int)",
            lambda a: a["lbm_archived_ct"][0].__setitem__("comparable_to_main_anchor", 1),
        ),
    ]


def _find_row(rows: list[dict[str, Any]], row_id: str) -> dict[str, Any]:
    for row in rows:
        if row.get("row_id") == row_id:
            return row
    raise GateError(f"row {row_id} not found")


def _semantic_mutations() -> list[tuple[str, str, str, Callable[[dict[str, Any]], None]]]:
    def m1(data: dict[str, Any]) -> None:
        for record in data["records"]:
            record["operating_conditions"]["Re_L"] = 13000000.0

    def m2(data: dict[str, Any]) -> None:
        record = data["records"][0]
        new_cd = record["values"]["Cd"] + 1e-4
        record["values"]["Cd"] = new_cd
        record["raw"]["Cd"] = repr(new_cd)

    def m3(data: dict[str, Any]) -> None:
        data["records"][0]["rel_err"] = 999.0

    def m4(data: dict[str, Any]) -> None:
        _find_row(data["simulation_rows"], "bench:S0-A3:primary")["comparable_to_main_anchor"] = "false"

    def m5(data: dict[str, Any]) -> None:
        _find_row(data["simulation_rows"], "bench:S0-A1:primary")["stationarity"]["status"] = "stationary"

    def m6(data: dict[str, Any]) -> None:
        data["records"][1]["operating_conditions"]["D_m"] = 0.5588

    def m7(data: dict[str, Any]) -> None:
        record = data["records"][4]
        new_f = record["values"]["F_N"] * 1.1
        record["values"]["F_N"] = new_f
        record["raw"]["F_N"] = repr(new_f)

    def m8(data: dict[str, Any]) -> None:
        _find_row(data["simulation_rows"], "bench:S0-A1:primary")["C_T_ref"] = 0.003667

    return [
        ("S1", "source: all 8 records Re_L -> 13000000 (breaks Re = rho*U*L/mu identity)", "source", m1),
        ("S2", "source: record 0 Cd +1e-4 (breaks Cd = pressure_Cd + viscous_Cd)", "source", m2),
        ("S3", "H2: record 0 rel_err -> 999.0 (inconsistent with C_T / C_T_ref)", "h2", m3),
        ("S4", "X02: bench:S0-A3:primary comparable_to_main_anchor false -> string \"false\"", "lbm", m4),
        ("S5", "X02: bench:S0-A1:primary stationarity.status -> \"stationary\" while triple violates thresholds", "lbm", m5),
        ("S6", "source: record 1 operating_conditions.D_m -> 0.5588 (conditions differ inside band)", "source", m6),
        ("S7", "source: standalone record 4 F_N +10% (raw+value; breaks Cd*q*A roundtrip)", "source", m7),
        ("S8", "X02: bench:S0-A1:primary C_T_ref -> 0.003667 (mixes in AFF-8 reference)", "lbm", m8),
    ]


def _run_old_tool(repo_root: Path, argv: list[str]) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(repo_root / TOOL_REL), *argv],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    return proc.returncode


def run_mutation_matrix(repo_root: Path) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="x188_gate_"))
    try:
        artifact = load_json_strict(repo_root / ARTIFACT_REL)
        aliasing: list[dict[str, Any]] = []
        for mid, description, mutate in _alias_mutations():
            mutated = copy.deepcopy(artifact)
            mutate(mutated)
            out = tmp / f"{mid}_artifact.json"
            out.write_text(json.dumps(mutated, ensure_ascii=False, indent=2), encoding="utf-8")
            old_rc = _run_old_tool(repo_root, ["--check", "--output", str(out)])
            violations = validate_original(repo_root, mutated)
            aliasing.append(
                {
                    "id": mid,
                    "mutation": description,
                    "old_gate_rc": old_rc,
                    "old_gate_accepted": old_rc == 0,
                    "strict_accepted": len(violations) == 0,
                    "strict_violation_codes": sorted({v["code"] for v in violations}),
                }
            )
        semantic: list[dict[str, Any]] = []
        for mid, description, kind, mutate in _semantic_mutations():
            base = {"source": SOURCE_REL, "lbm": LIT_REL, "h2": H2_REL}[kind]
            mutated_input = load_json_strict(repo_root / base)
            mutate(mutated_input)
            input_path = tmp / f"{mid}_input.json"
            input_path.write_text(json.dumps(mutated_input, ensure_ascii=False), encoding="utf-8")
            out = tmp / f"{mid}_artifact.json"
            flag = {"source": "--source", "lbm": "--lbm-archive", "h2": "--lbm-h2-archive"}[kind]
            old_rc = _run_old_tool(repo_root, [flag, str(input_path), "--output", str(out)])
            accepted = old_rc == 0 and out.exists()
            violations: list[dict[str, str]] = []
            if accepted:
                generated = load_json_strict(out)
                violations = validate_original(repo_root, generated, overrides={kind: input_path})
            semantic.append(
                {
                    "id": mid,
                    "mutation": description,
                    "input_kind": kind,
                    "old_gate_rc": old_rc,
                    "old_gate_accepted": accepted,
                    "strict_accepted": accepted and len(violations) == 0,
                    "strict_violation_codes": sorted({v["code"] for v in violations}),
                }
            )
        return {"aliasing": aliasing, "semantic": semantic}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _collect_rel_diffs(actual: Any, expected: Any, out: list[float]) -> None:
    if isinstance(expected, dict):
        if isinstance(actual, dict):
            for key, exp_value in expected.items():
                if key in actual:
                    _collect_rel_diffs(actual[key], exp_value, out)
        return
    if isinstance(expected, list):
        if isinstance(actual, list) and len(actual) == len(expected):
            for act_item, exp_item in zip(actual, expected):
                _collect_rel_diffs(act_item, exp_item, out)
        return
    if expected is None or isinstance(expected, (bool, str)):
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(actual, bool):
            return
        act = float(actual)
        exp = float(expected)
        if exp == 0.0 and act == 0.0:
            out.append(0.0)
        else:
            denom = max(abs(act), abs(exp))
            out.append(abs(act - exp) / denom if denom else 0.0)


def _recompute_blocks(
    artifact: dict[str, Any], core: dict[str, Any], source_shas: dict[str, str]
) -> dict[str, float]:
    expected = _expected_original(core, source_shas)

    def max_diff(actual: Any, exp: Any) -> float:
        values: list[float] = []
        _collect_rel_diffs(actual, exp, values)
        return max(values) if values else 0.0

    def strip(rows: Any) -> Any:
        if not isinstance(rows, list):
            return rows
        return [
            {k: v for k, v in row.items() if k not in ("rel_err_pct", "source_sha256")}
            if isinstance(row, dict)
            else row
            for row in rows
        ]

    return {
        "experimental_anchors": max_diff(artifact.get("experimental_anchors"), expected["experimental_anchors"]),
        "openfoam12_band": max_diff(artifact.get("openfoam12_band"), expected["openfoam12_band"]),
        "standalone_band": max_diff(artifact.get("standalone_band"), expected["standalone_band"]),
        "comparison": max_diff(artifact.get("comparison"), expected["comparison"]),
        "normalization": max_diff(artifact.get("normalization"), expected["normalization"]),
        "lbm_archived_ct_excluding_D1_D2": max_diff(
            strip(artifact.get("lbm_archived_ct")), strip(expected["lbm_archived_ct"])
        ),
    }


def _controls(corrected: dict[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    reserialized = json.loads(json.dumps(corrected, ensure_ascii=False, sort_keys=True))
    v1 = validate_corrected(repo_root, reserialized)
    controls.append(
        {
            "id": "C1",
            "description": "key-sorted re-serialization of the corrected artifact",
            "accepted": len(v1) == 0,
            "n_violations": len(v1),
        }
    )

    def jitter(node: Any) -> Any:
        if isinstance(node, dict):
            return {key: jitter(value) for key, value in node.items()}
        if isinstance(node, list):
            return [jitter(value) for value in node]
        if isinstance(node, float) and node != 0.0:
            return node * (1.0 + 1e-13)
        return node

    jittered = jitter(corrected)
    v2 = validate_corrected(repo_root, jittered)
    controls.append(
        {
            "id": "C2",
            "description": "all non-zero floats perturbed by +1e-13 relative",
            "accepted": len(v2) == 0,
            "n_violations": len(v2),
        }
    )
    core = build_core(repo_root, **_source_paths(repo_root))
    regenerated = build_corrected(
        core, sha256_file(repo_root / ARTIFACT_REL), _source_sha_map(core, repo_root)
    )
    v3 = validate_corrected(repo_root, regenerated)
    identical = json.dumps(regenerated, sort_keys=True) == json.dumps(corrected, sort_keys=True)
    controls.append(
        {
            "id": "C3",
            "description": "deterministic regeneration from the frozen inputs",
            "accepted": len(v3) == 0 and identical,
            "n_violations": len(v3),
        }
    )
    return controls


def build_audit(repo_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    artifact_path = repo_root / ARTIFACT_REL
    artifact = load_json_strict(artifact_path)
    core = build_core(repo_root, **_source_paths(repo_root))
    source_shas = _source_sha_map(core, repo_root)
    blocks = _recompute_blocks(artifact, core, source_shas)
    max_rel_diff = max(blocks.values())
    violations_orig = validate_original(repo_root, artifact)
    corrected = build_corrected(core, sha256_file(artifact_path), source_shas)
    violations_corr = validate_corrected(repo_root, corrected)
    code_counts: dict[str, int] = {}
    for violation in violations_orig:
        code = violation["code"]
        code_counts[code] = code_counts.get(code, 0) + 1

    h2_archive = load_json_strict(repo_root / H2_REL)
    h2_rel_by_run = {record["run_id"]: record.get("rel_err") for record in h2_archive["records"]}
    artifact_rows = {row["row_id"]: row for row in artifact["lbm_archived_ct"]}
    d1_rows: list[dict[str, Any]] = []
    for row in core["lbm_archived_ct"]:
        if not row["row_id"].startswith("H2:"):
            continue
        run_id = row["row_id"][3:]
        stored = artifact_rows[row["row_id"]]["rel_err_pct"]
        expected = row["rel_err_pct"]
        ratio = expected / stored if stored else None
        d1_rows.append(
            {
                "row_id": row["row_id"],
                "C_T": row["C_T"],
                "C_T_ref": row["C_T_ref"],
                "stored_rel_err_pct": stored,
                "h2_archive_rel_err": h2_rel_by_run.get(run_id),
                "unsigned_ratio_recomputed": abs(row["C_T"] - row["C_T_ref"]) / row["C_T_ref"],
                "corrected_signed_rel_err_pct": expected,
                "factor_corrected_over_stored": ratio,
                "sign_lost": bool(stored > 0 and expected < 0),
            }
        )
    d2_rows: list[dict[str, Any]] = []
    for row in artifact["lbm_archived_ct"]:
        current = source_shas.get(row["source_path"])
        if current is not None and row.get("source_sha256") != current:
            d2_rows.append(
                {
                    "row_id": row["row_id"],
                    "source_path": row["source_path"],
                    "stored_sha256": row.get("source_sha256"),
                    "current_sha256": current,
                }
            )

    replay = run_mutation_matrix(repo_root)
    controls = _controls(corrected, repo_root)
    all_mutations = replay["aliasing"] + replay["semantic"]

    fix_line = None
    tool_lines = (repo_root / TOOL_REL).read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(tool_lines, start=1):
        if 'rel_err_pct": record.get("rel_err")' in line:
            fix_line = index
            fix_before = line
            break
    if fix_line is None:
        raise GateError("cannot locate the H2 rel_err_pct assignment in the audited tool")

    payload = {
        "schema": SCHEMA_AUDIT,
        "lane": LANE,
        "target": {
            "artifact": ARTIFACT_REL,
            "artifact_sha256": sha256_file(artifact_path),
            "tool": TOOL_REL,
            "tool_sha256": sha256_file(repo_root / TOOL_REL),
            "commit": TARGET_COMMIT,
            "source_json_sha256": sha256_file(repo_root / SOURCE_REL),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "container_only": True,
            "physical_validation_verdict": None,
        },
        "independent_recompute": {
            "blocks_max_rel_diff": blocks,
            "max_rel_diff": max_rel_diff,
            "n_experimental_anchors": len(core["experimental_anchors"]),
            "n_openfoam12_records": len(core["openfoam12_band"]["records"]),
            "n_standalone_records": len(core["standalone_band"]["records"]),
            "n_lbm_rows": len(core["lbm_archived_ct"]),
            "n_x02_rows": len(core["lbm_archived_ct"]) - len(d1_rows),
            "x02_pointer_bindings_checked": len(core["lbm_archived_ct"]) - len(d1_rows),
            "x02_row_source_digest_mismatches": len(d2_rows),
            "x02_observations": core["x02_observations"],
        },
        "defect_D1": {
            "description": (
                "H2 rows carry h2_analyze rel_err = |C_T - C_T_ref| / C_T_ref (unsigned ratio) "
                "in the rel_err_pct column shared with X02 rows (signed percent)."
            ),
            "rows": d1_rows,
            "n_rows": len(d1_rows),
            "n_factor_100": sum(
                1
                for row in d1_rows
                if row["factor_corrected_over_stored"] is not None
                and _close(abs(row["factor_corrected_over_stored"]), 100.0, rel=1e-9, abs_tol=0.0)
            ),
            "n_sign_lost": sum(1 for row in d1_rows if row["sign_lost"]),
        },
        "defect_D2": {
            "description": (
                "X02 rows inherit a row-level source_sha256 that no longer matches the current "
                "on-disk source file; the audited tool never recomputes row source digests."
            ),
            "rows": d2_rows,
            "n_rows": len(d2_rows),
            "n_rows_total": len(core["lbm_archived_ct"]) - len(d1_rows),
        },
        "old_gate_replay": {
            "aliasing": replay["aliasing"],
            "semantic": replay["semantic"],
            "n_mutations": len(all_mutations),
            "n_old_gate_accepted": sum(1 for m in all_mutations if m["old_gate_accepted"]),
            "n_strict_rejected": sum(1 for m in all_mutations if not m["strict_accepted"]),
        },
        "strict_gate": {
            "canonical_original": {
                "accepted": len(violations_orig) == 0,
                "n_violations": len(violations_orig),
                "code_counts": code_counts,
                "violations": violations_orig[:60],
            },
            "corrected": {
                "accepted": len(violations_corr) == 0,
                "n_violations": len(violations_corr),
                "violations": violations_corr[:20],
            },
            "controls": controls,
        },
        "fix_proposal": {
            "file": TOOL_REL,
            "line": fix_line,
            "before": fix_before,
            "after": "                \"rel_err_pct\": (ct - 0.003142) / 0.003142 * 100.0,  # signed percent, matches X02 rows",
            "note": (
                "Convert the H2 ratio to the signed percent convention and assert the value "
                "against (ct - C_T_ref) / C_T_ref * 100.0 before emitting the row."
            ),
        },
        "limitations": [
            "Same repository and same executor; no second model has reviewed this audit.",
            "The independent recompute shares the repository inputs and the frozen protocol thresholds.",
            "The audited tool's --source-root option was not exercised (the external source tree is unavailable).",
            "No solver was run; no physical C_T accuracy or experimental comparison is claimed.",
            "The corrected artifact is a companion file; the X181 artifact is left unchanged.",
        ],
    }
    return payload, corrected


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        f"recompute max_rel_diff={payload['independent_recompute']['max_rel_diff']:.3e}",
        f"D1 H2 rel_err_pct: {payload['defect_D1']['n_factor_100']}/{payload['defect_D1']['n_rows']} at 100x, sign lost {payload['defect_D1']['n_sign_lost']}",
        f"D2 stale row source digests: {payload['defect_D2']['n_rows']}/{payload['defect_D2']['n_rows_total']}",
        f"old gate accepted {payload['old_gate_replay']['n_old_gate_accepted']}/{payload['old_gate_replay']['n_mutations']}",
        f"strict gate rejected {payload['old_gate_replay']['n_strict_rejected']}/{payload['old_gate_replay']['n_mutations']}",
        f"canonical original accepted={payload['strict_gate']['canonical_original']['accepted']} violations={payload['strict_gate']['canonical_original']['n_violations']} codes={payload['strict_gate']['canonical_original']['code_counts']}",
        f"corrected accepted={payload['strict_gate']['corrected']['accepted']} violations={payload['strict_gate']['corrected']['n_violations']}",
        "controls " + ", ".join(f"{c['id']}={c['accepted']}" for c in payload["strict_gate"]["controls"]),
    ]
    return "\n".join(lines)


def check(repo_root: Path) -> int:
    payload, corrected = build_audit(repo_root)
    errors: list[str] = []
    audit_path = repo_root / AUDIT_REL
    corrected_path = repo_root / CORRECTED_REL
    if not audit_path.exists():
        errors.append("committed audit JSON is missing")
    else:
        stored = json.loads(audit_path.read_text(encoding="utf-8"))
        if json.dumps(stored, sort_keys=True, ensure_ascii=False) != json.dumps(
            payload, sort_keys=True, ensure_ascii=False
        ):
            errors.append("committed audit JSON differs from the regenerated audit payload")
    if not corrected_path.exists():
        errors.append("committed corrected artifact is missing")
    else:
        stored_corrected = load_json_strict(corrected_path)
        diffs: list[dict[str, str]] = []
        _cmp(stored_corrected, corrected, "/", diffs)
        if diffs:
            errors.append(f"committed corrected artifact differs ({len(diffs)} diffs)")
        vc = validate_corrected(repo_root, stored_corrected)
        if vc:
            errors.append(f"committed corrected artifact rejected by strict gate ({len(vc)})")
    if payload["old_gate_replay"]["n_old_gate_accepted"] != 16:
        errors.append(f"old gate accepted {payload['old_gate_replay']['n_old_gate_accepted']}/16")
    if payload["old_gate_replay"]["n_strict_rejected"] != 16:
        errors.append(f"strict gate rejected {payload['old_gate_replay']['n_strict_rejected']}/16")
    if payload["strict_gate"]["canonical_original"]["accepted"]:
        errors.append("canonical original artifact was accepted by the strict gate")
    if not payload["strict_gate"]["corrected"]["accepted"]:
        errors.append("corrected artifact rejected by the strict gate")
    if not all(control["accepted"] for control in payload["strict_gate"]["controls"]):
        errors.append("a legal control was rejected by the strict gate")
    if errors:
        for message in errors:
            print(f"CHECK-FAIL — {message}")
        return 2
    print(render_summary(payload))
    print(f"CHECK-OK — {AUDIT_REL} and {CORRECTED_REL} regenerate identically")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="regenerate the audit and corrected artifacts")
    parser.add_argument("--check", action="store_true", help="regenerate and compare against the committed evidence")
    parser.add_argument("--validate", default=None, help="validate an artifact path with the strict gate")
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        if args.audit:
            payload, corrected = build_audit(repo_root)
            (repo_root / AUDIT_REL).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (repo_root / CORRECTED_REL).write_text(
                json.dumps(corrected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(render_summary(payload))
            print(f"DONE — wrote {AUDIT_REL} and {CORRECTED_REL}")
            return 0
        if args.check:
            return check(repo_root)
        if args.validate:
            artifact = load_json_strict(Path(args.validate))
            violations = validate_original(repo_root, artifact)
            for violation in violations[:20]:
                print(f"VIOLATION — {violation['code']} {violation['path']}: {violation['detail']}")
            print(f"strict gate accepted={not violations} violations={len(violations)}")
            return 0 if not violations else 2
        parser.print_help()
        return 0
    except GateError as exc:
        print(f"HONEST-FAIL — {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
