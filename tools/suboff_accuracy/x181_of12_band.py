#!/usr/bin/env python3
"""Build a normalization-safe SUBOFF OpenFOAM 12 reference band.

The tool consumes verbatim source records, the experimental transcription
imported by ``examples/suboff_experimental_resistance.py``, and the SP0
normalization definition.  It does not run a solver and does not declare a
physical validation verdict.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-x181-of12-band/v1"
SOURCE_SCHEMA = "suboff-x181-of12-source/v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class BandError(ValueError):
    """Raised when an input is incomplete, inconsistent, or unverifiable."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise BandError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except BandError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise BandError(f"cannot read JSON {path}: {exc}") from exc


def _finite_number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BandError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise BandError(f"{name} must be finite")
    if positive and out <= 0.0:
        raise BandError(f"{name} must be positive")
    return out


def _validate_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise BandError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _validate_commit(value: Any, name: str) -> str:
    if not isinstance(value, str) or not COMMIT_RE.fullmatch(value):
        raise BandError(f"{name} must be a lowercase 40-character git commit")
    return value


def _safe_relative_path(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BandError(f"{name} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise BandError(f"{name} must stay inside the source repository")
    return value


def _resolve_pointer(document: Any, pointer: str) -> Any:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise BandError(f"invalid JSON pointer: {pointer}")
    node = document
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            try:
                node = node[int(token)]
            except (ValueError, IndexError) as exc:
                raise BandError(f"JSON pointer not found: {pointer}") from exc
        elif isinstance(node, dict) and token in node:
            node = node[token]
        else:
            raise BandError(f"JSON pointer not found: {pointer}")
    return node


def validate_source_json(data: Any, source_root: Path | None = None) -> list[dict[str, Any]]:
    """Validate source provenance and return records or fail closed."""
    if not isinstance(data, dict) or data.get("schema") != SOURCE_SCHEMA:
        raise BandError(f"source schema must be {SOURCE_SCHEMA}")
    if data.get("source_repo") != "TensorFVM":
        raise BandError("source_repo must be TensorFVM")
    _validate_commit(data.get("source_commit"), "source_commit")
    records = data.get("records")
    if not isinstance(records, list) or not records:
        raise BandError("source records must be a non-empty list")

    required_raw = {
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
    required_values = {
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
    seen_ids: set[str] = set()
    counts = {"OpenFOAM Foundation 12": 0, "TensorFVM standalone": 0}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise BandError(f"record {index} must be an object")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id or record_id in seen_ids:
            raise BandError(f"record {index} has a missing or duplicate record_id")
        seen_ids.add(record_id)
        solver = record.get("solver")
        if solver not in counts:
            raise BandError(f"record {record_id} has unsupported solver")
        counts[solver] += 1
        if record.get("source_repo") != data["source_repo"]:
            raise BandError(f"record {record_id} source_repo mismatch")
        if record.get("source_commit") != data["source_commit"]:
            raise BandError(f"record {record_id} source_commit mismatch")
        source_path = _safe_relative_path(record.get("source_path"), f"{record_id}.source_path")
        source_hash = _validate_sha256(record.get("source_sha256"), f"{record_id}.source_sha256")
        excerpt = record.get("source_excerpt")
        if not isinstance(excerpt, str) or not excerpt:
            raise BandError(f"record {record_id} source_excerpt is required")
        excerpt_hash = _validate_sha256(
            record.get("source_excerpt_sha256"), f"{record_id}.source_excerpt_sha256"
        )
        if _sha256_text(excerpt) != excerpt_hash:
            raise BandError(f"record {record_id} source_excerpt SHA-256 mismatch")
        raw = record.get("raw")
        values = record.get("values")
        if not isinstance(raw, dict) or not required_raw[solver].issubset(raw):
            raise BandError(f"record {record_id} raw fields are incomplete")
        if not isinstance(values, dict) or not required_values[solver].issubset(values):
            raise BandError(f"record {record_id} numeric fields are incomplete")
        for key in required_values[solver]:
            if key in {"cells", "final_iteration", "steps"}:
                if isinstance(values[key], bool) or not isinstance(values[key], int):
                    raise BandError(f"record {record_id} values.{key} must be an integer")
            else:
                _finite_number(values[key], f"record {record_id} values.{key}")
        # Raw strings are the transcription of record.  Parsing them must
        # reproduce the numeric fields exactly, not merely within a tolerance.
        for key in required_values[solver]:
            raw_value = raw[key]
            if not isinstance(raw_value, str):
                raise BandError(f"record {record_id} raw.{key} must be a string")
            if key in {"cells", "final_iteration", "steps"}:
                parsed = int(raw_value.replace(",", ""))
            else:
                parsed = float(raw_value.rstrip("%"))
            if parsed != values[key]:
                raise BandError(f"record {record_id} raw/numeric mismatch for {key}")
        conditions = record.get("operating_conditions")
        if not isinstance(conditions, dict):
            raise BandError(f"record {record_id} operating_conditions are required")
        for key in ("L_m", "U_m_s", "rho_kg_m3", "D_m", "Re_L", "F_ref_N"):
            _finite_number(conditions.get(key), f"record {record_id} operating_conditions.{key}", positive=True)
        conditions_excerpt = record.get("operating_conditions_source_excerpt")
        if not isinstance(conditions_excerpt, str) or not conditions_excerpt:
            raise BandError(f"record {record_id} operating-condition excerpt is required")
        conditions_hash = _validate_sha256(
            record.get("operating_conditions_source_excerpt_sha256"),
            f"record {record_id}.operating_conditions_source_excerpt_sha256",
        )
        if _sha256_text(conditions_excerpt) != conditions_hash:
            raise BandError(f"record {record_id} operating-condition excerpt SHA-256 mismatch")
        if source_root is not None:
            source_file = source_root / source_path
            try:
                source_bytes = source_file.read_bytes()
            except OSError as exc:
                raise BandError(f"record {record_id} source file is unavailable") from exc
            if hashlib.sha256(source_bytes).hexdigest() != source_hash:
                raise BandError(f"record {record_id} full-source SHA-256 mismatch")
            if excerpt not in source_bytes.decode("utf-8"):
                raise BandError(f"record {record_id} source excerpt not found in source file")
            if conditions_excerpt not in source_bytes.decode("utf-8"):
                raise BandError(
                    f"record {record_id} operating-condition excerpt not found in source file"
                )
    if counts != {"OpenFOAM Foundation 12": 4, "TensorFVM standalone": 4}:
        raise BandError(f"source record counts must be 4+4, got {counts}")
    return records


def _assignment_value(tree: ast.AST, name: str) -> ast.AST:
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                return node.value
    raise BandError(f"assignment not found: {name}")


def _literal_assignment(tree: ast.AST, name: str) -> Any:
    try:
        return ast.literal_eval(_assignment_value(tree, name))
    except (ValueError, TypeError) as exc:
        raise BandError(f"assignment is not a literal: {name}") from exc


def load_experimental_transcription(example_path: Path) -> dict[str, Any]:
    """Read the example constants and the Table 14 registry it imports."""
    try:
        example_text = example_path.read_text(encoding="utf-8")
        example_tree = ast.parse(example_text, filename=str(example_path))
    except (OSError, SyntaxError) as exc:
        raise BandError(f"cannot parse experimental example: {exc}") from exc
    length_m = _finite_number(
        _literal_assignment(example_tree, "MODEL_LENGTH_M"), "MODEL_LENGTH_M", positive=True
    )
    knot_to_mps = _finite_number(
        _literal_assignment(example_tree, "KNOT_TO_MPS"), "KNOT_TO_MPS", positive=True
    )
    imports_reference_registry = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "tensorlbm.suboff_reference_data"
        and any(alias.name == "SUBOFF_TOW_TANK_RESISTANCE_TABLE14" for alias in node.names)
        for node in example_tree.body
    )
    if not imports_reference_registry:
        raise BandError("experimental example does not import the Table 14 registry")
    repo_root = example_path.resolve().parent.parent
    registry_path = repo_root / "src/tensorlbm/suboff_reference_data.py"
    try:
        registry_tree = ast.parse(registry_path.read_text(encoding="utf-8"), filename=str(registry_path))
    except (OSError, SyntaxError) as exc:
        raise BandError(f"cannot parse experimental registry: {exc}") from exc
    registry = _assignment_value(registry_tree, "SUBOFF_TOW_TANK_RESISTANCE_TABLE14")
    if not isinstance(registry, (ast.Tuple, ast.List)):
        raise BandError("Table 14 registry must be a tuple or list literal")
    points: list[dict[str, Any]] = []
    for call in registry.elts:
        if not isinstance(call, ast.Call) or len(call.args) != 4:
            raise BandError("Table 14 registry contains a non-literal row")
        try:
            hull_type, configuration, speed_knots, resistance_n = [
                ast.literal_eval(arg) for arg in call.args
            ]
        except (ValueError, TypeError) as exc:
            raise BandError("Table 14 registry contains a non-literal value") from exc
        if hull_type != "bare_hull" or configuration != 1:
            continue
        speed_knots = _finite_number(speed_knots, "speed_knots", positive=True)
        resistance_n = _finite_number(resistance_n, "resistance_n", positive=True)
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
        raise BandError(f"expected six AFF-1 experimental points, got {len(points)}")
    return {
        "length_m": length_m,
        "knot_to_mps": knot_to_mps,
        "points": points,
        "example_path": example_path.as_posix(),
        "example_sha256": _sha256_file(example_path),
        "registry_path": registry_path.relative_to(repo_root).as_posix(),
        "registry_sha256": _sha256_file(registry_path),
    }


def load_sp0_normalization(markdown_path: Path, analysis_path: Path) -> dict[str, Any]:
    try:
        markdown = markdown_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BandError(f"cannot read SP0 document: {exc}") from exc
    required_phrases = ("S_analytic", "C_T=R_T/(0.5 rho V² S_analytic)")
    if not all(phrase in markdown for phrase in required_phrases):
        raise BandError("SP0 document does not state the canonical wetted-area definition")
    analysis = load_json(analysis_path)
    try:
        normalization = analysis["normalization"]
    except (KeyError, TypeError) as exc:
        raise BandError("SP0 analysis is missing normalization") from exc
    if not isinstance(normalization, dict):
        raise BandError("SP0 normalization must be an object")
    definition = normalization.get("canonical_definition")
    if not isinstance(definition, str) or "C_T = R_T / (0.5 rho V^2 S)" not in definition:
        raise BandError("SP0 canonical definition is inconsistent")
    out = {
        "length_m": _finite_number(normalization.get("length_m"), "SP0.length_m", positive=True),
        "speed_ms": _finite_number(normalization.get("speed_ms"), "SP0.speed_ms", positive=True),
        "rho_kg_m3": _finite_number(
            normalization.get("rho_kg_m3"), "SP0.rho_kg_m3", positive=True
        ),
        "S_case_m2": _finite_number(normalization.get("S_case_m2"), "SP0.S_case_m2", positive=True),
        "S_analytic_m2": _finite_number(
            normalization.get("S_analytic_m2"), "SP0.S_analytic_m2", positive=True
        ),
        "C_T_ref_case": _finite_number(
            normalization.get("C_T_ref_case"), "SP0.C_T_ref_case", positive=True
        ),
        "C_T_ref_analytic": _finite_number(
            normalization.get("C_T_ref_analytic"), "SP0.C_T_ref_analytic", positive=True
        ),
        "frozen_gate_reference": _finite_number(
            normalization.get("frozen_gate_reference"),
            "SP0.frozen_gate_reference",
            positive=True,
        ),
        "canonical_definition": definition,
        "document_path": markdown_path.as_posix(),
        "document_sha256": _sha256_file(markdown_path),
        "analysis_path": analysis_path.as_posix(),
        "analysis_sha256": _sha256_file(analysis_path),
    }
    return out


def force_to_ct(force_n: float, rho_kg_m3: float, speed_ms: float, wetted_area_m2: float) -> float:
    force_n = _finite_number(force_n, "force_n")
    rho_kg_m3 = _finite_number(rho_kg_m3, "rho_kg_m3", positive=True)
    speed_ms = _finite_number(speed_ms, "speed_ms", positive=True)
    wetted_area_m2 = _finite_number(wetted_area_m2, "wetted_area_m2", positive=True)
    return force_n / (0.5 * rho_kg_m3 * speed_ms**2 * wetted_area_m2)


def cd_to_ct(cd: float, frontal_area_m2: float, wetted_area_m2: float) -> float:
    cd = _finite_number(cd, "cd")
    frontal_area_m2 = _finite_number(frontal_area_m2, "frontal_area_m2", positive=True)
    wetted_area_m2 = _finite_number(wetted_area_m2, "wetted_area_m2", positive=True)
    return cd * frontal_area_m2 / wetted_area_m2


def load_lbm_archive(archive_path: Path, results_path: Path) -> list[dict[str, Any]]:
    archive = load_json(archive_path)
    rows = archive.get("simulation_rows") if isinstance(archive, dict) else None
    if not isinstance(rows, list) or not rows:
        raise BandError("LBM archive must contain simulation_rows")
    results = load_json(results_path)
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise BandError(f"LBM archive row {index} must be an object")
        row_id = row.get("row_id")
        ct = _finite_number(row.get("C_T"), f"{row_id}.C_T")
        re_l = _finite_number(row.get("Re"), f"{row_id}.Re", positive=True)
        stationarity = row.get("stationarity")
        if not isinstance(stationarity, dict):
            raise BandError(f"{row_id} stationarity is required")
        triple: dict[str, float | None] = {}
        for key in ("half_mean_drift_pct", "linear_trend_pct", "ci95_pct"):
            value = stationarity.get(key)
            triple[key] = None if value is None else _finite_number(value, f"{row_id}.{key}")
        source = row.get("source")
        if not isinstance(source, dict):
            raise BandError(f"{row_id} source is required")
        source_path = _safe_relative_path(source.get("path"), f"{row_id}.source.path")
        source_pointer = source.get("pointer")
        if not isinstance(source_pointer, str) or not source_pointer.startswith("/"):
            raise BandError(f"{row_id} source.pointer is required")
        source_hash = _validate_sha256(source.get("sha256"), f"{row_id}.source.sha256")
        if Path(source_path).resolve() == results_path.resolve():
            archived_value = _resolve_pointer(results, source_pointer)
            if float(archived_value) != ct:
                raise BandError(f"{row_id} C_T does not match its archived result pointer")
            provenance = row.get("stationarity_provenance", {})
            for key in triple:
                pointer_info = provenance.get(key)
                if triple[key] is not None:
                    if not isinstance(pointer_info, dict):
                        raise BandError(f"{row_id} missing stationarity provenance for {key}")
                    pointer = pointer_info.get("pointer")
                    if not isinstance(pointer, str):
                        raise BandError(f"{row_id} invalid stationarity pointer for {key}")
                    if float(_resolve_pointer(results, pointer)) != triple[key]:
                        raise BandError(f"{row_id} stationarity mismatch for {key}")
        normalization_class = row.get("normalization_class")
        if not isinstance(normalization_class, str) or not normalization_class:
            raise BandError(f"{row_id} normalization_class is required")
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
                "comparable_to_main_anchor": bool(row.get("comparable_to_main_anchor")),
                "stationarity": {
                    **triple,
                    "status": stationarity.get("status"),
                    "missing_checks": stationarity.get("missing_checks", []),
                },
                "C_T_ref": row.get("C_T_ref"),
                "rel_err_pct": row.get("rel_err_pct"),
                "arithmetic_only": True,
                "archive_path": archive_path.as_posix(),
                "archive_pointer": f"/simulation_rows/{index}",
                "archive_sha256": _sha256_file(archive_path),
                "source_path": source_path,
                "source_pointer": source_pointer,
                "source_sha256": source_hash,
            }
        )
    return out



def load_h2_archive(archive_path: Path) -> list[dict[str, Any]]:
    """Load the H2 archived reanalysis without promoting it to SP0 normalization."""
    archive = load_json(archive_path)
    records = archive.get("records") if isinstance(archive, dict) else None
    normalization = archive.get("ct_normalization") if isinstance(archive, dict) else None
    if not isinstance(records, list) or not records:
        raise BandError("H2 archive must contain records")
    if not isinstance(normalization, str) or not normalization:
        raise BandError("H2 ct_normalization is required")
    out: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise BandError(f"H2 record {index} must be an object")
        run_id = record.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise BandError(f"H2 record {index} run_id is required")
        ct = _finite_number(record.get("C_T"), f"H2:{run_id}.C_T")
        re_l = _finite_number(record.get("Re"), f"H2:{run_id}.Re", positive=True)
        triple = {
            "half_mean_drift_pct": _finite_number(
                record.get("split_half_pct"), f"H2:{run_id}.split_half_pct"
            ),
            "linear_trend_pct": _finite_number(
                record.get("trend_pct"), f"H2:{run_id}.trend_pct"
            ),
            "ci95_pct": _finite_number(record.get("ci95_pct"), f"H2:{run_id}.ci95_pct"),
        }
        stationary = record.get("stationary")
        complete = record.get("complete")
        if not isinstance(stationary, bool) or not isinstance(complete, bool):
            raise BandError(f"H2:{run_id} stationary/complete flags are required")
        status = "stationary" if stationary else "not_stationary"
        if not complete:
            status += "_incomplete"
        out.append(
            {
                "row_id": f"H2:{run_id}",
                "family": "H2",
                "configuration": f"L={record.get('L')} lu, nu_floor={record.get('nu_floor')}",
                "C_T": ct,
                "Re": re_l,
                "normalization_class": "archived_h2_wetted_area_lu2",
                "ct_normalization": normalization,
                "sp0_canonical": False,
                "comparable_to_main_anchor": False,
                "stationarity": {**triple, "status": status, "missing_checks": []},
                "C_T_ref": record.get("C_T_ref"),
                "rel_err_pct": record.get("rel_err"),
                "arithmetic_only": True,
                "complete": complete,
                "note": record.get("note"),
                "archive_path": archive_path.as_posix(),
                "archive_pointer": f"/records/{index}",
                "archive_sha256": _sha256_file(archive_path),
                "source_path": archive_path.as_posix(),
                "source_pointer": f"/records/{index}",
                "source_sha256": _sha256_file(archive_path),
            }
        )
    return out

def _display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    source_path = Path(args.source)
    example_path = Path(args.experimental)
    sp0_md_path = Path(args.sp0)
    sp0_analysis_path = Path(args.sp0_analysis)
    lbm_archive_path = Path(args.lbm_archive)
    lbm_results_path = Path(args.lbm_results)
    lbm_h2_archive_path = Path(args.lbm_h2_archive)

    source_data = load_json(source_path)
    source_records = validate_source_json(source_data, Path(args.source_root) if args.source_root else None)
    experimental = load_experimental_transcription(example_path)
    normalization = load_sp0_normalization(sp0_md_path, sp0_analysis_path)
    if not math.isclose(
        experimental["length_m"], normalization["length_m"], rel_tol=0.0, abs_tol=1e-12
    ):
        raise BandError("experimental and SP0 model lengths disagree")
    lbm_rows = load_lbm_archive(lbm_archive_path, lbm_results_path)
    for row in lbm_rows:
        row["archive_path"] = _display_path(lbm_archive_path, repo_root)
    h2_rows = load_h2_archive(lbm_h2_archive_path)
    for row in h2_rows:
        row["archive_path"] = _display_path(lbm_h2_archive_path, repo_root)
        row["source_path"] = _display_path(lbm_h2_archive_path, repo_root)
    lbm_rows.extend(h2_rows)

    # Recompute the experimental C_T values from the transcribed forces.  The
    # case WSA is used here because SP0 distinguishes it from S_analytic.
    rho = normalization["rho_kg_m3"]
    experimental_anchors = []
    for point in experimental["points"]:
        ct_case = force_to_ct(
            point["resistance_n"], rho, point["speed_m_s"], normalization["S_case_m2"]
        )
        experimental_anchors.append({**point, "C_T_case_WSA": ct_case})
    if not math.isclose(
        experimental_anchors[0]["C_T_case_WSA"],
        normalization["C_T_ref_case"],
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise BandError("experimental transcription does not reproduce SP0 C_T_ref_case")

    lbm_main = next(row for row in lbm_rows if row["row_id"] == "bench:S0-A1:primary")
    of12_records = []
    standalone_records = []
    for record in source_records:
        conditions = record["operating_conditions"]
        values = record["values"]
        q = 0.5 * conditions["rho_kg_m3"] * conditions["U_m_s"] ** 2
        s_analytic = normalization["S_analytic_m2"]
        provenance = {
            "source_repo": record["source_repo"],
            "source_commit": record["source_commit"],
            "source_path": record["source_path"],
            "source_sha256": record["source_sha256"],
            "source_table": record["source_table"],
            "source_line": record["source_line"],
            "source_excerpt_sha256": record["source_excerpt_sha256"],
        }
        common = {
            "record_id": record["record_id"],
            "Re_L": conditions["Re_L"],
            "re_matches_lbm_main_anchor": math.isclose(
                conditions["Re_L"], lbm_main["Re"], rel_tol=1e-12, abs_tol=0.0
            ),
            "direct_delta_to_lbm_main_anchor": None,
            "provenance": provenance,
        }
        if record["solver"] == "OpenFOAM Foundation 12":
            frontal_area = math.pi * conditions["D_m"] ** 2 / 4.0
            force_n = values["Cd"] * q * frontal_area
            ct = cd_to_ct(values["Cd"], frontal_area, s_analytic)
            of12_records.append(
                {
                    **common,
                    "grid": record["raw"]["grid"],
                    "cells": values["cells"],
                    "final_iteration": values["final_iteration"],
                    "Cd_frontal": values["Cd"],
                    "pressure_Cd_frontal": values["pressure_Cd"],
                    "viscous_Cd_frontal": values["viscous_Cd"],
                    "F_N": force_n,
                    "relative_deviation_from_87_40_N_pct": (force_n / 87.40 - 1.0) * 100.0,
                    "C_T_wetted_SP0": ct,
                    "conversion": "C_T = Cd * (pi*D^2/4) / S_analytic",
                }
            )
        else:
            force_n = values["F_N"]
            ct = force_to_ct(force_n, conditions["rho_kg_m3"], conditions["U_m_s"], s_analytic)
            frontal_area = math.pi * conditions["D_m"] ** 2 / 4.0
            force_from_cd = values["Cd"] * q * frontal_area
            standalone_records.append(
                {
                    **common,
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
                    "relative_deviation_from_87_40_N_pct": (force_n / 87.40 - 1.0) * 100.0,
                    "C_T_wetted_SP0": ct,
                    "conversion": "C_T = F / (0.5*rho*U^2*S_analytic)",
                }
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

    source_root_checked = bool(args.source_root)
    payload = {
        "schema": SCHEMA,
        "lane": "X181",
        "title": (
            "SUBOFF AFF-1 OpenFOAM 12 reference band for the LBM accuracy "
            "campaign: normalization-safe conversion tool and comparison table "
            "(third attempt)"
        ),
        "scope": {
            "solver_runs": 0,
            "remote_solver_jobs": 0,
            "physical_validation_verdict": None,
            "source_root_checked_during_generation": source_root_checked,
        },
        "inputs": {
            "source_json": {
                "path": _display_path(source_path, repo_root),
                "sha256": _sha256_file(source_path),
            },
            "experimental_example": {
                "path": _display_path(example_path, repo_root),
                "sha256": experimental["example_sha256"],
                "imported_registry": experimental["registry_path"],
                "imported_registry_sha256": experimental["registry_sha256"],
            },
            "sp0_document": {
                "path": _display_path(sp0_md_path, repo_root),
                "sha256": normalization["document_sha256"],
            },
            "sp0_analysis": {
                "path": _display_path(sp0_analysis_path, repo_root),
                "sha256": normalization["analysis_sha256"],
            },
            "lbm_archive": {
                "path": _display_path(lbm_archive_path, repo_root),
                "sha256": _sha256_file(lbm_archive_path),
            },
            "lbm_results": {
                "path": _display_path(lbm_results_path, repo_root),
                "sha256": _sha256_file(lbm_results_path),
            },
            "lbm_h2_archive": {
                "path": _display_path(lbm_h2_archive_path, repo_root),
                "sha256": _sha256_file(lbm_h2_archive_path),
            },
        },
        "normalization": {
            "definition": normalization["canonical_definition"],
            "length_m": normalization["length_m"],
            "speed_ms": normalization["speed_ms"],
            "rho_kg_m3": normalization["rho_kg_m3"],
            "S_case_m2": normalization["S_case_m2"],
            "S_analytic_m2": normalization["S_analytic_m2"],
            "C_T_ref_case": normalization["C_T_ref_case"],
            "C_T_ref_analytic": normalization["C_T_ref_analytic"],
            "frozen_gate_reference": normalization["frozen_gate_reference"],
            "frontal_area_definition": "A_ref = pi*D^2/4, D = 0.508 m",
            "re_policy": "RANS records at Re_L != 1.1647e7 are listed in parallel; no direct delta or error to the LBM anchor is computed.",
        },
        "experimental_anchors": experimental_anchors,
        "openfoam12_band": {
            "solver": "OpenFOAM Foundation 12",
            "operating_conditions": source_records[0]["operating_conditions"],
            "records": of12_records,
            "summary": band_summary(of12_records),
        },
        "standalone_band": {
            "solver": "TensorFVM standalone",
            "operating_conditions": source_records[-1]["operating_conditions"],
            "records": standalone_records,
            "summary": band_summary(standalone_records),
        },
        "lbm_archived_ct": lbm_rows,
        "comparison": {
            "lbm_main_anchor": {
                "row_id": lbm_main["row_id"],
                "C_T": lbm_main["C_T"],
                "Re": lbm_main["Re"],
                "stationarity": lbm_main["stationarity"],
                "source_path": lbm_main["source_path"],
                "source_pointer": lbm_main["source_pointer"],
            },
            "rans_Re_L": source_records[0]["operating_conditions"]["Re_L"],
            "Re_matches": False,
            "direct_error_or_pass_fail": None,
            "statement": (
                "The RANS wet-area C_T band and the archived LBM C_T values are "
                "reported side by side only.  Their Reynolds numbers, solvers, "
                "and evidence maturity differ; no validation verdict is inferred."
            ),
        },
        "limitations": [
            "No solver was run and no experimental uncertainty was established for the RANS band.",
            "The RANS and LBM Reynolds numbers differ; no Re correction or direct anchor subtraction is performed.",
            "Only LBM archive rows with analytic_bare_wetted_area normalization use the SP0 canonical C_T basis; other rows retain their archived normalization and are marked non-canonical.",
            "Missing stationarity diagnostics remain WITHHELD; they are not imputed.",
        ],
    }
    return payload


def _fmt(value: Any, digits: int = 9) -> str:
    if value is None:
        return "WITHHELD"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def render_terminal_table(payload: dict[str, Any]) -> str:
    lines = [
        "DONE — SUBOFF AFF-1 normalization-safe reference band",
        "",
        "(a) OpenFOAM Foundation 12",
        "record_id | cells | Cd | pressure_Cd | viscous_Cd | F_N | dev_from_87.40N_% | C_T_SP0 | Re_L",
    ]
    for row in payload["openfoam12_band"]["records"]:
        lines.append(
            " | ".join(
                [
                    row["record_id"],
                    str(row["cells"]),
                    _fmt(row["Cd_frontal"]),
                    _fmt(row["pressure_Cd_frontal"]),
                    _fmt(row["viscous_Cd_frontal"]),
                    _fmt(row["F_N"], 12),
                    _fmt(row["relative_deviation_from_87_40_N_pct"], 12),
                    _fmt(row["C_T_wetted_SP0"], 12),
                    _fmt(row["Re_L"], 12),
                ]
            )
        )
    lines.extend(
        [
            "",
            "(b) TensorFVM standalone",
            "record_id | cells | Cd | pressure_Cd | viscous_Cd | F_N | dev_from_87.40N_% | C_T_SP0 | Re_L",
        ]
    )
    for row in payload["standalone_band"]["records"]:
        lines.append(
            " | ".join(
                [
                    row["record_id"],
                    str(row["cells"]),
                    _fmt(row["Cd_frontal"]),
                    _fmt(row["pressure_Cd_frontal"]),
                    _fmt(row["viscous_Cd_frontal"]),
                    _fmt(row["F_N"], 12),
                    _fmt(row["relative_deviation_from_87_40_N_pct"], 12),
                    _fmt(row["C_T_wetted_SP0"], 12),
                    _fmt(row["Re_L"], 12),
                ]
            )
        )
    lines.extend(
        [
            "",
            "(c) Archived LBM C_T rows",
            "row_id | C_T | Re | normalization | half_drift_% | trend_% | CI95_% | status | source",
        ]
    )
    for row in payload["lbm_archived_ct"]:
        stationarity = row["stationarity"]
        lines.append(
            " | ".join(
                [
                    row["row_id"],
                    _fmt(row["C_T"], 12),
                    _fmt(row["Re"], 12),
                    row["normalization_class"],
                    _fmt(stationarity["half_mean_drift_pct"], 12),
                    _fmt(stationarity["linear_trend_pct"], 12),
                    _fmt(stationarity["ci95_pct"], 12),
                    str(stationarity["status"]),
                    row["source_path"],
                ]
            )
        )
    lines.extend(
        [
            "",
            "Re policy: RANS Re_L differs from the LBM main anchor; values are parallel only.",
            "Physical validation verdict: not assessed.",
        ]
    )
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="docs/suboff_accuracy/X181_of12_band_source.json")
    p.add_argument("--experimental", default="examples/suboff_experimental_resistance.py")
    p.add_argument("--sp0", default="docs/suboff_accuracy/SP0_state_of_the_art.md")
    p.add_argument("--sp0-analysis", default="docs/suboff_accuracy/SP0_analysis.json")
    p.add_argument("--lbm-archive", default="docs/suboff_accuracy/X02_literature_table.json")
    p.add_argument("--lbm-results", default="benchmarks/LBM-SUBOFF-BENCH/results.json")
    p.add_argument("--lbm-h2-archive", default="docs/suboff_accuracy/H2_archived_reanalysis.json")
    p.add_argument("--output", default="docs/suboff_accuracy/X181_of12_band.json")
    p.add_argument(
        "--source-root",
        default=None,
        help="Optional source-repository root for full-file SHA-256 and excerpt verification.",
    )
    p.add_argument("--check", action="store_true", help="Compare generated JSON with --output.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        payload = build_payload(args)
        rendered = render_terminal_table(payload)
        output_path = Path(args.output)
        if args.check:
            existing = load_json(output_path)
            if existing != payload:
                raise BandError("generated payload differs from --output")
            print(rendered)
            print(f"DONE — checked {output_path}")
            return 0
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(rendered)
        print(f"DONE — wrote {output_path}")
        return 0
    except BandError as exc:
        print(f"HONEST-FAIL — {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
