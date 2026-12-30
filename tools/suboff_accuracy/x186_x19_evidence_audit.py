#!/usr/bin/env python3
"""Adversarial evidence-gate audit of the X19 variant-sensitivity artifact.

The audit asks whether the saved X19 JSON is actually bound to the report that
``--check`` recomputes.  It replays predeclared mutations through the real X19
checker, adds a strict whole-object gate, and independently recomputes the
force-coefficient arithmetic and a dense geometry cross-check.  No flow solver
is run and no physical accuracy claim is made.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import x19_variant_sensitivity as x19  # noqa: E402
from tensorlbm.suboff_cad import (  # noqa: E402
    _HULL_NODES_FT,
    _SUBOFF_L_FT,
    SuboffConfig,
    _variant_nodes_ft,
    suboff_radius_profile,
)

SCHEMA = "suboff-acc/x186-x19-evidence-audit/v1"
TARGET_COMMIT = "def9c5a5f1ccc731874ea63245932f69169c5128"
TARGET_TOOL_SHA256 = "acdec56de3f392f6dc74428f1aca07d9c452b831504983f83db13bbbcd99acd3"
TARGET_EVIDENCE_SHA256 = "7441a1c3cf4835caecc5954145731ca02a3757ffadc1e38e460ef6e4cac7cc51"
TARGET_EXTRACT_SHA256 = "7e7cf83d5ae99404ca2597672dc72e038444435f9fecd26166dcab2cece77215"
SOURCE_COMMIT = "02998076c"
SOURCE_SHA256 = "47d9047893167ae19d02048ae92f1b3865f5ea8fa61abaee9e0cd720a71dab0e"

X19_TOOL = _ROOT / "tools/suboff_accuracy/x19_variant_sensitivity.py"
X19_EVIDENCE = _ROOT / "docs/suboff_accuracy/X19_variant_sensitivity.json"
X19_EXTRACT = _ROOT / "docs/suboff_accuracy/X19_x12_raw_extract.json"
X12_SOURCE = _ROOT / "docs/suboff_accuracy/X12_sensitivity.json"
DEFAULT_OUT = _ROOT / "docs/suboff_accuracy/X186_x19_evidence_audit.json"
DEFAULT_MD = _ROOT / "docs/suboff_accuracy/X186_x19_evidence_audit.md"


class StrictJSONError(ValueError):
    """Raised when evidence JSON is ambiguous or non-finite."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise StrictJSONError(f"duplicate key: {key}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant: {value}")


def strict_load_bytes(data: bytes) -> Any:
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except StrictJSONError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StrictJSONError(str(exc)) from exc


def strict_load(path: Path) -> Any:
    return strict_load_bytes(path.read_bytes())


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def _float_hex(value: float) -> str:
    return float(value).hex()


def strict_differences(actual: Any, expected: Any, path: str = "$") -> list[str]:
    """Type-sensitive, bit-exact comparison with one documented exception."""

    if path == "$.wall_s":
        return []
    if type(actual) is not type(expected):
        return [f"{path}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        differences: list[str] = []
        if set(actual) != set(expected):
            differences.append(
                f"{path}: keys {sorted(set(actual) ^ set(expected))!r} differ"
            )
        for key in sorted(set(actual) & set(expected)):
            differences.extend(strict_differences(actual[key], expected[key], f"{path}.{key}"))
        return differences
    if isinstance(expected, list):
        differences = []
        if len(actual) != len(expected):
            differences.append(f"{path}: length {len(actual)} != {len(expected)}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            differences.extend(strict_differences(left, right, f"{path}[{index}]"))
        return differences
    if isinstance(expected, float):
        if not math.isfinite(actual):
            return [f"{path}: non-finite float"]
        return [] if _float_hex(actual) == _float_hex(expected) else [f"{path}: float bits differ"]
    if actual != expected:
        return [f"{path}: value {actual!r} != {expected!r}"]
    return []


def _validate_wall_s(saved: dict[str, Any]) -> list[str]:
    if "wall_s" not in saved:
        return ["$.wall_s: missing"]
    value = saved["wall_s"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ["$.wall_s: expected a number"]
    if not math.isfinite(float(value)) or float(value) < 0.0:
        return ["$.wall_s: expected finite non-negative number"]
    return []


def _stable_hash_of_x19(saved: dict[str, Any]) -> str:
    payload = {key: value for key, value in saved.items() if key not in {"stable_sha256", "wall_s"}}
    return canonical_sha256(payload)


def _safe_relative_path(value: Any) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise StrictJSONError("source repo_path must be a non-empty relative path")
    path = Path(value)
    if ".." in path.parts:
        raise StrictJSONError("source repo_path escapes the repository")
    return path


def validate_saved_x19(
    saved: Any,
    expected: dict[str, Any],
    *,
    root: Path = _ROOT,
    check_current_tool: bool = True,
) -> dict[str, Any]:
    """Return a fail-closed verdict for one saved X19 evidence object."""

    reasons: list[str] = []
    if not isinstance(saved, dict):
        return {"accepted": False, "reasons": ["$: expected an object"]}
    reasons.extend(_validate_wall_s(saved))
    if check_current_tool and file_sha256(root / "tools/suboff_accuracy/x19_variant_sensitivity.py") != TARGET_TOOL_SHA256:
        reasons.append("target tool SHA-256 differs from the audited revision")
    source_path = root / "docs/suboff_accuracy/X12_sensitivity.json"
    if file_sha256(source_path) != SOURCE_SHA256:
        reasons.append("X12 source SHA-256 differs from the audited source")
    extract_path = root / "docs/suboff_accuracy/X19_x12_raw_extract.json"
    if file_sha256(extract_path) != TARGET_EXTRACT_SHA256:
        reasons.append("X19 raw extract SHA-256 differs from the audited extract")
    try:
        source = saved["x12_recompute"]["source"]
        rel = _safe_relative_path(source["repo_path"])
        if rel.as_posix() != "docs/suboff_accuracy/X12_sensitivity.json":
            reasons.append("$.x12_recompute.source.repo_path: unexpected source path")
        if source["sha256"] != SOURCE_SHA256:
            reasons.append("$.x12_recompute.source.sha256: source hash mismatch")
        if source["commit"] != SOURCE_COMMIT:
            reasons.append("$.x12_recompute.source.commit: source commit mismatch")
        if (root / rel).resolve() != source_path.resolve():
            reasons.append("$.x12_recompute.source.repo_path: resolved source mismatch")
    except (KeyError, TypeError, StrictJSONError) as exc:
        reasons.append(f"$.x12_recompute.source: invalid binding ({exc})")
    reasons.extend(strict_differences(saved, expected))
    if saved.get("stable_sha256") != _stable_hash_of_x19(saved):
        reasons.append("$.stable_sha256: does not authenticate the saved object")
    if saved.get("stable_sha256") != expected.get("stable_sha256"):
        reasons.append("$.stable_sha256: differs from recomputed report")
    if saved.get("all_pass") is not True:
        reasons.append("$.all_pass: saved artifact is not a passing report")
    return {"accepted": not reasons, "reasons": reasons}


def _load_extract_independently(path: Path = X19_EXTRACT) -> dict[str, Any]:
    obj = strict_load(path)
    if not isinstance(obj, dict) or obj.get("schema") != "suboff-acc/x19-x12-raw-extract/v1":
        raise StrictJSONError("unexpected X12 extract schema")
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        raise StrictJSONError("extract payload must be an object")
    if canonical_sha256(payload) != obj.get("payload_sha256"):
        raise StrictJSONError("extract payload hash mismatch")
    rho = obj.get("rho0", {}).get("value")
    if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not math.isfinite(float(rho)) or rho <= 0:
        raise StrictJSONError("invalid extract density")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise StrictJSONError("extract has no force rows")
    required = {"tag", "fx0", "fx1", "dparam_rel", "elasticity"}
    for row in rows:
        if not isinstance(row, dict) or not required.issubset(row):
            raise StrictJSONError("extract row is incomplete")
        for key in ("fx0", "fx1", "dparam_rel", "elasticity"):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise StrictJSONError(f"extract row {key} is not finite numeric")
        if row["dparam_rel"] == 0.0:
            raise StrictJSONError("extract row has zero perturbation")
    source = obj.get("source", {})
    if source.get("repo_path") != "docs/suboff_accuracy/X12_sensitivity.json":
        raise StrictJSONError("extract source path mismatch")
    if source.get("commit") != SOURCE_COMMIT or source.get("sha256") != SOURCE_SHA256:
        raise StrictJSONError("extract source binding mismatch")
    if file_sha256(X12_SOURCE) != SOURCE_SHA256:
        raise StrictJSONError("current X12 source hash mismatch")
    return obj


def _independent_geometry(length: float, config: SuboffConfig, *, panels: int = 50_000) -> float:
    """Dense, separately coded frustum integration used only as a cross-check."""

    nodes = np.asarray(_variant_nodes_ft(config), dtype=np.float64)
    mother = np.asarray(_HULL_NODES_FT, dtype=np.float64)
    edges = np.unique(
        np.concatenate([np.linspace(a, b, panels + 1, dtype=np.float64) for a, b in zip(nodes[:-1], nodes[1:])])
    )
    mother_x = np.interp(edges, nodes, mother)
    rho = np.asarray(suboff_radius_profile(mother_x / float(_SUBOFF_L_FT)), dtype=np.float64)
    radius = rho * float(config.r_over_l) * length / float(config.l_over_d_mult)
    ft_per_lu = float(_SUBOFF_L_FT) * float(config.l_over_d_mult) / length
    dx = np.diff(edges) / ft_per_lu
    dr = np.diff(radius)
    return float(np.sum(np.pi * (radius[:-1] + radius[1:]) * np.sqrt(dx * dx + dr * dr)))


def _variant_for_row(row: dict[str, Any]) -> tuple[SuboffConfig, float]:
    base = SuboffConfig()
    tag = row["tag"]
    delta = float(row["dparam_rel"])
    if tag == "u_in_p1pct":
        return base, delta
    if tag == "r_over_l_p1pct":
        return SuboffConfig(r_over_l=base.r_over_l * (1.0 + delta)), 0.0
    if tag == "l_over_d_p1pct":
        return SuboffConfig(l_over_d_mult=base.l_over_d_mult * (1.0 + delta)), 0.0
    if tag == "nose_len_p1pct":
        return SuboffConfig(nose_len_mult=base.nose_len_mult * (1.0 + delta)), 0.0
    if tag == "stern_len_p1pct":
        return SuboffConfig(stern_len_mult=base.stern_len_mult * (1.0 + delta)), 0.0
    if tag in {"re_p10pct", "eps_m20pct"}:
        return base, 0.0
    raise ValueError(f"unrecognized X12 row tag: {tag}")


def independent_recompute(saved: dict[str, Any], extract: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recompute force arithmetic, summaries, and dense geometry independently."""

    extract = extract or _load_extract_independently()
    payload = extract["payload"]
    rho = float(extract["rho0"]["value"])
    u0 = float(payload["u_in"])
    length = float(payload["L"])
    recompute = saved["x12_recompute"]
    s0 = float(recompute["S0_lu2"])
    raw_by_tag = {row["tag"]: row for row in payload["rows"]}
    saved_by_tag = {row["tag"]: row for row in recompute["rows"]}
    if set(raw_by_tag) != set(saved_by_tag):
        raise ValueError("saved and raw X12 row tags differ")
    comparisons: list[tuple[str, float, float]] = []
    row_results: list[dict[str, Any]] = []
    geometry_comparisons: list[tuple[str, float, float]] = []
    for tag, raw in raw_by_tag.items():
        row = saved_by_tag[tag]
        cfg, speed_delta = _variant_for_row(raw)
        u1 = u0 * (1.0 + speed_delta)
        s1 = float(row["S1_lu2"])
        ct0 = float(raw["fx0"]) / (0.5 * rho * u0 * u0 * s0)
        ct1 = float(raw["fx1"]) / (0.5 * rho * u1 * u1 * s1)
        elasticity = (ct1 / ct0 - 1.0) / float(raw["dparam_rel"])
        published = float(raw["elasticity"])
        expected_values = {
            "fx0": float(raw["fx0"]),
            "fx1": float(raw["fx1"]),
            "ct0": ct0,
            "ct1": ct1,
            "elasticity_published": published,
            "elasticity_variant": elasticity,
            "absolute_change": elasticity - published,
            "relative_change": (elasticity - published) / abs(published),
            "S1_over_S0_minus_1": s1 / s0 - 1.0,
        }
        for key, expected_value in expected_values.items():
            comparisons.append((f"rows[{tag}].{key}", float(row[key]), expected_value))
        if row["stationary"] != "not_stationary":
            raise ValueError(f"saved row {tag} is not marked not_stationary")
        expected_flip = published * elasticity < 0.0
        if row["sign_flip"] is not expected_flip:
            raise ValueError(f"saved row {tag} has wrong sign-flip flag")
        independent_s1 = _independent_geometry(length, cfg)
        geometry_comparisons.append((f"rows[{tag}].S1_lu2", s1, independent_s1))
        row_results.append(
            {
                "tag": tag,
                "elasticity_variant": elasticity,
                "sign_flip": expected_flip,
                "independent_S1_lu2": independent_s1,
                "geometry_relative_error": _relative_error(independent_s1, s1),
            }
        )
    independent_s0 = _independent_geometry(length, SuboffConfig())
    geometry_comparisons.append(("S0_lu2", s0, independent_s0))
    comparisons.append(("S0_relative_difference", float(recompute["S0_relative_difference"]), s0 / float(payload["S0"]) - 1.0))
    comparisons.append(("rho0", float(recompute["rho0"]), rho))

    analytic_rows = saved["analytic_scan"]["rows"]
    hull_rows = [row for row in analytic_rows if row["axis"] in x19.HULL_FORM_AXES]
    expected_summary = {
        "max_hull_form_area_elasticity": max(abs(float(row["area_elasticity_8000"])) for row in hull_rows),
        "max_area_convergence_rel": max(float(row["area_convergence_rel"]) for row in analytic_rows),
        "max_volume_convergence_rel": max(float(row["volume_convergence_rel"]) for row in analytic_rows),
        "max_mother_parity_rel": max(abs(float(row["relative_difference"])) for row in saved["analytic_scan"]["mother_parity"]),
        "max_x12_relative_change": max(abs(float(row["relative_change"])) for row in recompute["rows"]),
    }
    for key, expected_value in expected_summary.items():
        comparisons.append((f"summary.{key}", float(saved["summary"][key]), expected_value))
    expected_flips = [row["tag"] for row in recompute["rows"] if row["sign_flip"]]
    if saved["summary"]["sign_flip_tags"] != expected_flips:
        raise ValueError("saved sign-flip summary differs from row flags")
    expected_verdicts = {
        "variant_area_response_nonzero": expected_summary["max_hull_form_area_elasticity"] > 1.0e-4,
        "area_quadrature_converged": expected_summary["max_area_convergence_rel"] <= 1.0e-6,
        "volume_quadrature_converged": expected_summary["max_volume_convergence_rel"] <= 1.0e-6,
        "mother_helper_parity": expected_summary["max_mother_parity_rel"] <= 1.0e-6,
        "x12_ct_elasticity_changed": expected_summary["max_x12_relative_change"] >= 0.01,
    }
    if saved["verdicts"] != expected_verdicts or saved["all_pass"] is not all(expected_verdicts.values()):
        raise ValueError("saved verdicts differ from independent summary recomputation")
    algebraic_max = max((_relative_error(actual, expected) for _, actual, expected in comparisons), default=0.0)
    geometry_max = max((_relative_error(actual, expected) for _, actual, expected in geometry_comparisons), default=0.0)
    return {
        "row_count": len(row_results),
        "rows": row_results,
        "algebraic_comparison_count": len(comparisons),
        "algebraic_max_relative_error": algebraic_max,
        "geometry_comparison_count": len(geometry_comparisons),
        "geometry_max_relative_error": geometry_max,
        "geometry_tolerance": 1.0e-6,
        "summary_recomputed": expected_summary,
        "sign_flip_tags": expected_flips,
        "verdicts_recomputed": expected_verdicts,
    }


def _set_path(obj: dict[str, Any], path: tuple[str | int, ...], value: Any) -> None:
    cursor: Any = obj
    for token in path[:-1]:
        cursor = cursor[token]
    cursor[path[-1]] = value


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "severity": "high", "path": ("summary", "max_x12_relative_change"), "value": 0.0, "description": "erase the maximum elasticity change"},
        {"id": "M02", "severity": "high", "path": ("summary", "sign_flip_tags"), "value": [], "description": "erase all sign flips"},
        {"id": "M03", "severity": "high", "path": ("verdicts", "x12_ct_elasticity_changed"), "value": False, "description": "flip the elasticity-change verdict"},
        {"id": "M04", "severity": "high", "path": ("all_pass",), "value": False, "description": "mark the saved report as failed"},
        {"id": "M05", "severity": "high", "path": ("x12_recompute", "rows", 0, "elasticity_variant"), "value": 99.0, "description": "replace a force-arm elasticity"},
        {"id": "M06", "severity": "high", "path": ("x12_recompute", "rows", 0, "fx1"), "value": 0.0, "description": "replace a raw force value"},
        {"id": "M07", "severity": "medium", "path": ("x12_recompute", "rows", 0, "stationary"), "value": "stationary", "description": "promote a transient to stationary"},
        {"id": "M08", "severity": "high", "path": ("x12_recompute", "source", "sha256"), "value": "0" * 64, "description": "rebind the source hash"},
        {"id": "M09", "severity": "high", "path": ("x12_recompute", "source", "commit"), "value": "deadbee", "description": "rebind the source commit"},
        {"id": "M10", "severity": "high", "path": ("x12_recompute", "source_payload_sha256"), "value": "0" * 64, "description": "rebind the extracted payload hash"},
        {"id": "M11", "severity": "high", "path": ("x12_recompute", "rho0"), "value": 2.0, "description": "change the density used in C_T"},
        {"id": "M12", "severity": "high", "path": ("analytic_scan", "rows", 0, "area_elasticity_8000"), "value": 0.0, "description": "erase an analytic area elasticity"},
        {"id": "M13", "severity": "medium", "path": ("analytic_scan", "mother_parity", 0, "relative_difference"), "value": 1.0, "description": "break mother-helper parity"},
        {"id": "M14", "severity": "medium", "path": ("scope", "solver_steps"), "value": False, "description": "change an integer scope count to bool"},
        {"id": "M15", "severity": "medium", "path": ("scope", "note"), "value": "fabricated scope", "description": "replace the scope limitation"},
        {"id": "M16", "severity": "medium", "path": ("lane",), "value": "X999", "description": "relabel the evidence lane"},
    ]


def apply_mutation(canonical: dict[str, Any], mutation: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(canonical)
    _set_path(mutated, mutation["path"], copy.deepcopy(mutation["value"]))
    return mutated


def run_x19_check(path: Path) -> dict[str, Any]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        rc = x19.main(["--check", "--out", str(path)])
    return {"rc": int(rc), "stdout": stdout.getvalue().strip(), "stderr": stderr.getvalue().strip()}


def _write_temp_json(directory: Path, name: str, obj: Any) -> Path:
    path = directory / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _legal_control_bytes(canonical: dict[str, Any]) -> list[tuple[str, bytes]]:
    controls: list[tuple[str, bytes]] = []
    controls.append(("indent_2", (json.dumps(canonical, ensure_ascii=False, indent=2) + "\n").encode()))
    controls.append(("sorted_compact", json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()))
    controls.append(("ascii_escaped", (json.dumps(canonical, ensure_ascii=True, indent=2) + "\n").encode()))
    controls.append(("extra_newlines", (json.dumps(canonical, ensure_ascii=False, indent=2) + "\n\n\n").encode()))
    controls.append(("crlf", (json.dumps(canonical, ensure_ascii=False, indent=2) + "\n").replace("\n", "\r\n").encode()))
    reversed_obj = dict(reversed(list(canonical.items())))
    controls.append(("reversed_top_level_keys", (json.dumps(reversed_obj, ensure_ascii=False, indent=2) + "\n").encode()))
    zero_wall = copy.deepcopy(canonical)
    zero_wall["wall_s"] = 0.0
    controls.append(("zero_wall_time", (json.dumps(zero_wall, ensure_ascii=False, indent=2) + "\n").encode()))
    large_wall = copy.deepcopy(canonical)
    large_wall["wall_s"] = 12345.678
    controls.append(("changed_wall_time", (json.dumps(large_wall, ensure_ascii=False, indent=2) + "\n").encode()))
    return controls


def build_report() -> dict[str, Any]:
    canonical = strict_load(X19_EVIDENCE)
    expected = x19.build_report(X19_EXTRACT)
    extract = _load_extract_independently()
    canonical_verdict = validate_saved_x19(canonical, expected)
    with tempfile.TemporaryDirectory(prefix="x186_") as temp:
        temp_dir = Path(temp)
        canonical_path = _write_temp_json(temp_dir, "canonical.json", canonical)
        x19_canonical = run_x19_check(canonical_path)
        mutations: list[dict[str, Any]] = []
        for spec in _mutation_specs():
            mutated = apply_mutation(canonical, spec)
            path = _write_temp_json(temp_dir, f"{spec['id']}.json", mutated)
            old = run_x19_check(path)
            strict = validate_saved_x19(mutated, expected)
            mutations.append(
                {
                    "id": spec["id"],
                    "severity": spec["severity"],
                    "path": "/".join(str(token) for token in spec["path"]),
                    "description": spec["description"],
                    "x19_rc": old["rc"],
                    "x19_false_accept": old["rc"] == 0,
                    "x19_stdout": old["stdout"],
                    "strict_accept": strict["accepted"],
                    "strict_reject": not strict["accepted"],
                    "strict_reasons": strict["reasons"],
                }
            )
        legal_controls: list[dict[str, Any]] = []
        for name, data in _legal_control_bytes(canonical):
            path = temp_dir / f"legal_{name}.json"
            path.write_bytes(data)
            parsed = strict_load(path)
            verdict = validate_saved_x19(parsed, expected)
            legal_controls.append({"name": name, "strict_accept": verdict["accepted"], "strict_reasons": verdict["reasons"]})
    independent = independent_recompute(canonical, extract)
    false_accepts = sum(item["x19_false_accept"] for item in mutations)
    strict_rejections = sum(item["strict_reject"] for item in mutations)
    legal_accepts = sum(item["strict_accept"] for item in legal_controls)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X186",
        "target": {
            "lane": "X19",
            "commit": TARGET_COMMIT,
            "tool_sha256": file_sha256(X19_TOOL),
            "evidence_sha256": file_sha256(X19_EVIDENCE),
            "extract_sha256": file_sha256(X19_EXTRACT),
            "source_commit": SOURCE_COMMIT,
            "source_sha256": SOURCE_SHA256,
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
            "note": "Static evidence-gate audit plus independent arithmetic and dense geometry cross-check; no flow-solver run.",
        },
        "canonical": {
            "x19_check": x19_canonical,
            "strict_accept": canonical_verdict["accepted"],
            "strict_reasons": canonical_verdict["reasons"],
            "stable_sha256": canonical["stable_sha256"],
            "all_pass": canonical["all_pass"],
        },
        "mutations": mutations,
        "legal_controls": legal_controls,
        "independent_recompute": independent,
        "summary": {
            "mutation_count": len(mutations),
            "x19_false_accepts": false_accepts,
            "strict_rejections": strict_rejections,
            "legal_control_count": len(legal_controls),
            "legal_controls_accepted": legal_accepts,
            "independent_row_count": independent["row_count"],
            "independent_algebraic_max_relative_error": independent["algebraic_max_relative_error"],
            "independent_geometry_max_relative_error": independent["geometry_max_relative_error"],
            "gate_pass": (
                x19_canonical["rc"] == 0
                and canonical_verdict["accepted"]
                and false_accepts == len(mutations)
                and strict_rejections == len(mutations)
                and legal_accepts == len(legal_controls)
                and independent["algebraic_max_relative_error"] <= 1.0e-12
                and independent["geometry_max_relative_error"] <= independent["geometry_tolerance"]
            ),
        },
        "findings": [
            {
                "id": "X186-F1",
                "severity": "HIGH",
                "title": "Saved X19 evidence is not compared with the recomputed report",
                "evidence": f"X19 --check falsely accepted {false_accepts}/{len(mutations)} predeclared saved-artifact mutations.",
                "impact": "Arbitrary saved numeric results, summaries, verdicts, and provenance can be changed while --check still reports PASS.",
                "remediation": "Compare the complete saved object to a fresh report, excluding only the documented non-deterministic wall_s field; authenticate the saved stable hash.",
            },
            {
                "id": "X186-F2",
                "severity": "HIGH",
                "title": "Source and payload provenance are not authenticated by the X19 check",
                "evidence": "M08-M11 changed source hash, source commit, payload hash, and density; all were falsely accepted.",
                "impact": "A saved report can claim a different raw source or normalization density without detection.",
                "remediation": "Bind the source path, source commit, source file hash, extract hash, and density to the audited values.",
            },
            {
                "id": "X186-F3",
                "severity": "MEDIUM",
                "title": "Scope, stationarity, lane, and type semantics are unchecked",
                "evidence": "M03, M04, M07, and M14-M16 were falsely accepted.",
                "impact": "A transient can be relabeled stationary, a failed report can be saved as all_pass, and bool/int confusion can pass silently.",
                "remediation": "Use duplicate-key-safe JSON parsing and recursive type-sensitive comparison; gate stationarity and scope fields explicitly.",
            },
            {
                "id": "X186-F4",
                "severity": "MEDIUM",
                "title": "Existing X19 tests do not test saved-artifact tampering",
                "evidence": "The target suite passes 20/20 while the real --check accepts all 16 saved-artifact mutations.",
                "impact": "The test suite checks extract tampering but not the evidence file that users actually consume.",
                "remediation": "Add saved-artifact mutation tests and legal serialization controls; keep the existing extract-tamper tests.",
            },
        ],
        "checks_not_run": [
            "Flow-solver execution, stationarity, grid convergence, and experimental C_T accuracy.",
            "Independent reproduction of the original X12 force histories.",
            "External primary-source verification of the experimental anchor.",
            "Different-model independent review.",
        ],
        "overstated_claims": [
            "X19 --check establishes saved-artifact integrity; it only compares the saved stable_sha256 string.",
            "The short X12 force rows are valid steady C_T values; X19 correctly labels them not_stationary.",
        ],
        "independence_limitations": [
            "Same repository and executor; no different-model review.",
            "The target implementation is used to regenerate the canonical report and to replay its checker.",
            "Force arithmetic and summary logic are independently recomputed; geometry is cross-checked by a separately coded dense frustum integration.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X19_EVIDENCE_GATE",
    }
    report["stable_sha256"] = canonical_sha256(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    independent = report["independent_recompute"]
    lines = [
        "# X186 — adversarial audit of the X19 evidence gate",
        "",
        "## 1. Case and contract",
        "",
        "X19 recomputes variant-aware wetted-area normalizations for seven short X12 force arms. Its CLI offers `--check`, which should reject a saved evidence file that differs from the report recomputed from the authenticated raw extract. The audit contract is: canonical accepted, 16 predeclared semantic mutations rejected, and eight serialization-only controls accepted.",
        "",
        "## 2. Method",
        "",
        "The real X19 checker was replayed against the canonical file and each mutated saved file. A separate strict gate parses JSON without duplicate keys or non-finite constants, compares the complete object with type and float-bit sensitivity, ignores only top-level `wall_s`, authenticates `stable_sha256`, and binds the source path/commit/hash. Force arithmetic, summaries, and verdicts were independently recomputed; a separately coded 50,000-panel-per-segment frustum integration cross-checked geometry.",
        "",
        "## 3. Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X19 canonical `--check` rc | {report['canonical']['x19_check']['rc']} |",
        f"| X19 mutation false accepts | {summary['x19_false_accepts']}/{summary['mutation_count']} |",
        f"| X186 strict mutation rejections | {summary['strict_rejections']}/{summary['mutation_count']} |",
        f"| X186 legal controls accepted | {summary['legal_controls_accepted']}/{summary['legal_control_count']} |",
        f"| independent force rows | {independent['row_count']} |",
        f"| independent arithmetic max relative error | {independent['algebraic_max_relative_error']:.3e} |",
        f"| dense geometry max relative error | {independent['geometry_max_relative_error']:.3e} |",
        "",
        "### Mutation replay",
        "",
        "| id | severity | mutated field | X19 rc | X19 false accept | strict reject |",
        "|---|---|---|---:|---|---|",
    ]
    for item in report["mutations"]:
        lines.append(
            f"| {item['id']} | {item['severity']} | `{item['path']}` | {item['x19_rc']} | {item['x19_false_accept']} | {item['strict_reject']} |"
        )
    lines.extend(
        [
            "",
            "### Legal controls",
            "",
            "| control | strict accept |",
            "|---|---|",
        ]
    )
    for item in report["legal_controls"]:
        lines.append(f"| {item['name']} | {item['strict_accept']} |")
    lines.extend(["", "## 4. Figure", "", "No field plot is included because this is a static evidence-integrity audit with zero solver steps; the mutation table and legal-control table are the complete result figures.", "", "## 5. Findings and limitations", ""])
    for finding in report["findings"]:
        lines.append(f"- **{finding['id']} ({finding['severity']}) — {finding['title']}.** {finding['evidence']} {finding['impact']} Remediation: {finding['remediation']}")
    lines.extend(["", "Checks not run:"])
    lines.extend(f"- {item}" for item in report["checks_not_run"])
    lines.extend(["", "Independence limitations:"])
    lines.extend(f"- {item}" for item in report["independence_limitations"])
    lines.extend(
        [
            "",
            "## 6. Error judgment and disposition",
            "",
            f"The independent arithmetic maximum relative error is **{independent['algebraic_max_relative_error']:.3e}**, below the predeclared `1e-12` threshold. The dense geometry cross-check maximum relative error is **{independent['geometry_max_relative_error']:.3e}**, below its separate `1e-6` quadrature tolerance. These are evidence-consistency errors, not errors against the SUBOFF experimental anchor; the question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.",
            "",
            f"**Disposition: {report['disposition']}.** The strict gate passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    report = build_report()
    if args.check:
        if not args.out.exists():
            print("CHECK FAIL: saved audit evidence is missing")
            return 1
        saved = strict_load(args.out)
        differences = strict_differences(saved, report)
        if differences:
            print("CHECK FAIL")
            for difference in differences[:20]:
                print(difference)
            return 1
        print("CHECK PASS")
        print(f"stable_sha256={report['stable_sha256']}")
        print(f"gate_pass={report['summary']['gate_pass']}")
        return 0 if report["summary"]["gate_pass"] else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(f"WROTE gate_pass={report['summary']['gate_pass']} stable_sha256={report['stable_sha256']}")
    return 0 if report["summary"]["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
