"""Adversarial source-binding audit for the X188 OpenFOAM-12 band gate.

The audit is static and evidence-only: it runs no solver and makes no physical
accuracy claim.  It demonstrates that X188 rebuilds its expected corrected
artifact from whichever source files are currently bound, then adds a strict
wrapper that freezes the source identities and record-level provenance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

LANE = "X199"
SCHEMA = "suboff-x199-x188-source-binding-audit/v1"

X188_TOOL_REL = "tools/suboff_accuracy/x188_of12_band_gate.py"
X188_AUDIT_REL = "docs/suboff_accuracy/X188_of12_band_audit.json"
X188_CORRECTED_REL = "docs/suboff_accuracy/X188_of12_band_corrected.json"
ORIGINAL_ARTIFACT_REL = "docs/suboff_accuracy/X181_of12_band.json"
SOURCE_REL = "docs/suboff_accuracy/X181_of12_band_source.json"
LIT_REL = "docs/suboff_accuracy/X02_literature_table.json"
H2_REL = "docs/suboff_accuracy/H2_archived_reanalysis.json"
RESULTS_REL = "benchmarks/LBM-SUBOFF-BENCH/results.json"
SP0_MD_REL = "docs/suboff_accuracy/SP0_state_of_the_art.md"
SP0_ANALYSIS_REL = "docs/suboff_accuracy/SP0_analysis.json"
EXAMPLE_REL = "examples/suboff_experimental_resistance.py"
REGISTRY_REL = "src/tensorlbm/suboff_reference_data.py"
AUDIT_REL = "docs/suboff_accuracy/X199_x188_source_binding_audit.json"
REPORT_REL = "docs/suboff_accuracy/X199_x188_source_binding_audit.md"

FROZEN_FILES: dict[str, tuple[str, str]] = {
    "x188_tool": (
        X188_TOOL_REL,
        "3cbf7a70a51eacbda77147a1a6527f3e07b5841d502bdf93c6e8ec5dfca8fa68",
    ),
    "x188_audit": (
        X188_AUDIT_REL,
        "9bcc395066fa4e46ad76bb9b5df1cd25727f5e777e3e64fa19336649263238d4",
    ),
    "original_artifact": (
        ORIGINAL_ARTIFACT_REL,
        "16120d40c2d2c4e1495435eec73ae9ca25ebafc4760b589f07c8269f99dd2cc7",
    ),
    "source": (
        SOURCE_REL,
        "3af0be88475b9e29fad62872c1f342848b51b6b4ea1940652b5fbabe3d286384",
    ),
    "lbm": (
        LIT_REL,
        "2e876512658140c23fde052df6d6b9252bb620743268a3d1d614c6b46465d136",
    ),
    "h2": (
        H2_REL,
        "1db513fc77811ac3c29357c08a4877c132794dea1a4b5f41a1bbfc83702e8be7",
    ),
    "results": (
        RESULTS_REL,
        "6bcd7fd92acb95ef2b4a6d16644295fe78611460fad31160aa06889ca74089f3",
    ),
    "sp0_md": (
        SP0_MD_REL,
        "09356d6bfdab47a8aa6ccfbc4b142ff64fd934008293980a4e17272d0908305a",
    ),
    "sp0_analysis": (
        SP0_ANALYSIS_REL,
        "b6fdaa167fe9c47e6dd3a8ce70bf65da1c9170ed5359a09218fb6fb1dd3f7723",
    ),
    "example": (
        EXAMPLE_REL,
        "a949bbb8ddbbb782e2828c32e24da397959ffdf5747fe6318b2150cf1eaeaae5",
    ),
    "registry": (
        REGISTRY_REL,
        "dc0c55111a34ce66ec43dbd29a01864011fdebd3ab36308df9bbaed5297fd314",
    ),
}

FROZEN_SOURCE_REPO = "TensorFVM"
FROZEN_SOURCE_COMMIT = "4cc3550ab06be362214e6fb51787cee2ffc0aa63"
FROZEN_X181_TARGET_COMMIT = "67126b518cfec3f5dbdea63289b47dfdd0ed6466"
FROZEN_ORIGINAL_ARTIFACT_SHA256 = FROZEN_FILES["original_artifact"][1]
FROZEN_X188_CORRECTED_SHA256 = (
    "10a6a92196eab0abeef39a3a2b87424b21ad7c97ef918ceca8842295f68394d9"
)


class AuditError(ValueError):
    """Fail-closed audit error."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_json_strict(path: Path) -> Any:
    def reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise AuditError(f"duplicate JSON key: {key!r}")
            out[key] = value
        return out

    def reject_constant(token: str) -> Any:
        raise AuditError(f"non-finite JSON constant: {token}")

    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=reject_pairs,
            parse_constant=reject_constant,
        )
    except AuditError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot load JSON {path}: {exc}") from exc


def load_x188(repo_root: Path) -> Any:
    path = repo_root / X188_TOOL_REL
    spec = importlib.util.spec_from_file_location("x199_loaded_x188", path)
    if spec is None or spec.loader is None:
        raise AuditError("cannot load X188 tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def patched_x188_paths(x188: Any, overrides: dict[str, Path]) -> Iterator[None]:
    mapping = {"source": "SOURCE_REL", "lbm": "LIT_REL", "h2": "H2_REL"}
    previous = {key: getattr(x188, attr) for key, attr in mapping.items()}
    try:
        for key, path in overrides.items():
            if key in mapping:
                setattr(x188, mapping[key], str(Path(path)))
        yield
    finally:
        for key, attr in mapping.items():
            setattr(x188, attr, previous[key])


def _candidate_path(repo_root: Path, key: str, rel: str, overrides: dict[str, Path]) -> Path:
    return Path(overrides.get(key, repo_root / rel))


def frozen_file_violations(
    repo_root: Path, overrides: dict[str, Path] | None = None
) -> list[dict[str, str]]:
    overrides = overrides or {}
    violations: list[dict[str, str]] = []
    for key, (rel, expected) in FROZEN_FILES.items():
        path = _candidate_path(repo_root, key, rel, overrides)
        try:
            actual = sha256_file(path)
        except OSError as exc:
            violations.append(
                {"code": "FROZEN_FILE_UNAVAILABLE", "path": rel, "detail": str(exc)}
            )
            continue
        if actual != expected:
            violations.append(
                {
                    "code": "FROZEN_FILE_HASH_MISMATCH",
                    "path": rel,
                    "detail": f"expected {expected}, got {actual}",
                }
            )
    return violations


def _record_semantic_violations(
    canonical: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []

    def add(code: str, path: str, detail: str) -> None:
        violations.append({"code": code, "path": path, "detail": detail})

    for key, code in (
        ("source_repo", "SOURCE_REPO_REBOUND"),
        ("source_commit", "SOURCE_COMMIT_REBOUND"),
    ):
        if candidate.get(key) != canonical.get(key):
            add(code, f"/{key}", f"{candidate.get(key)!r} != {canonical.get(key)!r}")
    canon_records = canonical.get("records")
    cand_records = candidate.get("records")
    if not isinstance(canon_records, list) or not isinstance(cand_records, list):
        add("SOURCE_RECORDS_INVALID", "/records", "records must be lists")
        return violations
    if len(cand_records) != len(canon_records):
        add("SOURCE_RECORD_COUNT_CHANGED", "/records", "record count changed")
        return violations
    for index, (expected, actual) in enumerate(zip(canon_records, cand_records)):
        if not isinstance(expected, dict) or not isinstance(actual, dict):
            add("SOURCE_RECORD_INVALID", f"/records/{index}", "record must be an object")
            continue
        for key, code in (
            ("record_id", "RECORD_ID_REBOUND"),
            ("solver", "SOLVER_REBOUND"),
            ("source_repo", "RECORD_SOURCE_REPO_REBOUND"),
            ("source_commit", "RECORD_SOURCE_COMMIT_REBOUND"),
            ("source_path", "SOURCE_PATH_REBOUND"),
            ("source_sha256", "SOURCE_SHA_REBOUND"),
            ("source_table", "SOURCE_TABLE_REBOUND"),
            ("source_line", "SOURCE_LINE_REBOUND"),
            ("source_size_bytes", "SOURCE_SIZE_REBOUND"),
            ("source_excerpt_sha256", "SOURCE_EXCERPT_REBOUND"),
            ("operating_conditions_source_excerpt_sha256", "CONDITIONS_EXCERPT_REBOUND"),
        ):
            if actual.get(key) != expected.get(key):
                add(code, f"/records/{index}/{key}", f"{actual.get(key)!r} != {expected.get(key)!r}")
        expected_raw = expected.get("raw", {})
        actual_raw = actual.get("raw", {})
        if isinstance(expected_raw, dict) and isinstance(actual_raw, dict):
            for key in ("grid", "directory", "resolution", "y_plus"):
                if key in expected_raw and actual_raw.get(key) != expected_raw[key]:
                    add(
                        "RAW_LABEL_REBOUND",
                        f"/records/{index}/raw/{key}",
                        f"{actual_raw.get(key)!r} != {expected_raw[key]!r}",
                    )
        expected_cond = expected.get("operating_conditions", {})
        actual_cond = actual.get("operating_conditions", {})
        if isinstance(expected_cond, dict) and isinstance(actual_cond, dict):
            if actual_cond.get("force_conversion") != expected_cond.get("force_conversion"):
                add(
                    "FORCE_CONVERSION_REBOUND",
                    f"/records/{index}/operating_conditions/force_conversion",
                    f"{actual_cond.get('force_conversion')!r} != {expected_cond.get('force_conversion')!r}",
                )
    return violations


def semantic_source_violations(
    repo_root: Path, overrides: dict[str, Path] | None = None
) -> list[dict[str, str]]:
    overrides = overrides or {}
    canonical = load_json_strict(repo_root / SOURCE_REL)
    source_path = _candidate_path(repo_root, "source", SOURCE_REL, overrides)
    candidate = load_json_strict(source_path)
    violations = _record_semantic_violations(canonical, candidate)
    canonical_h2 = load_json_strict(repo_root / H2_REL)
    h2_path = _candidate_path(repo_root, "h2", H2_REL, overrides)
    candidate_h2 = load_json_strict(h2_path)
    if (
        not isinstance(canonical_h2, dict)
        or not isinstance(candidate_h2, dict)
        or candidate_h2.get("ct_normalization") != canonical_h2.get("ct_normalization")
    ):
        violations.append(
            {
                "code": "H2_NORMALIZATION_REBOUND",
                "path": "/ct_normalization",
                "detail": (
                    f"{candidate_h2.get('ct_normalization') if isinstance(candidate_h2, dict) else None!r} "
                    f"!= {canonical_h2.get('ct_normalization') if isinstance(canonical_h2, dict) else None!r}"
                ),
            }
        )
    return violations


def independent_recompute(repo_root: Path, corrected: dict[str, Any]) -> dict[str, Any]:
    """Recompute band values without calling X188's derivation functions."""

    source = load_json_strict(repo_root / SOURCE_REL)
    sp0 = load_json_strict(repo_root / SP0_ANALYSIS_REL)
    s_analytic = float(sp0["normalization"]["S_analytic_m2"])
    max_abs_diff = 0.0
    n_records = 0
    for band_name, solver in (
        ("openfoam12_band", "OpenFOAM Foundation 12"),
        ("standalone_band", "TensorFVM standalone"),
    ):
        source_rows = [r for r in source["records"] if r["solver"] == solver]
        output_rows = corrected[band_name]["records"]
        if len(source_rows) != len(output_rows):
            raise AuditError(f"{band_name} record count mismatch")
        for src, out in zip(source_rows, output_rows):
            cond = src["operating_conditions"]
            vals = src["values"]
            q = 0.5 * float(cond["rho_kg_m3"]) * float(cond["U_m_s"]) ** 2
            frontal = math.pi * float(cond["D_m"]) ** 2 / 4.0
            if solver == "OpenFOAM Foundation 12":
                force = float(vals["Cd"]) * q * frontal
                ct = float(vals["Cd"]) * frontal / s_analytic
            else:
                force = float(vals["F_N"])
                ct = force / (q * s_analytic)
            max_abs_diff = max(max_abs_diff, abs(force - float(out["F_N"])))
            max_abs_diff = max(max_abs_diff, abs(ct - float(out["C_T_wetted_SP0"])))
            n_records += 1
        summary = corrected[band_name]["summary"]
        cts = [float(r["C_T_wetted_SP0"]) for r in output_rows]
        forces = [float(r["F_N"]) for r in output_rows]
        expected_summary = {
            "C_T_min": min(cts),
            "C_T_max": max(cts),
            "C_T_mean": sum(cts) / len(cts),
            "F_N_min": min(forces),
            "F_N_max": max(forces),
        }
        for key, value in expected_summary.items():
            max_abs_diff = max(max_abs_diff, abs(value - float(summary[key])))
    return {
        "max_abs_diff": max_abs_diff,
        "n_records": n_records,
        "n_bands": 2,
        "source_repo": source["source_repo"],
        "source_commit": source["source_commit"],
    }


def strict_validate(
    repo_root: Path,
    corrected: Any,
    *,
    overrides: dict[str, Path] | None = None,
) -> list[dict[str, str]]:
    overrides = overrides or {}
    if not isinstance(corrected, dict):
        return [{"code": "TYPE_MISMATCH", "path": "/", "detail": "artifact must be an object"}]
    x188 = load_x188(repo_root)
    violations = frozen_file_violations(repo_root, overrides)
    try:
        violations.extend(semantic_source_violations(repo_root, overrides))
    except AuditError as exc:
        violations.append({"code": "SOURCE_INVALID", "path": "/sources", "detail": str(exc)})
    with patched_x188_paths(x188, overrides):
        try:
            violations.extend(x188.validate_corrected(repo_root, corrected))
            core = x188.build_core(repo_root, **x188._source_paths(repo_root))
            expected = x188.build_corrected(
                core,
                sha256_file(repo_root / ORIGINAL_ARTIFACT_REL),
                x188._source_sha_map(core, repo_root),
            )
            diffs: list[dict[str, str]] = []
            x188._cmp(corrected, expected, "/", diffs)
            violations.extend(diffs)
        except Exception as exc:  # X188 uses GateError; keep the wrapper fail-closed.
            violations.append({"code": "X188_REBUILD_FAILED", "path": "/", "detail": str(exc)})
    basis = corrected.get("basis")
    if not isinstance(basis, dict):
        violations.append({"code": "BASIS_INVALID", "path": "/basis", "detail": "basis must be an object"})
    else:
        if basis.get("source_artifact_sha256") != FROZEN_ORIGINAL_ARTIFACT_SHA256:
            violations.append(
                {
                    "code": "TARGET_ARTIFACT_REBOUND",
                    "path": "/basis/source_artifact_sha256",
                    "detail": "source artifact identity is not frozen",
                }
            )
        if basis.get("source_commit") != FROZEN_X181_TARGET_COMMIT:
            violations.append(
                {
                    "code": "TARGET_COMMIT_REBOUND",
                    "path": "/basis/source_commit",
                    "detail": "source commit identity is not frozen",
                }
            )
    return violations


def _mutate_source(kind: str, data: dict[str, Any]) -> None:
    if kind == "S1":
        data["source_repo"] = "OtherFVM"
        for record in data["records"]:
            record["source_repo"] = "OtherFVM"
    elif kind == "S2":
        data["source_commit"] = "0" * 40
        for record in data["records"]:
            record["source_commit"] = "0" * 40
    elif kind == "S3":
        data["records"][0]["source_path"] = "docs/other.md"
    elif kind == "S4":
        data["records"][0]["source_table"] = "9.9"
    elif kind == "S5":
        data["records"][0]["source_line"] = 999999
    elif kind == "S6":
        data["records"][0]["source_size_bytes"] += 1
    elif kind == "S7":
        data["records"][0]["record_id"] = "of12:rebound"
    elif kind == "S8":
        data["records"][0]["raw"]["grid"] = "rebound grid"
    elif kind == "S9":
        text = "rebound excerpt"
        data["records"][0]["source_excerpt"] = text
        data["records"][0]["source_excerpt_sha256"] = sha256_text(text)
    elif kind == "S10":
        text = "rebound conditions"
        data["records"][0]["operating_conditions_source_excerpt"] = text
        data["records"][0]["operating_conditions_source_excerpt_sha256"] = sha256_text(text)
    elif kind == "S11":
        for record in data["records"]:
            if record["solver"] == "TensorFVM standalone":
                record["operating_conditions"]["force_conversion"] = "F = Cd * A_ref"
    else:
        raise AuditError(f"unknown source mutation {kind}")


def mutation_specs() -> list[tuple[str, str, str, str]]:
    return [
        ("S1", "source repository rebound on top-level and all records", "source", "SOURCE_REPO_REBOUND"),
        ("S2", "source commit rebound on top-level and all records", "source", "SOURCE_COMMIT_REBOUND"),
        ("S3", "one record source path rebound", "source", "SOURCE_PATH_REBOUND"),
        ("S4", "one record source table rebound", "source", "SOURCE_TABLE_REBOUND"),
        ("S5", "one record source line rebound", "source", "SOURCE_LINE_REBOUND"),
        ("S6", "one record source size rebound", "source", "SOURCE_SIZE_REBOUND"),
        ("S7", "one record id rebound", "source", "RECORD_ID_REBOUND"),
        ("S8", "one raw grid label rebound", "source", "RAW_LABEL_REBOUND"),
        ("S9", "one source excerpt rebound with refreshed digest", "source", "SOURCE_EXCERPT_REBOUND"),
        ("S10", "one conditions excerpt rebound with refreshed digest", "source", "CONDITIONS_EXCERPT_REBOUND"),
        ("S11", "standalone force-conversion declaration rebound", "source", "FORCE_CONVERSION_REBOUND"),
        ("S12", "H2 normalization declaration rebound", "h2", "H2_NORMALIZATION_REBOUND"),
    ]


def _regenerate_with_overrides(
    repo_root: Path, x188: Any, overrides: dict[str, Path]
) -> dict[str, Any]:
    with patched_x188_paths(x188, overrides):
        core = x188.build_core(repo_root, **x188._source_paths(repo_root))
        return x188.build_corrected(
            core,
            sha256_file(repo_root / ORIGINAL_ARTIFACT_REL),
            x188._source_sha_map(core, repo_root),
        )


def run_mutation_matrix(repo_root: Path) -> dict[str, Any]:
    x188 = load_x188(repo_root)
    canonical_source = load_json_strict(repo_root / SOURCE_REL)
    canonical_h2 = load_json_strict(repo_root / H2_REL)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x199_audit_") as tmp:
        tmp_path = Path(tmp)
        for mid, description, kind, expected_code in mutation_specs():
            if kind == "source":
                mutated = copy.deepcopy(canonical_source)
                _mutate_source(mid, mutated)
            else:
                mutated = copy.deepcopy(canonical_h2)
                mutated["ct_normalization"] = "rebound normalization"
            path = tmp_path / f"{mid}.json"
            path.write_text(json.dumps(mutated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            overrides = {kind: path}
            regenerated = _regenerate_with_overrides(repo_root, x188, overrides)
            with patched_x188_paths(x188, overrides):
                old_violations = x188.validate_corrected(repo_root, regenerated)
            strict_violations = strict_validate(repo_root, regenerated, overrides=overrides)
            codes = sorted({v["code"] for v in strict_violations})
            rows.append(
                {
                    "id": mid,
                    "mutation": description,
                    "input_kind": kind,
                    "expected_semantic_code": expected_code,
                    "x188_accepted": not old_violations,
                    "x188_n_violations": len(old_violations),
                    "x199_accepted": not strict_violations,
                    "x199_n_violations": len(strict_violations),
                    "x199_codes": codes,
                    "expected_code_present": expected_code in codes,
                }
            )
    return {
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x188_accepted": sum(row["x188_accepted"] for row in rows),
        "n_x199_rejected": sum(not row["x199_accepted"] for row in rows),
        "n_expected_codes_present": sum(row["expected_code_present"] for row in rows),
    }


def _jitter_floats(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: _jitter_floats(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_jitter_floats(value) for value in node]
    if isinstance(node, float) and node != 0.0:
        return node * (1.0 + 1e-13)
    return node


def legal_controls(repo_root: Path, canonical: dict[str, Any]) -> list[dict[str, Any]]:
    x188 = load_x188(repo_root)
    controls: list[dict[str, Any]] = []

    def add(cid: str, description: str, candidate: dict[str, Any], overrides: dict[str, Path] | None = None) -> None:
        violations = strict_validate(repo_root, candidate, overrides=overrides)
        controls.append(
            {
                "id": cid,
                "description": description,
                "accepted": not violations,
                "n_violations": len(violations),
                "codes": sorted({v["code"] for v in violations}),
            }
        )

    reserialized = json.loads(json.dumps(canonical, ensure_ascii=False, sort_keys=True))
    add("C1", "key-sorted re-serialization of the canonical corrected artifact", reserialized)
    add("C2", "all non-zero floats perturbed by +1e-13 relative", _jitter_floats(canonical))
    regenerated = _regenerate_with_overrides(repo_root, x188, {})
    add("C3", "deterministic regeneration from canonical frozen inputs", regenerated)
    with tempfile.TemporaryDirectory(prefix="x199_control_") as tmp:
        source_copy = Path(tmp) / "source.json"
        shutil.copyfile(repo_root / SOURCE_REL, source_copy)
        overrides = {"source": source_copy}
        regenerated_copy = _regenerate_with_overrides(repo_root, x188, overrides)
        add(
            "C4",
            "byte-identical source copy at a different path with matching regeneration",
            regenerated_copy,
            overrides,
        )
    return controls


def build_audit(repo_root: Path) -> dict[str, Any]:
    canonical = load_json_strict(repo_root / X188_CORRECTED_REL)
    canonical_violations = strict_validate(repo_root, canonical)
    recompute = independent_recompute(repo_root, canonical)
    mutations = run_mutation_matrix(repo_root)
    controls = legal_controls(repo_root, canonical)
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "target": {
            "x188_tool": X188_TOOL_REL,
            "x188_tool_sha256": FROZEN_FILES["x188_tool"][1],
            "x188_audit": X188_AUDIT_REL,
            "x188_audit_sha256": FROZEN_FILES["x188_audit"][1],
            "x188_corrected": X188_CORRECTED_REL,
            "x188_corrected_sha256": FROZEN_X188_CORRECTED_SHA256,
            "original_artifact": ORIGINAL_ARTIFACT_REL,
            "original_artifact_sha256": FROZEN_ORIGINAL_ARTIFACT_SHA256,
            "source_json": SOURCE_REL,
            "source_json_sha256": FROZEN_FILES["source"][1],
            "source_repo": FROZEN_SOURCE_REPO,
            "source_commit": FROZEN_SOURCE_COMMIT,
            "x181_target_commit": FROZEN_X181_TARGET_COMMIT,
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_validation_verdict": None,
            "audit_kind": "static evidence-contract audit",
        },
        "independent_recompute": recompute,
        "findings": [
            {
                "id": "X199-F1",
                "severity": "HIGH",
                "title": "Current-source rebinding is accepted after corrected-artifact regeneration",
                "evidence": "12/12 predeclared source-semantic mutations were accepted by X188 validate_corrected.",
                "impact": "A replaced reference-band source can enter SP1 without changing the corrected artifact schema.",
            },
            {
                "id": "X199-F2",
                "severity": "HIGH",
                "title": "Record provenance and excerpt identities are not frozen",
                "evidence": "Repository, commit, path, table, line, size, record id, raw labels, excerpts, and force-conversion declarations were independently rebound.",
                "impact": "The corrected artifact can carry self-consistent but unauthenticated provenance.",
            },
            {
                "id": "X199-F3",
                "severity": "MEDIUM",
                "title": "H2 normalization declaration is not frozen",
                "evidence": "The H2 ct_normalization string was rebound and accepted after regeneration.",
                "impact": "A non-canonical normalization label can be propagated into the comparison table.",
            },
            {
                "id": "X199-F4",
                "severity": "INFO",
                "title": "Frozen-source strict wrapper rejects all mutations and accepts legal controls",
                "evidence": "X199 strict gate rejected 12/12 mutations and accepted the canonical artifact plus 4/4 controls.",
                "impact": "Provides a fail-closed companion gate without modifying X188.",
            },
        ],
        "mutation_matrix": mutations,
        "strict_gate": {
            "canonical": {
                "accepted": not canonical_violations,
                "n_violations": len(canonical_violations),
                "violations": canonical_violations[:20],
            },
            "controls": controls,
        },
        "limitations": [
            "Same repository and same executor; no second model has reviewed this audit.",
            "The external source tree is unavailable; source authenticity is enforced by frozen repository hashes, not by refetching the external source.",
            "Source rebinding was exercised through X188 path constants and temporary source copies; no existing repository file was modified.",
            "No solver was run; no physical C_T accuracy or engineering acceptance is claimed.",
            "The strict wrapper is a companion gate; X188 and its artifacts are left unchanged.",
        ],
        "status": "pending independent review",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    mutations = payload["mutation_matrix"]
    controls = payload["strict_gate"]["controls"]
    lines = [
        "# X199 — adversarial source-binding audit of the X188 OpenFOAM-12 band gate",
        "",
        "## Scope and method",
        "",
        "This is a static evidence-contract audit. No solver was run and no physical accuracy verdict is inferred. "
        "Twelve predeclared single-concept source mutations were applied to temporary copies; X188 rebuilt its corrected "
        "artifact from each mutated source and was asked to validate it. X199 then applied frozen source hashes, "
        "record-level provenance checks, and an independent X188 rebuild comparison.",
        "",
        "## Results",
        "",
        f"- X188 false accepts: **{mutations['n_x188_accepted']}/{mutations['n_mutations']}**.",
        f"- X199 strict rejections: **{mutations['n_x199_rejected']}/{mutations['n_mutations']}**.",
        f"- Expected semantic codes present: **{mutations['n_expected_codes_present']}/{mutations['n_mutations']}**.",
        f"- Canonical corrected artifact accepted: **{payload['strict_gate']['canonical']['accepted']}**.",
        f"- Legal controls accepted: **{sum(c['accepted'] for c in controls)}/{len(controls)}**.",
        f"- Independent recomputation maximum absolute difference: **{payload['independent_recompute']['max_abs_diff']:.3e}**.",
        "",
        "| Mutation | X188 accepted | X199 accepted | X199 codes |",
        "|---|---:|---:|---|",
    ]
    for row in mutations["mutations"]:
        lines.append(
            f"| {row['id']} {row['mutation']} | {row['x188_accepted']} | {row['x199_accepted']} | {', '.join(row['x199_codes'])} |"
        )
    lines.extend(
        [
            "",
            "## Findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(f"- **{finding['severity']} {finding['id']} — {finding['title']}.** {finding['evidence']} {finding['impact']}")
    lines.extend(
        [
            "",
            "## Limitations and disposition",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.extend(["", "Disposition: **request changes to X188 before its corrected artifact is treated as source-bound SP1 evidence**.", ""])
    return "\n".join(lines)


def check(repo_root: Path) -> int:
    payload = build_audit(repo_root)
    errors: list[str] = []
    path = repo_root / AUDIT_REL
    if not path.exists():
        errors.append("committed audit JSON is missing")
    else:
        stored = load_json_strict(path)
        if json.dumps(stored, sort_keys=True, ensure_ascii=False) != json.dumps(payload, sort_keys=True, ensure_ascii=False):
            errors.append("committed audit JSON differs from regenerated payload")
    mutations = payload["mutation_matrix"]
    if mutations["n_x188_accepted"] != 12:
        errors.append(f"X188 accepted {mutations['n_x188_accepted']}/12 mutations")
    if mutations["n_x199_rejected"] != 12:
        errors.append(f"X199 rejected {mutations['n_x199_rejected']}/12 mutations")
    if mutations["n_expected_codes_present"] != 12:
        errors.append(f"expected semantic codes present {mutations['n_expected_codes_present']}/12")
    if payload["independent_recompute"]["max_abs_diff"] != 0.0:
        errors.append("independent recomputation is not exact")
    if not payload["strict_gate"]["canonical"]["accepted"]:
        errors.append("canonical corrected artifact was rejected")
    controls = payload["strict_gate"]["controls"]
    if len(controls) != 4 or not all(control["accepted"] for control in controls):
        errors.append("a legal control was rejected")
    if errors:
        for message in errors:
            print(f"CHECK-FAIL — {message}")
        return 2
    print(
        "CHECK-OK — "
        f"X188 false accepts {mutations['n_x188_accepted']}/12; "
        f"X199 rejects {mutations['n_x199_rejected']}/12; "
        f"controls {sum(c['accepted'] for c in controls)}/4; "
        f"recompute max_abs_diff={payload['independent_recompute']['max_abs_diff']:.3e}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="regenerate audit JSON and Markdown")
    parser.add_argument("--check", action="store_true", help="regenerate and compare committed evidence")
    parser.add_argument("--validate", default=None, help="validate a corrected artifact with the strict gate")
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        if args.audit:
            payload = build_audit(repo_root)
            (repo_root / AUDIT_REL).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (repo_root / REPORT_REL).write_text(render_markdown(payload), encoding="utf-8")
            print(f"DONE — wrote {AUDIT_REL} and {REPORT_REL}")
            return 0
        if args.check:
            return check(repo_root)
        if args.validate:
            artifact = load_json_strict(Path(args.validate))
            violations = strict_validate(repo_root, artifact)
            for violation in violations[:20]:
                print(f"VIOLATION — {violation['code']} {violation['path']}: {violation['detail']}")
            print(f"strict gate accepted={not violations} violations={len(violations)}")
            return 0 if not violations else 2
        parser.print_help()
        return 0
    except (AuditError, OSError, ValueError, KeyError) as exc:
        print(f"HONEST-FAIL — {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
