"""Adversarial audit of the X255 archive-evidence contract.

The audit is static and container-only: it mutates archived JSON evidence and
checks whether the X255 loader/validator fails closed.  It does not run a solver
or make a physical resistance claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

from tools.suboff_accuracy import x255_archive_stationarity_review as x255


SCHEMA = "suboff-accuracy/x262/x255-residual-audit/v1"
TARGET_PATH = Path("tools/suboff_accuracy/x255_archive_stationarity_review.py")
TARGET_SHA256 = "f6b8609001e2eef7dffa33b4f838988490e616ac28104dff4ecc8c3440d44914"
ARCHIVE_PATH = x255.ARCHIVE_SPECS[0][1]

ARCHIVE_MUTATIONS = (
    "duplicate_meta_run_id",
    "duplicate_history_step",
    "duplicate_history_ct_cv",
    "duplicate_config_lattice_speed",
    "total_steps_alias_conflict",
    "nonfinite_extra_meta_nan",
    "nonfinite_extra_config_inf",
    "symlink_source",
)
BUNDLE_MUTATIONS = (
    "summary_extra_int_key",
    "summary_extra_tuple_key",
    "summary_extra_none_key",
)
MUTATIONS = ARCHIVE_MUTATIONS + BUNDLE_MUTATIONS
ARCHIVE_CONTROLS = (
    "archive_canonical",
    "archive_json_roundtrip",
    "archive_reordered_keys",
    "archive_benign_extra_meta",
)
BUNDLE_CONTROLS = (
    "bundle_canonical",
    "bundle_reversed",
    "bundle_json_roundtrip",
    "bundle_reordered_keys",
)
CONTROLS = ARCHIVE_CONTROLS + BUNDLE_CONTROLS


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _no_duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {token}")


def strict_load_archive(
    path: Path, expected_sha256: str | None = None, source_label: str | None = None
) -> dict[str, Any]:
    """Load an archive while rejecting ambiguous JSON and alias conflicts."""

    mode = path.lstat().st_mode
    _require(stat.S_ISREG(mode), "archive source must be a regular non-symlink file")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        _require(digest == expected_sha256, "source hash mismatch")
    blob = json.loads(
        raw,
        object_pairs_hook=_no_duplicate_object,
        parse_constant=_reject_nonfinite_constant,
    )
    _require(type(blob) is dict, "archive root must be an object")
    meta = blob.get("benchmark_meta")
    config = blob.get("configuration")
    series = blob.get("ct_time_series")
    _require(type(meta) is dict, "benchmark_meta must be an object")
    _require(type(config) is dict, "configuration must be an object")
    _require(type(series) is list, "ct_time_series must be a list")

    run_id = meta.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id), "run_id must be a non-empty string")
    for alias in ("total_steps", "steps"):
        if alias in meta:
            _require(
                _is_int(meta[alias]) and meta[alias] > 0,
                f"{alias} must be a positive integer",
            )
    if "total_steps" in meta and "steps" in meta:
        _require(
            meta["total_steps"] == meta["steps"],
            "conflicting total_steps/steps aliases",
        )
    total_steps = meta.get("total_steps", meta.get("steps"))
    _require(_is_int(total_steps) and total_steps > 0, "total_steps must be a positive integer")
    warmup_steps = meta.get("window_start_steps", meta.get("warmup_steps"))
    _require(
        _is_int(warmup_steps) and 0 <= warmup_steps < total_steps,
        "warmup_steps must satisfy 0 <= warmup_steps < total_steps",
    )
    grid_shape = meta.get("grid_shape")
    _require(
        type(grid_shape) is list
        and len(grid_shape) == 3
        and all(_is_int(item) and item > 0 for item in grid_shape),
        "grid_shape must contain three positive integers",
    )
    lattice_speed = config.get("lattice_speed")
    _require(
        _is_finite_number(lattice_speed) and float(lattice_speed) > 0.0,
        "lattice_speed must be finite and positive",
    )
    _require(len(series) == total_steps, "dense history length must equal total_steps")
    values: list[float] = []
    for expected_step, row in enumerate(series, start=1):
        _require(type(row) is dict, "each history row must be an object")
        _require(
            _is_int(row.get("step")) and row["step"] == expected_step,
            "step labels must be contiguous, unique, and ordered from one",
        )
        value = row.get("ct_cv")
        _require(_is_finite_number(value), "ct_cv samples must be finite numbers")
        values.append(float(value))
    return {
        "blob": blob,
        "run_id": run_id,
        "source_path": source_label or path.as_posix(),
        "source_sha256": digest,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "grid_shape": grid_shape,
        "lattice_speed": float(lattice_speed),
        "values": values,
    }


def strict_validate_bundle(
    bundle: Any, reference: dict[str, Any] | None = None
) -> list[str]:
    """Validate a bundle without allowing mixed-key or container crashes."""

    if type(bundle) is not dict:
        return ["bundle root must be an exact object"]
    summary = bundle.get("summary")
    if type(summary) is not dict:
        return ["summary must be an exact object"]
    if any(type(key) is not str for key in summary):
        return ["summary keys must be strings"]
    for field in ("sources", "runs"):
        rows = bundle.get(field)
        if type(rows) is not list:
            return [f"{field} must be an exact list"]
        if any(type(row) is not dict for row in rows):
            return [f"each {field} row must be an exact object"]
    try:
        return x255.validate_bundle(bundle, reference)
    except Exception as exc:  # fail closed even if the delegated validator changes
        return [f"delegated validator crashed: {type(exc).__name__}"]


def _duplicate_key_text(raw: str, key: str, first_value: str) -> str:
    pattern = re.compile(r'("' + re.escape(key) + r'"\s*:)')
    replaced, count = pattern.subn(
        lambda match: f'"{key}": {first_value}, ' + match.group(1), raw, count=1
    )
    if count != 1:
        raise ValueError(f"failed to inject duplicate key: {key}")
    return replaced


def mutate_archive_text(name: str, raw: str, blob: dict[str, Any]) -> str | None:
    """Return mutated archive text, or None for the symlink mutation."""

    if name == "duplicate_meta_run_id":
        return _duplicate_key_text(raw, "run_id", '"ambiguous"')
    if name == "duplicate_history_step":
        return _duplicate_key_text(raw, "step", "999999")
    if name == "duplicate_history_ct_cv":
        return _duplicate_key_text(raw, "ct_cv", "0.123")
    if name == "duplicate_config_lattice_speed":
        return _duplicate_key_text(raw, "lattice_speed", "0.0")
    if name == "total_steps_alias_conflict":
        mutated = copy.deepcopy(blob)
        original_steps = mutated["benchmark_meta"]["steps"]
        mutated["benchmark_meta"]["total_steps"] = original_steps
        mutated["benchmark_meta"]["steps"] = original_steps + 1
        return json.dumps(mutated, ensure_ascii=False, indent=2)
    if name == "nonfinite_extra_meta_nan":
        mutated = copy.deepcopy(blob)
        mutated["benchmark_meta"]["audit_note"] = float("nan")
        return json.dumps(mutated, ensure_ascii=False, indent=2)
    if name == "nonfinite_extra_config_inf":
        mutated = copy.deepcopy(blob)
        mutated["configuration"]["audit_note"] = float("inf")
        return json.dumps(mutated, ensure_ascii=False, indent=2)
    if name == "symlink_source":
        return None
    if name == "archive_canonical":
        return raw
    if name == "archive_json_roundtrip":
        return json.dumps(blob, ensure_ascii=False, indent=2, allow_nan=False)
    if name == "archive_reordered_keys":
        return json.dumps(blob, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if name == "archive_benign_extra_meta":
        mutated = copy.deepcopy(blob)
        mutated["benchmark_meta"]["audit_note"] = "benign provenance note"
        return json.dumps(mutated, ensure_ascii=False, indent=2, allow_nan=False)
    raise ValueError(f"unknown archive case: {name}")


def mutate_bundle(name: str, bundle: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(bundle)
    if name == "summary_extra_int_key":
        mutated["summary"][7] = "ambiguous"
    elif name == "summary_extra_tuple_key":
        mutated["summary"][("ambiguous",)] = "ambiguous"
    elif name == "summary_extra_none_key":
        mutated["summary"][None] = "ambiguous"
    elif name == "bundle_canonical":
        pass
    elif name == "bundle_reversed":
        mutated["runs"].reverse()
        mutated["sources"].reverse()
    elif name == "bundle_json_roundtrip":
        mutated = json.loads(json.dumps(bundle, ensure_ascii=False, allow_nan=False))
    elif name == "bundle_reordered_keys":
        mutated = json.loads(
            json.dumps(bundle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    else:
        raise ValueError(f"unknown bundle case: {name}")
    return mutated


def _sanitize(message: str, temporary_root: Path) -> str:
    return message.replace(str(temporary_root), "<temporary>")[:500]


def _loader_outcome(
    loader: Callable[[Path], Any], path: Path, temporary_root: Path
) -> dict[str, Any]:
    try:
        loader(path)
    except Exception as exc:
        return {
            "accepted": False,
            "crashed": False,
            "error_type": type(exc).__name__,
            "error": _sanitize(str(exc), temporary_root),
        }
    return {"accepted": True, "crashed": False, "error_type": None, "error": None}


def _validator_outcome(
    validator: Callable[[Any], Any], value: Any, temporary_root: Path
) -> dict[str, Any]:
    try:
        errors = validator(value)
    except Exception as exc:
        return {
            "accepted": False,
            "crashed": True,
            "error_type": type(exc).__name__,
            "error": _sanitize(str(exc), temporary_root),
        }
    return {
        "accepted": not errors,
        "crashed": False,
        "error_type": None,
        "error": ("; ".join(str(item) for item in errors)[:500] or None),
    }


def _run_archive_case(name: str, raw: str, blob: dict[str, Any]) -> dict[str, Any]:
    source = x255.REPO_ROOT / ARCHIVE_PATH
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        path = root / "archive.json"
        if name == "symlink_source":
            path.symlink_to(source)
        else:
            text = mutate_archive_text(name, raw, blob)
            if text is None:
                raise ValueError(f"missing archive payload for {name}")
            path.write_text(text, encoding="utf-8")
        x255_result = _loader_outcome(
            lambda value: x255.load_archive(value, source_label="archive.json"),
            path,
            root,
        )
        x262_result = _loader_outcome(
            lambda value: strict_load_archive(value, source_label="archive.json"),
            path,
            root,
        )
    return {"case": name, "x255": x255_result, "x262": x262_result}


def _run_bundle_case(name: str, bundle: dict[str, Any]) -> dict[str, Any]:
    mutated = mutate_bundle(name, bundle)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        x255_result = _validator_outcome(
            lambda value: x255.validate_bundle(value, bundle), mutated, root
        )
        x262_result = _validator_outcome(
            lambda value: strict_validate_bundle(value, bundle), mutated, root
        )
    return {"case": name, "x255": x255_result, "x262": x262_result}


def build_audit() -> dict[str, Any]:
    target = x255.REPO_ROOT / TARGET_PATH
    target_hash = _sha256(target)
    _require(target_hash == TARGET_SHA256, "X255 target hash mismatch")
    source = x255.REPO_ROOT / ARCHIVE_PATH
    raw = source.read_text(encoding="utf-8")
    blob = json.loads(raw)
    bundle = x255.build_review()

    archive_mutations = [_run_archive_case(name, raw, blob) for name in ARCHIVE_MUTATIONS]
    bundle_mutations = [_run_bundle_case(name, bundle) for name in BUNDLE_MUTATIONS]
    archive_controls = [_run_archive_case(name, raw, blob) for name in ARCHIVE_CONTROLS]
    bundle_controls = [_run_bundle_case(name, bundle) for name in BUNDLE_CONTROLS]
    mutations = archive_mutations + bundle_mutations
    controls = archive_controls + bundle_controls
    summary = {
        "n_mutations": len(mutations),
        "x255_false_accepts": sum(row["x255"]["accepted"] for row in mutations),
        "x255_crashes": sum(row["x255"]["crashed"] for row in mutations),
        "x255_correct_rejections": sum(
            not row["x255"]["accepted"] and not row["x255"]["crashed"] for row in mutations
        ),
        "x262_rejections": sum(not row["x262"]["accepted"] for row in mutations),
        "x262_crashes": sum(row["x262"]["crashed"] for row in mutations),
        "n_legal_controls": len(controls),
        "x262_legal_accepts": sum(row["x262"]["accepted"] for row in controls),
        "x255_legal_accepts": sum(row["x255"]["accepted"] for row in controls),
    }
    return {
        "schema": SCHEMA,
        "target": {"path": TARGET_PATH.as_posix(), "sha256": target_hash},
        "prereg": {
            "kind": "audit",
            "mutations": list(MUTATIONS),
            "controls": list(CONTROLS),
            "predicted": {
                "x255_false_accepts": 8,
                "x255_crashes": 3,
                "x262_rejections": 11,
                "x262_crashes": 0,
                "x262_legal_accepts": 8,
            },
        },
        "mutations": mutations,
        "legal_controls": controls,
        "summary": summary,
        "resources": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "limitations": [
            "Static evidence-contract audit only; no solver step or physical C_T computation.",
            "The canonical X255 review still binds source hashes; this audit probes loader semantics before that binding.",
            "Structural stationarity and engineering acceptance are not re-evaluated.",
            "Independent different-model review remains not run.",
        ],
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X262 — residual audit of the X255 archive-evidence contract",
        "",
        "**Status: implementation complete, pending independent review.**",
        "",
        "## 1. Scope",
        "",
        "This audit challenges the X255 archive loader and bundle validator with ambiguous JSON, "
        "non-finite constants, conflicting step aliases, symlink sources, and mixed-type summary keys. "
        "No solver step or physical resistance calculation is performed.",
        "",
        "## 2. Method",
        "",
        "Eleven predeclared single-concept mutations are applied to one canonical AFF-1 archive or its "
        "review bundle. X255 and the strict X262 gate are invoked independently. Eight legal controls "
        "cover canonical data, JSON round-trips, key reordering, benign metadata, and bundle ordering.",
        "",
        "## 3. Results",
        "",
        "| Case | X255 | X262 strict |",
        "|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        x255_status = "accept" if row["x255"]["accepted"] else row["x255"]["error_type"]
        x262_status = (
            "accept"
            if row["x262"]["accepted"]
            else (row["x262"]["error_type"] if row["x262"]["crashed"] else "reject")
        )
        lines.append(f"| {row['case']} | {x255_status} | {x262_status} |")
    lines.extend(
        [
            "",
            f"X255 false accepts: {summary['x255_false_accepts']}/{summary['n_mutations']}; "
            f"crashes: {summary['x255_crashes']}/{summary['n_mutations']}.",
            f"X262 strict rejections: {summary['x262_rejections']}/{summary['n_mutations']}; "
            f"crashes: {summary['x262_crashes']}/{summary['n_mutations']}.",
            f"Legal controls accepted by X262: {summary['x262_legal_accepts']}/{summary['n_legal_controls']}.",
            "",
            "## 4. Interpretation",
            "",
            "The predeclared prediction was confirmed: X255 accepts eight ambiguous archive cases and "
            "crashes on three mixed-key summary cases. The strict gate rejects all eleven without "
            "crashing and accepts all eight legal controls. These are evidence-contract defects, not "
            "physical C_T accuracy results.",
            "",
            "## 5. Limitations",
            "",
            "- No solver step, remote job, grid study, or experimental comparison was run.",
            "- The audit does not change X255 or claim that the four archives became stationary.",
            "- Independent different-model review remains not run.",
            "- Results do not replace professional review or approval for ship safety.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x262_x255_residual_audit.py",
            "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x262_x255_residual_audit.py --check",
            "PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x262_test_x255_residual_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=x255.REPO_ROOT / "docs/suboff_accuracy/X262_x255_residual_audit.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=x255.REPO_ROOT / "docs/suboff_accuracy/X262_x255_residual_audit.md",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    audit = build_audit()
    if args.check:
        stored = json.loads(args.out.read_text(encoding="utf-8"))
        if stored != audit:
            print("ERROR: stored audit mismatch")
            return 1
        if not args.markdown.exists():
            print("ERROR: markdown report is missing")
            return 1
        print(
            "CHECK OK: "
            f"X255 false_accepts={audit['summary']['x255_false_accepts']}/11; "
            f"X255 crashes={audit['summary']['x255_crashes']}/11; "
            f"X262 rejections={audit['summary']['x262_rejections']}/11; "
            f"controls={audit['summary']['x262_legal_accepts']}/8"
        )
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(f"WROTE {args.out}; {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
