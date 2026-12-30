#!/usr/bin/env python3
"""X216: residual adversarial audit of the X208 archive-stationarity gate.

The audit replays predeclared single-concept evidence mutations against X208 and
provides a cumulative strict gate.  It performs no flow-solver steps.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tools.suboff_accuracy import x208_archive_stationarity_audit as target

SCHEMA = "suboff-accuracy/x216/x208-residual-audit/v1"
TARGET_COMMIT = "e13fa3070726a1bd835941b30fd9fe7bb1dc1a36"
TARGET_SOURCE = Path("tools/suboff_accuracy/x208_archive_stationarity_audit.py")
TARGET_JSON = Path("docs/suboff_accuracy/X208_archive_stationarity_audit.json")
TARGET_MD = Path("docs/suboff_accuracy/X208_archive_stationarity_audit.md")
TARGET_TEST = Path("tools/suboff_accuracy/x208_test_archive_stationarity_audit.py")
PREREG = Path("docs/suboff_accuracy/X216_prereg.json")
REPORT_MD = Path("docs/suboff_accuracy/X216_x208_residual_audit.md")
PREREG_SHA256 = "d561fadaf203a6321ea0055a841bfd4245ebe133573ab666af8acf49c8697cfd"
REPORT_MD_SHA256 = "c3a98d66e411e8061647efd31e8849520b423b3080d86bb1bb558b1f47823502"
TARGET_HASHES = {
    str(TARGET_SOURCE): "86f3b9db8d8c41fdb92d6d4dc980bb68f68925469e2219eca3ca2bff52cd5a2f",
    str(TARGET_JSON): "43f615bf039928119a06c3e60d680231a0fb7bd95c1b32a1e21ac8b989a5e262",
    str(TARGET_MD): "c622d58c93c8de9c324a9003a35b064965bc16f23d53f2a482363c7a861d5cda",
    str(TARGET_TEST): "ad2340226671be3818523d768caf1073e566efff8310da1e463180b3fb34cb3f",
}

TYPE_MUTATIONS = (
    "n_blocks_false",
    "stationary_zero",
    "can_save_zero",
    "statistical_guarantee_zero",
    "total_steps_float",
    "warmup_steps_float",
    "target_warmup_float",
    "min_additional_float",
)
IDENTITY_MUTATIONS = ("run_id_list", "source_path_list")
FILE_MUTATIONS = (
    "duplicate_key_check",
    "hidden_nonfinite_check",
    "markdown_tamper_check",
    "archive_duplicate_ct_key",
)
MUTATION_NAMES = TYPE_MUTATIONS + IDENTITY_MUTATIONS + FILE_MUTATIONS


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number is not allowed: {token}")
    return value


def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    """Parse unambiguous JSON and reject non-finite numeric spellings."""

    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
    )


def strict_json_load(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _strict_equal(actual: Any, expected: Any, path: str = "$") -> bool:
    """Compare JSON values without Python's bool/int/float equality coercion."""

    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        return math.isfinite(actual) and actual == expected
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_equal(left, right, f"{path}[{index}]")
            for index, (left, right) in enumerate(zip(actual, expected, strict=True))
        )
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _strict_equal(actual[key], expected[key], f"{path}.{key}") for key in expected
        )
    return actual == expected


@lru_cache(maxsize=1)
def _canonical_bundle() -> dict[str, Any]:
    for relative_path, expected in TARGET_HASHES.items():
        _require(
            _sha256((ROOT / relative_path).read_bytes()) == expected,
            f"frozen target hash mismatch: {relative_path}",
        )
    assessments = [
        target._assess_archive(ROOT / path, target.EXPECTED_HASHES[str(path)])
        for path in target.ARCHIVE_PATHS
    ]
    return target._canonical_bundle(assessments)


def validate_bundle(bundle: Any) -> list[str]:
    """Return all contract violations without raising on malformed identities."""

    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle root must be an object"]
    if set(bundle) != {"schema", "target_commit", "sources", "runs"}:
        errors.append("top-level keys do not match the frozen schema")
    if type(bundle.get("schema")) is not str or bundle.get("schema") != target.SCHEMA:
        errors.append("schema mismatch")
    if (
        type(bundle.get("target_commit")) is not str
        or bundle.get("target_commit") != target.TARGET_COMMIT
    ):
        errors.append("target commit mismatch")

    canonical = _canonical_bundle()
    expected_sources = {row["path"]: row for row in canonical["sources"]}
    sources = bundle.get("sources")
    if not isinstance(sources, list):
        errors.append("sources must be a list")
        sources = []
    seen_sources: set[str] = set()
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
            errors.append(f"sources[{index}] keys do not match the frozen schema")
            continue
        path = source.get("path")
        if type(path) is not str:
            errors.append(f"sources[{index}].path must be a string")
            continue
        if path in seen_sources:
            errors.append(f"duplicate source path: {path}")
        seen_sources.add(path)
        expected = expected_sources.get(path)
        if expected is None:
            errors.append(f"unexpected source path: {path}")
            continue
        if not _strict_equal(source, expected, f"sources[{index}]"):
            errors.append(f"source row mismatch: {path}")
    if seen_sources != set(expected_sources):
        errors.append("source set does not match the frozen artifact set")

    expected_runs = {row["run_id"]: row for row in canonical["runs"]}
    runs = bundle.get("runs")
    if not isinstance(runs, list):
        errors.append("runs must be a list")
        runs = []
    seen_runs: set[str] = set()
    for index, run in enumerate(runs):
        if not isinstance(run, dict) or set(run) != target.RUN_KEYS:
            errors.append(f"runs[{index}] keys do not match the frozen schema")
            continue
        run_id = run.get("run_id")
        if type(run_id) is not str:
            errors.append(f"runs[{index}].run_id must be a string")
            continue
        if run_id in seen_runs:
            errors.append(f"duplicate run_id: {run_id}")
        seen_runs.add(run_id)
        expected = expected_runs.get(run_id)
        if expected is None:
            errors.append(f"unexpected run_id: {run_id}")
            continue
        if not _strict_equal(run, expected, f"runs[{index}]"):
            errors.append(f"run row mismatch: {run_id}")
    if seen_runs != set(expected_runs):
        errors.append("run set does not match the four frozen archives")
    return errors


@lru_cache(maxsize=1)
def _canonical_report() -> dict[str, Any]:
    return target.build_report()


def validate_files(json_path: Path, markdown_path: Path) -> list[str]:
    """Validate a strict full report and its hash-bound Markdown companion."""

    errors: list[str] = []
    try:
        report = strict_json_load(json_path)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return [f"strict JSON load failed: {exc}"]
    if not _strict_equal(report, _canonical_report(), "$"):
        errors.append("JSON report does not match the frozen X208 report")
    try:
        markdown_hash = _sha256(markdown_path.read_bytes())
    except OSError as exc:
        errors.append(f"Markdown read failed: {exc}")
    else:
        if markdown_hash != TARGET_HASHES[str(TARGET_MD)]:
            errors.append("Markdown report hash mismatch")
    return errors


def strict_validate_archive(path: Path) -> list[str]:
    """Reject ambiguous archives before applying X208's semantic checks."""

    errors: list[str] = []
    try:
        strict_json_load(path)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        errors.append(f"strict archive JSON load failed: {exc}")
    try:
        target._load_archive(path)
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        errors.append(f"archive semantic check failed: {exc}")
    return errors


def _mutate_bundle(bundle: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(bundle)
    run = mutated["runs"][0]
    if name == "n_blocks_false":
        run["n_complete_ftt_blocks"] = False
    elif name == "stationary_zero":
        run["stationary"] = 0
    elif name == "can_save_zero":
        run["can_save"] = 0
    elif name == "statistical_guarantee_zero":
        run["extension"]["statistical_success_guaranteed"] = 0
    elif name == "total_steps_float":
        run["total_steps"] = float(run["total_steps"])
    elif name == "warmup_steps_float":
        run["warmup_steps"] = float(run["warmup_steps"])
    elif name == "target_warmup_float":
        run["extension"]["target_warmup_steps"] = float(
            run["extension"]["target_warmup_steps"]
        )
    elif name == "min_additional_float":
        run["extension"]["min_additional_steps"] = float(
            run["extension"]["min_additional_steps"]
        )
    elif name == "run_id_list":
        run["run_id"] = []
    elif name == "source_path_list":
        mutated["sources"][0]["path"] = []
    else:
        raise ValueError(f"not an in-memory mutation: {name}")
    return mutated


def _run_target_check(path: Path) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return target.main(["--check", "--out", str(path)])


def _duplicate_report_text(*, hidden_nonfinite: bool) -> str:
    raw = (ROOT / TARGET_JSON).read_text(encoding="utf-8")
    needle = f'"schema": "{target.SCHEMA}"'
    _require(raw.count(needle) == 1, "canonical schema marker is not unique")
    prefix = '"schema": NaN, ' if hidden_nonfinite else f'"schema": "{target.SCHEMA}", '
    return raw.replace(needle, prefix + needle, 1)


def _duplicate_archive_text() -> str:
    raw = (ROOT / target.ARCHIVE_PATHS[0]).read_text(encoding="utf-8")
    marker = '"ct_cv":'
    index = raw.index(marker)
    return raw[:index] + '"ct_cv": NaN, ' + raw[index:]


def _target_file_outcome(name: str, directory: Path) -> dict[str, Any]:
    if name in {"duplicate_key_check", "hidden_nonfinite_check"}:
        path = directory / f"{name}.json"
        path.write_text(
            _duplicate_report_text(hidden_nonfinite=name == "hidden_nonfinite_check"),
            encoding="utf-8",
        )
        rc = _run_target_check(path)
        return {"outcome": "false_accept" if rc == 0 else "rejected", "rc": rc}
    if name == "markdown_tamper_check":
        json_path = directory / "report.json"
        markdown_path = directory / "report.md"
        json_path.write_bytes((ROOT / TARGET_JSON).read_bytes())
        markdown_path.write_bytes((ROOT / TARGET_MD).read_bytes())
        markdown_path.write_bytes(markdown_path.read_bytes() + b"\nTampered conclusion.\n")
        rc = _run_target_check(json_path)
        return {
            "outcome": "false_accept" if rc == 0 else "rejected",
            "rc": rc,
            "markdown_read_by_target": False,
        }
    if name == "archive_duplicate_ct_key":
        path = directory / "archive.json"
        path.write_text(_duplicate_archive_text(), encoding="utf-8")
        try:
            loaded = target._load_archive(path)
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            return {"outcome": "rejected", "error": f"{type(exc).__name__}: {exc}"}
        return {"outcome": "false_accept", "samples": len(loaded["values"])}
    raise ValueError(f"unknown file mutation: {name}")


def _strict_file_errors(name: str, directory: Path) -> list[str]:
    if name in {"duplicate_key_check", "hidden_nonfinite_check"}:
        path = directory / f"{name}.json"
        path.write_text(
            _duplicate_report_text(hidden_nonfinite=name == "hidden_nonfinite_check"),
            encoding="utf-8",
        )
        return validate_files(path, ROOT / TARGET_MD)
    if name == "markdown_tamper_check":
        json_path = directory / "report.json"
        markdown_path = directory / "report.md"
        json_path.write_bytes((ROOT / TARGET_JSON).read_bytes())
        markdown_path.write_bytes((ROOT / TARGET_MD).read_bytes())
        markdown_path.write_bytes(markdown_path.read_bytes() + b"\nTampered conclusion.\n")
        return validate_files(json_path, markdown_path)
    if name == "archive_duplicate_ct_key":
        path = directory / "archive.json"
        path.write_text(_duplicate_archive_text(), encoding="utf-8")
        return strict_validate_archive(path)
    raise ValueError(f"unknown file mutation: {name}")


def _target_in_memory_outcome(name: str, bundle: dict[str, Any]) -> dict[str, Any]:
    mutated = _mutate_bundle(bundle, name)
    try:
        errors = target._validate_evidence(mutated)
    except TypeError as exc:
        return {"outcome": "crash", "error": f"TypeError: {exc}"}
    return {"outcome": "false_accept" if not errors else "rejected", "errors": errors}


def build_report() -> dict[str, Any]:
    """Build the deterministic X216 evidence report."""

    _require(
        _sha256((ROOT / PREREG).read_bytes()) == PREREG_SHA256,
        "frozen preregistration hash mismatch",
    )
    _require(
        _sha256((ROOT / REPORT_MD).read_bytes()) == REPORT_MD_SHA256,
        "frozen X216 Markdown hash mismatch",
    )
    canonical = copy.deepcopy(_canonical_bundle())
    _require(not validate_bundle(canonical), "X216 rejected its canonical bundle")
    _require(
        not validate_files(ROOT / TARGET_JSON, ROOT / TARGET_MD),
        "X216 rejected the canonical X208 files",
    )
    for path in target.ARCHIVE_PATHS:
        _require(
            not strict_validate_archive(ROOT / path),
            f"X216 rejected canonical archive: {path}",
        )

    mutation_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x216_") as temporary:
        directory = Path(temporary)
        for name in MUTATION_NAMES:
            if name in TYPE_MUTATIONS + IDENTITY_MUTATIONS:
                target_result = _target_in_memory_outcome(name, canonical)
                strict_errors = validate_bundle(_mutate_bundle(canonical, name))
            else:
                target_result = _target_file_outcome(name, directory)
                strict_errors = _strict_file_errors(name, directory)
            expected_outcome = "crash" if name in IDENTITY_MUTATIONS else "false_accept"
            _require(
                target_result["outcome"] == expected_outcome,
                f"predicted X208 outcome not reproduced: {name}: {target_result}",
            )
            _require(bool(strict_errors), f"X216 accepted mutation: {name}")
            mutation_results.append(
                {
                    "mutation": name,
                    "category": (
                        "type_confusion"
                        if name in TYPE_MUTATIONS
                        else "identity_type"
                        if name in IDENTITY_MUTATIONS
                        else "serialization_or_document_binding"
                    ),
                    "target_x208": target_result,
                    "strict_x216_rejected": True,
                    "strict_errors": strict_errors,
                }
            )

    legal_controls = target._legal_controls(canonical)
    for control in legal_controls:
        _require(not validate_bundle(control), "X216 rejected a legal ordering control")

    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "source_path": str(TARGET_SOURCE),
            "source_sha256": TARGET_HASHES[str(TARGET_SOURCE)],
            "json_path": str(TARGET_JSON),
            "json_sha256": TARGET_HASHES[str(TARGET_JSON)],
            "markdown_path": str(TARGET_MD),
            "markdown_sha256": TARGET_HASHES[str(TARGET_MD)],
            "test_path": str(TARGET_TEST),
            "test_sha256": TARGET_HASHES[str(TARGET_TEST)],
        },
        "prereg": {"path": str(PREREG), "sha256": PREREG_SHA256},
        "report_markdown": {"path": str(REPORT_MD), "sha256": REPORT_MD_SHA256},
        "scope": {
            "predeclared_mutations": len(MUTATION_NAMES),
            "type_confusions": len(TYPE_MUTATIONS),
            "identity_crashes": len(IDENTITY_MUTATIONS),
            "file_mutations": len(FILE_MUTATIONS),
            "legal_ordering_controls": len(legal_controls),
            "solver_steps": 0,
            "remote_jobs": 0,
        },
        "summary": {
            "x208_type_confusion_false_accepts": len(TYPE_MUTATIONS),
            "x208_identity_type_crashes": len(IDENTITY_MUTATIONS),
            "x208_file_false_accepts": len(FILE_MUTATIONS),
            "x216_mutations_rejected": len(MUTATION_NAMES),
            "canonical_accepted": True,
            "legal_controls_accepted": len(legal_controls),
        },
        "mutations": mutation_results,
        "findings": [
            {
                "id": "X216-F1",
                "severity": "high",
                "title": "X208 accepts bool/int/float type confusions through Python equality",
                "evidence": {"false_accepts": len(TYPE_MUTATIONS), "mutations": list(TYPE_MUTATIONS)},
            },
            {
                "id": "X216-F2",
                "severity": "high",
                "title": "X208 crashes on unhashable run_id or source path instead of returning violations",
                "evidence": {"crashes": len(IDENTITY_MUTATIONS), "mutations": list(IDENTITY_MUTATIONS)},
            },
            {
                "id": "X216-F3",
                "severity": "high",
                "title": "X208 --check accepts duplicate keys and hidden non-finite constants",
                "evidence": {
                    "false_accepts": 2,
                    "mutations": ["duplicate_key_check", "hidden_nonfinite_check"],
                },
            },
            {
                "id": "X216-F4",
                "severity": "medium",
                "title": "X208 --check does not bind or read the Markdown report",
                "evidence": {"false_accepts": 1, "mutation": "markdown_tamper_check"},
            },
            {
                "id": "X216-F5",
                "severity": "medium",
                "title": "X208 archive loader accepts duplicate ct_cv keys on its unhashed path",
                "evidence": {"false_accepts": 1, "mutation": "archive_duplicate_ct_key"},
            },
        ],
        "disposition": "REQUEST_CHANGES",
        "limitations": [
            "Static evidence-gate audit only; no flow-solver step or physical C_T accuracy claim.",
            "The duplicated-key archive is a constructed serialization control, not a solver run.",
            "The audit binds X208 source, JSON, Markdown, tests, and four source archives by SHA-256.",
            "Future stationarity after extension is not predicted.",
            "Independent different-model review remains required.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "suboff_accuracy" / "X216_x208_residual_audit.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report()
        if args.check:
            _require(args.out.exists(), f"missing evidence file: {args.out}")
            committed = strict_json_load(args.out)
            _require(
                _strict_equal(committed, report),
                "committed evidence differs from a fresh audit",
            )
            _require(
                _sha256((ROOT / REPORT_MD).read_bytes()) == REPORT_MD_SHA256,
                "X216 Markdown report hash mismatch",
            )
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError) as exc:
        print(f"X216_CHECK_FAIL: {exc}", file=sys.stderr)
        return 1
    summary = report["summary"]
    print(
        "X216_CHECK_PASS: "
        f"type_false_accept={summary['x208_type_confusion_false_accepts']}/8, "
        f"identity_crash={summary['x208_identity_type_crashes']}/2, "
        f"file_false_accept={summary['x208_file_false_accepts']}/4, "
        f"strict_reject={summary['x216_mutations_rejected']}/14, "
        f"legal_accept={summary['legal_controls_accepted']}/4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
