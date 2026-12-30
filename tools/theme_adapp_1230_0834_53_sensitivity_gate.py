"""Strict provenance and archive gate for the T09 geometric-sensitivity evidence.

The numerical recomputation remains in
:mod:`tools.theme_adapp_1230_0722_12_sensitivity_audit`.  This module adds three
fail-closed contracts that the original gate did not enforce:

* ``source_commit`` must resolve to Git blobs whose hashes equal ``source_files``;
* configuration floats and geometry baselines must not arrive through boolean or
  integer coercion;
* the referenced archive must stay inside the repository, contain no duplicate
  JSON keys, and store finite floating-point gradients rather than strings.

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1230_0834_53_sensitivity_gate.py \
        --check docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json

    PYTHONPATH=src python tools/theme_adapp_1230_0834_53_sensitivity_gate.py \
        --mutation-audit docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json \
        --output docs/theme-adapp-1230-0834-53/theme_adapp_1230_0834_53_mutations.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools import theme_adapp_1230_0722_12_sensitivity_audit as legacy  # noqa: E402

SCHEMA = "tensorlbm.suboff.geometric-sensitivity-strict-gate-audit.v1"
MUTATION_SCHEMA = "tensorlbm.suboff.geometric-sensitivity-strict-gate-mutations.v1"
MAX_ARCHIVE_BYTES = 5_000_000
SHA256_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_evidence(path: Path) -> dict[str, Any]:
    """Load evidence while rejecting duplicate keys at every nesting level."""
    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_blob_mode(commit: str, relative_path: str, root: Path) -> str | None:
    """Return the git tree mode for ``relative_path`` or ``None`` if unavailable."""
    completed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-z", commit, "--", relative_path],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        return None
    entry = completed.stdout.split(b"\0", 1)[0]
    try:
        return entry.split(b" ", 1)[0].decode("ascii")
    except (IndexError, UnicodeDecodeError):
        return None


def _git_blob_hash(commit: str, relative_path: str, root: Path) -> str | None:
    """Return the SHA-256 of ``commit:relative_path`` or ``None`` if unavailable."""
    completed = subprocess.run(
        ["git", "-C", str(root), "show", f"{commit}:{relative_path}"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return _sha256_bytes(completed.stdout)


def _source_symlink_components(relative_path: str, root: Path) -> list[str]:
    """Return every symbolic-link component on a source path, including parents."""
    current = root
    found: list[str] = []
    parts = Path(relative_path).parts
    for index, part in enumerate(parts):
        current = current / part
        if current.is_symlink():
            found.append(str(Path(*parts[: index + 1])))
    return found


def source_binding_failures(data: Any, root: Path = ROOT) -> list[str]:
    """Bind the claimed commit to regular source blobs named by the evidence."""
    if not isinstance(data, dict):
        return ["root: expected an object"]
    failures: list[str] = []
    commit = data.get("source_commit")
    if not isinstance(commit, str) or COMMIT_RE.fullmatch(commit) is None:
        return ["source_commit: expected a full lowercase commit id"]
    sources = data.get("source_files")
    if not isinstance(sources, dict) or set(sources) != set(legacy.SOURCE_FILES):
        return ["source_files: keys differ from the numerical source manifest"]
    for relative_path in legacy.SOURCE_FILES:
        recorded = sources[relative_path]
        if not isinstance(recorded, str) or SHA256_RE.fullmatch(recorded) is None:
            failures.append(f"source_files.{relative_path}: invalid SHA-256")
            continue
        mode = _git_blob_mode(commit, relative_path, root)
        if mode is None:
            failures.append(
                f"source_files.{relative_path}: commit/blob unavailable for {commit}"
            )
            continue
        if mode not in {"100644", "100755"}:
            failures.append(
                f"source_files.{relative_path}: expected a regular git blob "
                f"(100644/100755), got mode {mode}"
            )
            continue
        actual = _git_blob_hash(commit, relative_path, root)
        if actual is None:
            failures.append(
                f"source_files.{relative_path}: commit/blob unavailable for {commit}"
            )
        elif actual != recorded:
            failures.append(
                f"source_files.{relative_path}: hash differs from commit {commit}"
            )
    return failures


def current_source_failures(data: Any, root: Path = ROOT) -> list[str]:
    """Bind current-worktree sources without following symbolic-link path components."""
    if not isinstance(data, dict):
        return ["root: expected an object"]
    sources = data.get("source_files")
    if not isinstance(sources, dict) or set(sources) != set(legacy.SOURCE_FILES):
        return ["source_files: keys differ from the numerical source manifest"]
    failures: list[str] = []
    for relative_path in legacy.SOURCE_FILES:
        recorded = sources[relative_path]
        if not isinstance(recorded, str) or SHA256_RE.fullmatch(recorded) is None:
            failures.append(f"source_files.{relative_path}: invalid SHA-256")
            continue
        links = _source_symlink_components(relative_path, root)
        if links:
            failures.append(
                f"source_files.{relative_path}: current source path traverses "
                f"symbolic link {links[0]}"
            )
            continue
        path = root / relative_path
        if not path.is_file():
            failures.append(f"source_files.{relative_path}: current file is missing")
            continue
        if _sha256_bytes(path.read_bytes()) != recorded:
            failures.append(f"source_files.{relative_path}: hash differs from current source")
    return failures


def type_contract_failures(data: Any) -> list[str]:
    """Reject boolean/integer coercion in strict floating-point metadata."""
    if not isinstance(data, dict):
        return ["root: expected an object"]
    failures: list[str] = []
    config = data.get("config")
    if isinstance(config, dict):
        for key, expected in legacy.EXPECTED_CONFIG.items():
            if key not in config:
                continue
            actual = config[key]
            if isinstance(expected, bool):
                valid = type(actual) is bool
            elif isinstance(expected, int):
                valid = type(actual) is int
            elif isinstance(expected, float):
                valid = type(actual) is float and math.isfinite(actual)
            else:
                valid = type(actual) is type(expected)
            if not valid:
                failures.append(
                    f"config.{key}: expected strict {type(expected).__name__}, "
                    f"got {type(actual).__name__}"
                )
    parameters = data.get("parameters")
    if isinstance(parameters, dict):
        baseline = parameters.get("baseline")
        if isinstance(baseline, dict):
            for name in legacy.PARAM_NAMES:
                if name not in baseline:
                    continue
                value = baseline[name]
                if type(value) is not float or not math.isfinite(value):
                    failures.append(
                        f"parameters.baseline.{name}: expected a finite float without coercion"
                    )
    return failures


def archive_failures(data: Any, root: Path = ROOT) -> list[str]:
    """Validate archive path containment, JSON ambiguity, and numeric types."""
    if not isinstance(data, dict):
        return ["root: expected an object"]
    archive = data.get("archive")
    if not isinstance(archive, dict):
        return ["archive: expected an object"]
    failures: list[str] = []
    relative = archive.get("path")
    if not isinstance(relative, str) or not relative:
        return ["archive.path: expected a non-empty repository-relative string"]
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return ["archive.path: expected a repository-relative path without traversal"]
    root_resolved = root.resolve()
    try:
        resolved = (root / relative_path).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return [f"archive.path: unable to resolve referenced file ({type(exc).__name__})"]
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        return ["archive.path: resolved target escapes the repository root"]
    if not resolved.is_file():
        return ["archive.path: referenced path is not a regular file"]
    if resolved.stat().st_size > MAX_ARCHIVE_BYTES:
        return ["archive.path: referenced file exceeds the evidence size limit"]
    recorded_hash = archive.get("sha256")
    if not isinstance(recorded_hash, str) or SHA256_RE.fullmatch(recorded_hash) is None:
        failures.append("archive.sha256: invalid SHA-256")
    elif _sha256_bytes(resolved.read_bytes()) != recorded_hash:
        failures.append("archive.sha256: hash differs from referenced file")
    try:
        archived_root = json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        failures.append(f"archive JSON: invalid or ambiguous ({exc})")
        return failures
    if not isinstance(archived_root, dict):
        failures.append("archive JSON: root must be an object")
        return failures
    archived = archived_root.get("ad_grads")
    if not isinstance(archived, dict) or set(archived) != set(legacy.PARAM_NAMES):
        failures.append("archive.ad_grads: referenced file has incorrect gradients")
        return failures
    for name in legacy.PARAM_NAMES:
        value = archived[name]
        if type(value) is not float or not math.isfinite(value):
            failures.append(
                f"archive.ad_grads.{name}: expected a finite float without coercion"
            )
    return failures


def strict_acceptance_failures(
    data: Any,
    *,
    root: Path = ROOT,
    verify_sources: bool = True,
    verify_git: bool = True,
) -> list[str]:
    """Combine the original numerical gate with strict provenance and archive checks."""
    failures: list[str] = []
    original_root = legacy.ROOT
    legacy.ROOT = root
    try:
        failures.extend(legacy.acceptance_failures(data, verify_sources=False))
    except Exception as exc:  # fail closed instead of leaking a parser/type exception
        failures.append(f"numerical gate: raised {type(exc).__name__}")
    finally:
        legacy.ROOT = original_root
    failures.extend(type_contract_failures(data))
    if verify_sources:
        failures.extend(current_source_failures(data, root))
    if verify_git:
        failures.extend(source_binding_failures(data, root))
    failures.extend(archive_failures(data, root))
    return list(dict.fromkeys(failures))


def mutation_cases(evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the six predeclared mutations and their archive materialization mode."""
    cases: dict[str, dict[str, Any]] = {}

    def add(name: str, mutate, mode: str = "none") -> None:
        value = copy.deepcopy(evidence)
        mutate(value)
        cases[name] = {"evidence": value, "archive_mode": mode}

    add("source_commit_unbound", lambda d: d.__setitem__("source_commit", "0" * 40))
    add("config_float_int_coercion", lambda d: d["config"].__setitem__("L", 12))
    add("baseline_bool_coercion", lambda d: d["parameters"]["baseline"].__setitem__("sail_scale", True))
    add("archive_duplicate_keys", lambda d: None, "duplicate")
    add("archive_symlink_escape", lambda d: None, "symlink")
    add("archive_numeric_string", lambda d: None, "numeric_string")
    return cases


def _real_archive_bytes(evidence: dict[str, Any], root: Path = ROOT) -> bytes:
    return (root / evidence["archive"]["path"]).read_bytes()


def _materialize_archive_case(
    case: dict[str, Any], evidence: dict[str, Any], parent: Path
) -> tuple[Path, dict[str, Any]]:
    """Create an isolated repository root for one archive mutation."""
    repo = parent / "repo"
    target = repo / evidence["archive"]["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = case["archive_mode"]
    real = _real_archive_bytes(evidence)
    if mode == "duplicate":
        archived = json.loads(real)
        payload = (
            '{"ad_grads": {}, "ad_grads": '
            + json.dumps(archived["ad_grads"], separators=(",", ":"))
            + "}\n"
        ).encode("utf-8")
        target.write_bytes(payload)
    elif mode == "numeric_string":
        archived = json.loads(real)
        name = legacy.PARAM_NAMES[0]
        archived["ad_grads"][name] = str(archived["ad_grads"][name])
        payload = json.dumps(archived, separators=(",", ":")).encode("utf-8")
        target.write_bytes(payload)
    elif mode == "symlink":
        outside = parent / "outside_archive.json"
        outside.write_bytes(real)
        target.symlink_to(outside)
        payload = real
    else:  # pragma: no cover - all callers use a predeclared mode
        raise ValueError(mode)
    mutated = copy.deepcopy(case["evidence"])
    mutated["archive"]["sha256"] = _sha256_bytes(payload)
    return repo, mutated


def _legacy_failures_for_case(
    mutated: dict[str, Any], repo: Path, *, verify_sources: bool
) -> list[str]:
    original_root = legacy.ROOT
    legacy.ROOT = repo
    try:
        return legacy.acceptance_failures(mutated, verify_sources=verify_sources)
    finally:
        legacy.ROOT = original_root


def mutation_audit(evidence: dict[str, Any]) -> dict[str, Any]:
    """Measure old false accepts and strict rejections for all six mutations."""
    rows: list[dict[str, Any]] = []
    for name, case in mutation_cases(evidence).items():
        if case["archive_mode"] == "none":
            mutated = case["evidence"]
            old_failures = _legacy_failures_for_case(
                mutated, ROOT, verify_sources=True
            )
            strict_failures = strict_acceptance_failures(mutated, root=ROOT)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                repo, mutated = _materialize_archive_case(case, evidence, Path(tmp))
                old_failures = _legacy_failures_for_case(
                    mutated, repo, verify_sources=False
                )
                strict_failures = strict_acceptance_failures(
                    mutated,
                    root=repo,
                    verify_sources=False,
                    verify_git=False,
                )
        rows.append(
            {
                "mutation": name,
                "old_failure_count": len(old_failures),
                "old_accepts": not old_failures,
                "strict_failure_count": len(strict_failures),
                "strict_rejects": bool(strict_failures),
                "first_strict_failure": strict_failures[0] if strict_failures else None,
            }
        )
    positive = strict_acceptance_failures(evidence, root=ROOT)
    return {
        "schema": MUTATION_SCHEMA,
        "mutation_count": len(rows),
        "old_false_accept_count": sum(row["old_accepts"] for row in rows),
        "strict_reject_count": sum(row["strict_rejects"] for row in rows),
        "positive_control_failure_count": len(positive),
        "rows": rows,
    }


def render_markdown(result: dict[str, Any]) -> str:
    """Render the mutation audit without copying numbers by hand."""
    lines = [
        "# T09 strict-gate adversarial audit",
        "",
        f"- mutations: {result['mutation_count']}",
        f"- old-gate false accepts: {result['old_false_accept_count']}",
        f"- strict-gate rejects: {result['strict_reject_count']}",
        f"- positive-control failures: {result['positive_control_failure_count']}",
        "",
        "| mutation | old accepts | strict rejects | first strict failure |",
        "|---|---:|---:|---|",
    ]
    for row in result["rows"]:
        failure = (row["first_strict_failure"] or "").replace("|", "\\|")
        lines.append(
            f"| {row['mutation']} | {row['old_accepts']} | {row['strict_rejects']} | {failure} |"
        )
    lines.extend(
        [
            "",
            "The positive control is the committed T09 evidence file. Archive-isolation mutations disable only source verification; the CLI always enables it.",
            "",
            "This audit protects evidence provenance and archive handling. It does not rerun the solver, detect coherent fabrication of every raw value, or establish SUBOFF engineering accuracy. Independent engineering verification remains required.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", type=Path, help="strictly check one evidence file")
    parser.add_argument(
        "--mutation-audit", type=Path, help="run the six predeclared mutations"
    )
    parser.add_argument("--output", type=Path, help="mutation-audit JSON output")
    parser.add_argument("--markdown", type=Path, help="mutation-audit Markdown output")
    args = parser.parse_args(argv)
    if args.check is not None:
        data = load_evidence(args.check)
        failures = strict_acceptance_failures(data, root=ROOT)
        print(
            json.dumps(
                {"ok": not failures, "failure_count": len(failures), "failures": failures},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if not failures else 1
    if args.mutation_audit is not None:
        if args.output is None:
            parser.error("--mutation-audit requires --output")
        evidence = load_evidence(args.mutation_audit)
        result = mutation_audit(evidence)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if args.markdown is not None:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(render_markdown(result), encoding="utf-8")
        print(
            json.dumps(
                {
                    "old_false_accept_count": result["old_false_accept_count"],
                    "strict_reject_count": result["strict_reject_count"],
                    "positive_control_failure_count": result[
                        "positive_control_failure_count"
                    ],
                },
                indent=2,
            )
        )
        return (
            0
            if result["old_false_accept_count"] == 6
            and result["strict_reject_count"] == 6
            and result["positive_control_failure_count"] == 0
            else 1
        )
    parser.error("choose --check or --mutation-audit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
