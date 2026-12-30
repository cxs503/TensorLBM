#!/usr/bin/env python3
"""Adversarial coverage audit for generated-artifact ignore policies.

The legacy T15 audit probes heavy files only under two generated-data
directories.  This tool checks the same policy contract across source, test,
documentation, example, benchmark, and archived-development locations.  It also
runs a predeclared mutation experiment against the legacy auditor and emits a
machine-checkable evidence bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

TASK_KEY = "theme-siteadapt-1230-0742-24"
SCHEMA_VERSION = 1
REPO = Path(__file__).resolve().parents[1]
LEGACY_TOOL = REPO / "tools" / "theme-siteadapt-1229-2301-90_gitignore_audit.py"

HEAVY_SUFFIXES = (
    ".bin",
    ".dat",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".tar",
    ".tgz",
    ".zip",
    ".gz",
    ".zst",
    ".7z",
)
SNAPSHOT_DIRS = (
    "checkpoint",
    "field_snapshots",
    "snapshots",
    "restart",
    "restarts",
    "state_dumps",
    "state_snapshots",
)
PROBE_BASES = (
    "",
    "src/tensorlbm",
    "tests",
    "benchmarks/generated",
    "benchmarks/case_pool/example",
    "docs/generated",
    "examples",
    "development/archived",
)
SAFE_PATHS = (
    "README.md",
    "pyproject.toml",
    "src/tensorlbm/solver3d.py",
    "src/tensorlbm/linalg_safe.py",
    "tests/test_repository_layout.py",
    "tests/test_theme_siteadapt_1229_2301_90_gitignore_audit.py",
    "tools/theme-siteadapt-1229-2301-90_gitignore_audit.py",
    "docs/theme-siteadapt-1229-2301-90_gitignore_audit.md",
    "docs/suboff_accuracy/H1_prereg.json",
    "benchmarks/verified/suboff_sail_resistance/README.md",
    "examples/suboff_multinode_fast/p1_baseline.py",
)

MUTATION_NAMES = (
    "heavy_scope_old_bases",
    "snapshot_scope_old_bases",
    "single_suffix_scope",
    "single_snapshot_scope",
    "source_overbroad",
    "test_overbroad",
    "docs_overbroad",
    "negated_heavy",
)
CONTROL_NAMES = (
    "global_minimal",
    "global_plus_scratch",
    "global_plus_tmp_suffix",
    "global_plus_archived_note",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class AuditError(ValueError):
    """Raised when an audit input or evidence bundle violates its contract."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _git(
    root: Path, *args: str, input_bytes: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError:
        raise AuditError("unable to execute Git") from None


def _repository_root(root: Path) -> Path:
    root = root.resolve()
    if not root.is_dir():
        raise AuditError("repository root must be an existing directory")
    result = _git(root, "rev-parse", "--show-toplevel")
    if result.returncode != 0:
        raise AuditError("root is not a Git worktree")
    top = Path(result.stdout.decode("utf-8", errors="strict").strip()).resolve()
    if top != root:
        raise AuditError("root must be the Git worktree root")
    return root


def ignored_paths(root: Path, paths: Iterable[str]) -> set[str]:
    """Return the subset of paths matched by Git ignore rules."""

    ordered = tuple(paths)
    if not ordered:
        return set()
    payload = b"\0".join(path.encode("utf-8") for path in ordered) + b"\0"
    result = _git(
        root,
        "check-ignore",
        "--no-index",
        "--stdin",
        "-z",
        input_bytes=payload,
    )
    if result.returncode not in (0, 1):
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise AuditError(f"git check-ignore failed: {message}")
    return {item.decode("utf-8") for item in result.stdout.split(b"\0") if item}


def _heavy_paths() -> tuple[str, ...]:
    return tuple(
        f"{base + '/' if base else ''}heavy_{index}{suffix}"
        for suffix in HEAVY_SUFFIXES
        for index, base in enumerate(PROBE_BASES)
    )


def _snapshot_paths() -> tuple[str, ...]:
    return tuple(
        f"{base + '/' if base else ''}{name}/state.json"
        for name in SNAPSHOT_DIRS
        for base in PROBE_BASES
    )


def audit_repository(root: str | Path) -> dict[str, Any]:
    """Audit ignore-policy coverage and return a deterministic JSON report."""

    root = _repository_root(Path(root))
    heavy_paths = _heavy_paths()
    snapshot_paths = _snapshot_paths()
    heavy_ignored = ignored_paths(root, heavy_paths)
    snapshot_ignored = ignored_paths(root, snapshot_paths)
    safe_ignored = ignored_paths(root, SAFE_PATHS)
    heavy_not_ignored = sorted(set(heavy_paths) - heavy_ignored)
    snapshot_not_ignored = sorted(set(snapshot_paths) - snapshot_ignored)
    safe_ignored = sorted(safe_ignored)
    violations = len(heavy_not_ignored) + len(snapshot_not_ignored) + len(safe_ignored)
    report = {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "policy": {
            "heavy_suffixes": list(HEAVY_SUFFIXES),
            "snapshot_dirs": list(SNAPSHOT_DIRS),
            "probe_bases": list(PROBE_BASES),
            "safe_paths": list(SAFE_PATHS),
        },
        "counts": {
            "heavy_paths": len(heavy_paths),
            "heavy_ignored": len(heavy_ignored),
            "snapshot_paths": len(snapshot_paths),
            "snapshot_ignored": len(snapshot_ignored),
            "safe_paths": len(SAFE_PATHS),
            "safe_ignored": len(safe_ignored),
            "violations": violations,
        },
        "heavy": {
            "ignored": sorted(heavy_ignored),
            "not_ignored": heavy_not_ignored,
        },
        "snapshots": {
            "ignored": sorted(snapshot_ignored),
            "not_ignored": snapshot_not_ignored,
        },
        "safe": {"ignored": safe_ignored},
        "all_pass": violations == 0,
    }
    validate_report(report)
    return report


def _exact_keys(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise AuditError(f"{label} has missing or extra keys")
    return value


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AuditError(f"{label} must be a list of strings")
    if value != sorted(value) or len(value) != len(set(value)):
        raise AuditError(f"{label} must be sorted and unique")
    return value


def validate_report(report: Any) -> bool:
    """Validate the strict report schema and all derived counts."""

    report = _exact_keys(
        report,
        {
            "schema_version",
            "task_key",
            "policy",
            "counts",
            "heavy",
            "snapshots",
            "safe",
            "all_pass",
        },
        "report",
    )
    if report["schema_version"] != SCHEMA_VERSION or isinstance(report["schema_version"], bool):
        raise AuditError("unsupported schema_version")
    if report["task_key"] != TASK_KEY:
        raise AuditError("unexpected task_key")
    expected_policy = {
        "heavy_suffixes": list(HEAVY_SUFFIXES),
        "snapshot_dirs": list(SNAPSHOT_DIRS),
        "probe_bases": list(PROBE_BASES),
        "safe_paths": list(SAFE_PATHS),
    }
    if report["policy"] != expected_policy:
        raise AuditError("policy does not match the registered probe contract")

    counts = _exact_keys(
        report["counts"],
        {
            "heavy_paths",
            "heavy_ignored",
            "snapshot_paths",
            "snapshot_ignored",
            "safe_paths",
            "safe_ignored",
            "violations",
        },
        "counts",
    )
    if not all(_is_int(value) and value >= 0 for value in counts.values()):
        raise AuditError("counts must be non-negative integers")

    heavy = _exact_keys(report["heavy"], {"ignored", "not_ignored"}, "heavy")
    snapshots = _exact_keys(
        report["snapshots"], {"ignored", "not_ignored"}, "snapshots"
    )
    safe = _exact_keys(report["safe"], {"ignored"}, "safe")
    heavy_ignored = _string_list(heavy["ignored"], "heavy.ignored")
    heavy_not_ignored = _string_list(heavy["not_ignored"], "heavy.not_ignored")
    snapshot_ignored = _string_list(
        snapshots["ignored"], "snapshots.ignored"
    )
    snapshot_not_ignored = _string_list(
        snapshots["not_ignored"], "snapshots.not_ignored"
    )
    safe_ignored = _string_list(safe["ignored"], "safe.ignored")

    heavy_expected = set(_heavy_paths())
    snapshot_expected = set(_snapshot_paths())
    if set(heavy_ignored) & set(heavy_not_ignored):
        raise AuditError("heavy ignored and not_ignored sets overlap")
    if set(heavy_ignored) | set(heavy_not_ignored) != heavy_expected:
        raise AuditError("heavy probe partition is incomplete")
    if set(snapshot_ignored) & set(snapshot_not_ignored):
        raise AuditError("snapshot ignored and not_ignored sets overlap")
    if set(snapshot_ignored) | set(snapshot_not_ignored) != snapshot_expected:
        raise AuditError("snapshot probe partition is incomplete")
    if not set(safe_ignored).issubset(SAFE_PATHS):
        raise AuditError("safe.ignored contains an unknown path")

    expected_counts = {
        "heavy_paths": len(heavy_expected),
        "heavy_ignored": len(heavy_ignored),
        "snapshot_paths": len(snapshot_expected),
        "snapshot_ignored": len(snapshot_ignored),
        "safe_paths": len(SAFE_PATHS),
        "safe_ignored": len(safe_ignored),
        "violations": len(heavy_not_ignored) + len(snapshot_not_ignored) + len(safe_ignored),
    }
    if counts != expected_counts:
        raise AuditError("counts do not match probe evidence")
    if not isinstance(report["all_pass"], bool):
        raise AuditError("all_pass must be boolean")
    if report["all_pass"] != (expected_counts["violations"] == 0):
        raise AuditError("all_pass is inconsistent with violations")
    return True


def _base_rules() -> list[str]:
    return [f"*{suffix}" for suffix in HEAVY_SUFFIXES] + [
        f"{name}/" for name in SNAPSHOT_DIRS
    ]


def _scope_all(rules: Sequence[str], *, snapshots: bool) -> list[str]:
    scoped: list[str] = []
    for rule in rules:
        is_snapshot = rule.endswith("/")
        if is_snapshot == snapshots:
            name = rule[:-1] if snapshots else "*" + rule[1:]
            scoped.extend(
                [f"/benchmarks/generated/{name}", f"/docs/generated/{name}"]
            )
        else:
            scoped.append(rule)
    return scoped


def _scope_one(rules: Sequence[str], target: str, *, snapshots: bool) -> list[str]:
    scoped: list[str] = []
    for rule in rules:
        if rule == target:
            name = target[:-1] if snapshots else "*" + target[1:]
            scoped.extend(
                [f"/benchmarks/generated/{name}", f"/docs/generated/{name}"]
            )
        else:
            scoped.append(rule)
    return scoped


def _mutation_rules() -> dict[str, list[str]]:
    base = _base_rules()
    return {
        "heavy_scope_old_bases": _scope_all(base, snapshots=False),
        "snapshot_scope_old_bases": _scope_all(base, snapshots=True),
        "single_suffix_scope": _scope_one(base, "*.tar", snapshots=False),
        "single_snapshot_scope": _scope_one(base, "state_dumps/", snapshots=True),
        "source_overbroad": base + ["src/tensorlbm/solver3d.py"],
        "test_overbroad": base + ["tests/test_repository_layout.py"],
        "docs_overbroad": base + ["/README.md"],
        "negated_heavy": base + ["!src/tensorlbm/*.npz"],
    }


def _control_rules() -> dict[str, list[str]]:
    base = _base_rules()
    return {
        "global_minimal": base,
        "global_plus_scratch": base + ["/scratch/"],
        "global_plus_tmp_suffix": base + ["*.tmp"],
        "global_plus_archived_note": base + ["development/archived/notes.txt"],
    }


def _load_legacy() -> Any:
    spec = importlib.util.spec_from_file_location("legacy_t15_audit", LEGACY_TOOL)
    if spec is None or spec.loader is None:
        raise AuditError("unable to load the legacy audit tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _temporary_audit(
    legacy: Any, rules: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="ignore-policy-") as tmp:
        root = Path(tmp)
        result = _git(root, "init", "-q")
        if result.returncode != 0:
            raise AuditError("unable to initialize temporary Git repository")
        (root / ".gitignore").write_text("\n".join(rules) + "\n", encoding="utf-8")
        old_report = legacy.audit_repository(root)
        strict_report = audit_repository(root)
        return old_report, strict_report


def _old_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "all_pass": report["all_pass"],
        "counts": report["counts"],
        "heavy_not_ignored": report["heavy"]["not_ignored"],
        "snapshots_not_ignored": report["snapshots"]["not_ignored"],
        "safe_ignored": report["safe"]["ignored"],
    }


def run_experiment() -> dict[str, Any]:
    """Run the predeclared legacy-versus-strict mutation experiment."""

    legacy = _load_legacy()
    mutations: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        rules = _mutation_rules()[name]
        old_report, strict_report = _temporary_audit(legacy, rules)
        mutations.append(
            {
                "name": name,
                "rules": rules,
                "old": _old_summary(old_report),
                "strict": strict_report,
                "expected": {"old_accept": True, "strict_accept": False},
            }
        )
    controls: list[dict[str, Any]] = []
    for name in CONTROL_NAMES:
        rules = _control_rules()[name]
        old_report, strict_report = _temporary_audit(legacy, rules)
        controls.append(
            {
                "name": name,
                "rules": rules,
                "old": _old_summary(old_report),
                "strict": strict_report,
                "expected": {"old_accept": True, "strict_accept": True},
            }
        )
    old_real = legacy.audit_repository(REPO)
    strict_real = audit_repository(REPO)
    summary = {
        "heavy_probes": len(_heavy_paths()),
        "snapshot_probes": len(_snapshot_paths()),
        "safe_probes": len(SAFE_PATHS),
        "mutations": len(mutations),
        "old_false_accepts": sum(row["old"]["all_pass"] for row in mutations),
        "strict_rejections": sum(not row["strict"]["all_pass"] for row in mutations),
        "controls": len(controls),
        "strict_control_accepts": sum(row["strict"]["all_pass"] for row in controls),
        "real_strict_pass": strict_real["all_pass"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "source": {
            "legacy_tool": LEGACY_TOOL.name,
            "legacy_tool_sha256": _sha256(LEGACY_TOOL),
            "strict_tool": Path(__file__).name,
            "strict_tool_sha256": _sha256(Path(__file__)),
        },
        "decision": {
            "question": "Is the legacy two-base T15 probe sufficient as the only ignore-policy gate?",
            "alternatives": ["legacy-only", "legacy-plus-matrix"],
            "threshold": "legacy false accepts 8/8; strict rejects 8/8 and accepts 4/4 controls plus the real repository",
        },
        "mutations": mutations,
        "controls": controls,
        "real_repository": {
            "old": _old_summary(old_real),
            "strict": strict_real,
            "expected": {"old_accept": True, "strict_accept": True},
        },
        "summary": summary,
    }


def _no_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise AuditError(f"non-finite JSON number: {value}")


def load_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_object_pairs,
            parse_constant=_reject_constant,
        )
    except AuditError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"unable to read evidence JSON: {type(exc).__name__}") from None


def _validate_row(row: Any, label: str) -> None:
    row = _exact_keys(row, {"name", "rules", "old", "strict", "expected"}, label)
    if not isinstance(row["name"], str) or not row["name"]:
        raise AuditError(f"{label}.name must be a non-empty string")
    if not isinstance(row["rules"], list) or not all(
        isinstance(rule, str) for rule in row["rules"]
    ):
        raise AuditError(f"{label}.rules must be a list of strings")
    old = _exact_keys(
        row["old"],
        {"all_pass", "counts", "heavy_not_ignored", "snapshots_not_ignored", "safe_ignored"},
        f"{label}.old",
    )
    if not isinstance(old["all_pass"], bool):
        raise AuditError(f"{label}.old.all_pass must be boolean")
    if not isinstance(old["counts"], dict) or not all(
        _is_int(value) and value >= 0 for value in old["counts"].values()
    ):
        raise AuditError(f"{label}.old.counts must contain non-negative integers")
    for key in ("heavy_not_ignored", "snapshots_not_ignored", "safe_ignored"):
        if not isinstance(old[key], list) or not all(
            isinstance(item, str) for item in old[key]
        ):
            raise AuditError(f"{label}.old.{key} must be a list of strings")
    validate_report(row["strict"])
    expected = _exact_keys(
        row["expected"], {"old_accept", "strict_accept"}, f"{label}.expected"
    )
    if not all(isinstance(value, bool) for value in expected.values()):
        raise AuditError(f"{label}.expected values must be boolean")
    if old["all_pass"] != expected["old_accept"]:
        raise AuditError(f"{label} legacy result does not match expectation")
    if row["strict"]["all_pass"] != expected["strict_accept"]:
        raise AuditError(f"{label} strict result does not match expectation")


def validate_evidence(evidence: Any) -> bool:
    """Validate the mutation bundle and its predeclared acceptance result."""

    evidence = _exact_keys(
        evidence,
        {
            "schema_version",
            "task_key",
            "source",
            "decision",
            "mutations",
            "controls",
            "real_repository",
            "summary",
        },
        "evidence",
    )
    if evidence["schema_version"] != SCHEMA_VERSION or isinstance(
        evidence["schema_version"], bool
    ):
        raise AuditError("unsupported evidence schema_version")
    if evidence["task_key"] != TASK_KEY:
        raise AuditError("unexpected evidence task_key")
    source = _exact_keys(
        evidence["source"],
        {"legacy_tool", "legacy_tool_sha256", "strict_tool", "strict_tool_sha256"},
        "source",
    )
    if source["legacy_tool"] != LEGACY_TOOL.name or source["strict_tool"] != Path(__file__).name:
        raise AuditError("unexpected source tool identity")
    for key in ("legacy_tool_sha256", "strict_tool_sha256"):
        if not isinstance(source[key], str) or not SHA256_RE.fullmatch(source[key]):
            raise AuditError(f"source.{key} must be a SHA-256 digest")
    if source["legacy_tool_sha256"] != _sha256(LEGACY_TOOL):
        raise AuditError("source.legacy_tool_sha256 does not match the current tool")
    if source["strict_tool_sha256"] != _sha256(Path(__file__)):
        raise AuditError("source.strict_tool_sha256 does not match the current tool")
    decision = _exact_keys(
        evidence["decision"], {"question", "alternatives", "threshold"}, "decision"
    )
    if decision["alternatives"] != ["legacy-only", "legacy-plus-matrix"]:
        raise AuditError("unexpected decision alternatives")
    if not isinstance(decision["question"], str) or not isinstance(
        decision["threshold"], str
    ):
        raise AuditError("decision text fields must be strings")

    mutations = evidence["mutations"]
    controls = evidence["controls"]
    if not isinstance(mutations, list) or tuple(
        row.get("name") for row in mutations if isinstance(row, dict)
    ) != MUTATION_NAMES:
        raise AuditError("mutation rows do not match the predeclared order")
    if not isinstance(controls, list) or tuple(
        row.get("name") for row in controls if isinstance(row, dict)
    ) != CONTROL_NAMES:
        raise AuditError("control rows do not match the predeclared order")
    for row in mutations:
        _validate_row(row, f"mutation:{row['name']}")
    for row in controls:
        _validate_row(row, f"control:{row['name']}")
    real = _exact_keys(
        evidence["real_repository"], {"old", "strict", "expected"}, "real_repository"
    )
    _validate_row(
        {"name": "real_repository", "rules": [], **real}, "real_repository"
    )

    expected_summary = {
        "heavy_probes": len(_heavy_paths()),
        "snapshot_probes": len(_snapshot_paths()),
        "safe_probes": len(SAFE_PATHS),
        "mutations": len(MUTATION_NAMES),
        "old_false_accepts": sum(row["old"]["all_pass"] for row in mutations),
        "strict_rejections": sum(not row["strict"]["all_pass"] for row in mutations),
        "controls": len(CONTROL_NAMES),
        "strict_control_accepts": sum(row["strict"]["all_pass"] for row in controls),
        "real_strict_pass": real["strict"]["all_pass"],
    }
    if evidence["summary"] != expected_summary:
        raise AuditError("summary does not match raw rows")
    required = {
        "heavy_probes": 96,
        "snapshot_probes": 56,
        "safe_probes": 11,
        "mutations": 8,
        "old_false_accepts": 8,
        "strict_rejections": 8,
        "controls": 4,
        "strict_control_accepts": 4,
        "real_strict_pass": True,
    }
    if expected_summary != required:
        raise AuditError("evidence does not meet the predeclared acceptance thresholds")
    return True


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _audit_command(args: argparse.Namespace) -> int:
    report = audit_repository(args.root)
    _write_json(Path(args.output), report)
    print(
        json.dumps(
            {
                "all_pass": report["all_pass"],
                "counts": report["counts"],
                "output": args.output,
            },
            sort_keys=True,
        )
    )
    return 0 if report["all_pass"] else 1


def _experiment_command(args: argparse.Namespace) -> int:
    evidence = run_experiment()
    _write_json(Path(args.output), evidence)
    validate_evidence(evidence)
    print(
        json.dumps(
            {"status": "PASS", "summary": evidence["summary"], "output": args.output},
            sort_keys=True,
        )
    )
    return 0


def _check_command(args: argparse.Namespace) -> int:
    try:
        evidence = load_json(Path(args.evidence))
        validate_evidence(evidence)
    except AuditError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True))
        return 1
    print(
        json.dumps(
            {"status": "PASS", "summary": evidence["summary"]}, sort_keys=True
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="audit one repository")
    audit.add_argument("--root", default=".")
    audit.add_argument("--output", required=True)
    audit.set_defaults(func=_audit_command)

    experiment = subparsers.add_parser(
        "experiment", help="run the predeclared mutation experiment"
    )
    experiment.add_argument("--output", required=True)
    experiment.set_defaults(func=_experiment_command)

    check = subparsers.add_parser("check", help="validate an evidence bundle")
    check.add_argument("evidence")
    check.set_defaults(func=_check_command)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (AuditError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
