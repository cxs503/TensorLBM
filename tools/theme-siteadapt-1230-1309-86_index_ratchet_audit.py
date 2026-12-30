#!/usr/bin/env python3
"""Adversarial audit for the T15 tracked-artifact ratchet index contract.

The original ratchet listed paths with ``git ls-files`` but hashed worktree
files.  These probes stage controlled mutations and then restore or remove the
worktree copy, demonstrating whether the gate audits the content that Git will
actually commit.  The same probes are run against a frozen pre-fix revision and
the current implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable

TASK_KEY = "theme-siteadapt-1230-1309-86"
SCHEMA_VERSION = 1
DEFAULT_BEFORE_REF = "6c226317097e8d0ca1ab058dbb590ab3474c1b70"
RATCHET_REL_PATH = "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip())
    return result.stdout


def _write(root: Path, relative: str, data: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ratchet@example.invalid")
    _git(root, "config", "user.name", "Ratchet Audit")
    _write(root, "src/mod.py", b"x = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")


def _load_from_source(source: bytes, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = f"<{name}>"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def load_before(root: Path, ref: str) -> tuple[types.ModuleType, str]:
    source = _git(root, "show", f"{ref}:{RATCHET_REL_PATH}")
    return _load_from_source(source, "theme_siteadapt_1230_1309_86_before"), hashlib.sha256(source).hexdigest()


def load_after(root: Path) -> tuple[types.ModuleType, str]:
    source = (root / RATCHET_REL_PATH).read_bytes()
    return _load_from_source(source, "theme_siteadapt_1230_1309_86_after"), hashlib.sha256(source).hexdigest()


def _base_heavy_repo(root: Path) -> None:
    _init_repo(root)
    _write(root, "benchmarks/case/field.npz", b"original")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "heavy baseline")


def _setup_heavy(root: Path) -> None:
    _base_heavy_repo(root)


def _setup_init(root: Path) -> None:
    _init_repo(root)


def _setup_small_json(root: Path) -> None:
    _init_repo(root)
    _write(root, "docs/big.json", b"small")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "small baseline")


def _mutate_staged_drift_restored(root: Path) -> None:
    _write(root, "benchmarks/case/field.npz", b"mutated-content")
    _git(root, "add", "benchmarks/case/field.npz")
    _write(root, "benchmarks/case/field.npz", b"original")


def _mutate_staged_new_heavy_missing(root: Path) -> None:
    path = _write(root, "benchmarks/case/new.npz", b"new heavy artifact")
    _git(root, "add", "benchmarks/case/new.npz")
    path.unlink()


def _mutate_staged_symlink_replacement(root: Path) -> None:
    outside = _write(root.parent, "outside-original.bin", b"original")
    heavy = root / "benchmarks/case/field.npz"
    heavy.unlink()
    os.symlink(outside, heavy)
    _git(root, "add", "benchmarks/case/field.npz")


def _mutate_staged_oversize_restored(root: Path) -> None:
    _write(root, "docs/big.json", b"x" * 2048)
    _git(root, "add", "docs/big.json")
    _write(root, "docs/big.json", b"small")


def _mutate_worktree_only_heavy_edit(root: Path) -> None:
    _write(root, "benchmarks/case/field.npz", b"worktree only")


def _mutate_worktree_only_heavy_delete(root: Path) -> None:
    (root / "benchmarks/case/field.npz").unlink()


def _mutate_staged_new_source(root: Path) -> None:
    _write(root, "src/new_module.py", b"y = 2\n")
    _git(root, "add", "src/new_module.py")


def _mutate_clean_index(root: Path) -> None:
    return None


PROBES: tuple[tuple[str, Callable[[Path], None], Callable[[Path], None], str], ...] = (
    (
        "staged_drift_restored_worktree",
        _setup_heavy,
        _mutate_staged_drift_restored,
        "allowlist_drift",
    ),
    (
        "staged_new_heavy_missing_worktree",
        _setup_init,
        _mutate_staged_new_heavy_missing,
        "new_heavy_tracked",
    ),
    (
        "staged_symlink_replacement",
        _setup_heavy,
        _mutate_staged_symlink_replacement,
        "allowlist_drift",
    ),
    (
        "staged_oversize_nonheavy_restored",
        _setup_small_json,
        _mutate_staged_oversize_restored,
        "oversize_tracked",
    ),
)

CONTROLS: tuple[
    tuple[str, Callable[[Path], None], Callable[[Path], None]], ...
] = (
    ("worktree_only_heavy_edit", _setup_heavy, _mutate_worktree_only_heavy_edit),
    ("worktree_only_heavy_delete", _setup_heavy, _mutate_worktree_only_heavy_delete),
    ("staged_new_source", _setup_init, _mutate_staged_new_source),
    ("clean_index", _setup_heavy, _mutate_clean_index),
)


def _audit(module: types.ModuleType, root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    try:
        report = module.audit_repository(root, policy)
        return {
            "all_pass": report["all_pass"],
            "findings": report["findings"],
            "counts": report["counts"],
        }
    except Exception as exc:  # evidence records the production exception type
        return {
            "all_pass": False,
            "findings": [],
            "counts": {},
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def run(root: Path, before_ref: str = DEFAULT_BEFORE_REF) -> dict[str, Any]:
    before, before_hash = load_before(root, before_ref)
    after, after_hash = load_after(root)
    probe_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="index-ratchet-audit-") as tmp:
        base = Path(tmp)
        for name, setup, mutate, expected_kind in PROBES:
            case = base / name
            case.mkdir()
            setup(case)
            policy = before.build_policy(case, max_bytes=1024)
            mutate(case)
            before_result = _audit(before, case, policy)
            after_result = _audit(after, case, policy)
            after_kinds = {item["kind"] for item in after_result["findings"]}
            probe_rows.append(
                {
                    "name": name,
                    "expected_kind": expected_kind,
                    "before": before_result,
                    "after": after_result,
                    "before_false_accept": before_result["all_pass"] is True,
                    "after_expected": (
                        after_result["all_pass"] is False
                        and expected_kind in after_kinds
                        and "error_type" not in after_result
                    ),
                }
            )

        for name, setup, mutate in CONTROLS:
            case = base / name
            case.mkdir()
            setup(case)
            policy = before.build_policy(case, max_bytes=1024)
            mutate(case)
            before_result = _audit(before, case, policy)
            after_result = _audit(after, case, policy)
            control_rows.append(
                {
                    "name": name,
                    "before": before_result,
                    "after": after_result,
                    "after_expected": (
                        after_result["all_pass"] is True
                        and "error_type" not in after_result
                    ),
                }
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "before_ref": before_ref,
        "before_tool": RATCHET_REL_PATH,
        "before_tool_sha256": before_hash,
        "after_tool": RATCHET_REL_PATH,
        "after_tool_sha256": after_hash,
        "probes": probe_rows,
        "controls": control_rows,
        "summary": {
            "probes": len(probe_rows),
            "before_false_accepts": sum(row["before_false_accept"] for row in probe_rows),
            "after_expected": sum(row["after_expected"] for row in probe_rows),
            "controls": len(control_rows),
            "controls_expected": sum(row["after_expected"] for row in control_rows),
        },
    }


def check(path: Path, root: Path, before_ref: str = DEFAULT_BEFORE_REF) -> list[str]:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if evidence.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if evidence.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    if evidence.get("before_ref") != before_ref:
        errors.append("before_ref mismatch")
    _, before_hash = load_before(root, before_ref)
    _, after_hash = load_after(root)
    if evidence.get("before_tool_sha256") != before_hash:
        errors.append("before tool hash mismatch")
    if evidence.get("after_tool_sha256") != after_hash:
        errors.append("after tool hash mismatch")
    probes = evidence.get("probes")
    controls = evidence.get("controls")
    if not isinstance(probes, list) or len(probes) != len(PROBES):
        errors.append("probe count mismatch")
    else:
        for row, (name, _, _, expected_kind) in zip(probes, PROBES):
            if row.get("name") != name or row.get("expected_kind") != expected_kind:
                errors.append(f"probe identity mismatch: {name}")
            if row.get("before_false_accept") is not True:
                errors.append(f"before false-accept not reproduced: {name}")
            if row.get("after_expected") is not True:
                errors.append(f"after expectation failed: {name}")
    if not isinstance(controls, list) or len(controls) != len(CONTROLS):
        errors.append("control count mismatch")
    else:
        for row, (name, _, _) in zip(controls, CONTROLS):
            if row.get("name") != name:
                errors.append(f"control identity mismatch: {name}")
            if row.get("after_expected") is not True:
                errors.append(f"control expectation failed: {name}")
    expected_summary = {
        "probes": len(PROBES),
        "before_false_accepts": len(PROBES),
        "after_expected": len(PROBES),
        "controls": len(CONTROLS),
        "controls_expected": len(CONTROLS),
    }
    if evidence.get("summary") != expected_summary:
        errors.append("summary mismatch")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--before-ref", default=DEFAULT_BEFORE_REF)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.check is not None:
        errors = check(args.check, root, args.before_ref)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("index ratchet evidence: PASS")
        return 0
    evidence = run(root, args.before_ref)
    text = json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(json.dumps(evidence["summary"], sort_keys=True))
    return 0 if all(row["after_expected"] for row in evidence["probes"] + evidence["controls"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
