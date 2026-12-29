#!/usr/bin/env python3
"""Audit Git staging hygiene for heavy generated artifacts and snapshots.

The audit uses Git itself as the ignore-pattern oracle.  It checks synthetic
paths so the result does not depend on large files being present in the
worktree, and records a hash of the tracked-file inventory for before/after
comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

TASK_KEY = "theme-siteadapt-1229-2301-90"
SCHEMA_VERSION = 1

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

HEAVY_BASES = ("benchmarks/generated", "docs/generated")
HEAVY_PATHS = tuple(
    f"{base}/heavy_{index}{suffix}"
    for suffix in HEAVY_SUFFIXES
    for index, base in enumerate(HEAVY_BASES)
)

SNAPSHOT_PATHS = tuple(
    f"{base}/{name}/state.json"
    for name in SNAPSHOT_DIRS
    for base in HEAVY_BASES
)

SAFE_PATHS = (
    "src/tensorlbm/theme_siteadapt_1229_2301_90_example.py",
    "tests/test_theme_siteadapt_1229_2301_90_gitignore_audit.py",
    "tools/theme-siteadapt-1229-2301-90_gitignore_audit.py",
    "docs/theme-siteadapt-1229-2301-90_gitignore_audit.md",
    "docs/theme-siteadapt-1229-2301-90_evidence.json",
    "benchmarks/theme-siteadapt-1229-2301-90/results.json",
    "benchmarks/theme-siteadapt-1229-2301-90/config.yaml",
    "benchmarks/theme-siteadapt-1229-2301-90/plot.png",
    "benchmarks/theme-siteadapt-1229-2301-90/table.csv",
    "benchmarks/theme-siteadapt-1229-2301-90/README.md",
    "examples/theme-siteadapt-1229-2301-90/run.py",
    "development/audit/snapshot/docs/theme_siteadapt_1229_2301_90_note.md",
)


def _git(
    root: Path, *args: str, input_bytes: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def ignored_paths(root: Path, paths: Iterable[str]) -> set[str]:
    """Return the subset of *paths* ignored by Git, including tracked paths."""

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
        raise RuntimeError(f"git check-ignore failed: {message}")
    return {
        item.decode("utf-8")
        for item in result.stdout.split(b"\0")
        if item
    }


def tracked_inventory(root: Path) -> tuple[list[str], str]:
    """Return tracked paths and a stable SHA-256 of Git's NUL inventory."""

    result = _git(root, "ls-files", "-z")
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git ls-files failed: {message}")
    paths = [
        item.decode("utf-8")
        for item in result.stdout.split(b"\0")
        if item
    ]
    return paths, hashlib.sha256(result.stdout).hexdigest()


def audit_repository(root: Path) -> dict[str, object]:
    """Audit the repository ignore policy and return a JSON-safe report."""

    root = root.resolve()
    heavy_ignored = ignored_paths(root, HEAVY_PATHS)
    snapshot_ignored = ignored_paths(root, SNAPSHOT_PATHS)
    safe_ignored = ignored_paths(root, SAFE_PATHS)
    tracked, tracked_sha256 = tracked_inventory(root)

    heavy_not_ignored = sorted(set(HEAVY_PATHS) - heavy_ignored)
    snapshot_not_ignored = sorted(set(SNAPSHOT_PATHS) - snapshot_ignored)
    tracked_heavy_sample = [
        path
        for path in tracked
        if Path(path).suffix.lower() in HEAVY_SUFFIXES
    ][:8]

    all_pass = (
        not heavy_not_ignored
        and not snapshot_not_ignored
        and not safe_ignored
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "all_pass": all_pass,
        "counts": {
            "heavy_suffixes": len(HEAVY_SUFFIXES),
            "heavy_paths": len(HEAVY_PATHS),
            "heavy_ignored": len(heavy_ignored),
            "snapshot_dirs": len(SNAPSHOT_DIRS),
            "snapshot_paths": len(SNAPSHOT_PATHS),
            "snapshot_ignored": len(snapshot_ignored),
            "safe_paths": len(SAFE_PATHS),
            "safe_ignored": len(safe_ignored),
        },
        "heavy": {
            "suffixes": list(HEAVY_SUFFIXES),
            "ignored": sorted(heavy_ignored),
            "not_ignored": heavy_not_ignored,
        },
        "snapshots": {
            "dirs": list(SNAPSHOT_DIRS),
            "ignored": sorted(snapshot_ignored),
            "not_ignored": snapshot_not_ignored,
        },
        "safe": {
            "paths": list(SAFE_PATHS),
            "ignored": sorted(safe_ignored),
        },
        "tracked": {
            "count": len(tracked),
            "sha256": tracked_sha256,
            "heavy_sample": tracked_heavy_sample,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = audit_repository(args.root)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
