#!/usr/bin/env python3
"""Independently verify a Docker-context audit with Git's ignore engine.

Docker and Git differ for unanchored patterns: a Docker pattern without a slash
is rooted at the context root, while an unanchored Git pattern matches at every
depth.  This verifier rewrites only that distinction, delegates ordered
negation/glob/parent matching to ``git check-ignore --no-index``, and compares
the resulting inventory with an audit report.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

CONTROL_FILES = {".dockerignore", "Dockerfile"}


class VerificationError(ValueError):
    pass


def _dockerignore_to_gitignore(lines: Iterable[str]) -> str:
    converted: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            converted.append(line)
            continue
        negation = stripped.startswith("!")
        body = stripped[1:] if negation else stripped
        if body.startswith(("\\!", "\\#")):
            body = body[1:]
        body = body.strip("/")
        if not body or body == ".":
            continue
        if "/" not in body:
            body = "/" + body
        converted.append(("!" if negation else "") + body)
    return "\n".join(converted) + "\n"


def _inventory(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stack = [root]
    while stack:
        directory = stack.pop()
        with os.scandir(directory) as scan:
            entries = sorted(scan, key=lambda item: item.name)
        for entry in entries:
            path = Path(entry.path)
            rel = path.relative_to(root).as_posix()
            info = entry.stat(follow_symlinks=False)
            if entry.is_symlink():
                kind = "symlink"
            elif entry.is_dir(follow_symlinks=False):
                stack.append(path)
                continue
            elif entry.is_file(follow_symlinks=False):
                kind = "file"
            else:
                kind = "special"
            rows.append({"path": rel, "size_bytes": int(info.st_size), "kind": kind})
    rows.sort(key=lambda item: item["path"])
    return rows


def _git_ignored(root: Path, paths: list[str]) -> set[str]:
    if not paths:
        return set()
    payload = ("\0".join(paths) + "\0").encode("utf-8")
    completed = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        cwd=root,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode not in (0, 1):
        raise VerificationError(
            f"git check-ignore failed with exit code {completed.returncode}"
        )
    return {item.decode("utf-8") for item in completed.stdout.split(b"\0") if item}


def verify(
    root: str | os.PathLike[str],
    report: dict[str, Any],
    *,
    exclude_paths: Iterable[str] = (),
    dockerignore_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    root_path = Path(root)
    if not root_path.is_dir():
        raise VerificationError("context root is not a directory")
    if not isinstance(report, dict) or not isinstance(report.get("files"), list):
        raise VerificationError("report files are missing")
    dockerignore = (
        Path(dockerignore_path) if dockerignore_path is not None else root_path / ".dockerignore"
    )
    if not dockerignore.is_file():
        raise VerificationError("context root has no .dockerignore")
    exclude_roots = tuple(sorted(set(exclude_paths)))
    inventory = [
        item
        for item in _inventory(root_path)
        if not any(
            item["path"] == root or item["path"].startswith(root + "/")
            for root in exclude_roots
        )
    ]
    with tempfile.TemporaryDirectory(prefix="context-ignore-") as temp:
        temp_root = Path(temp)
        subprocess.run(
            ["git", "init", "-q", str(temp_root)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        (temp_root / ".gitignore").write_text(
            _dockerignore_to_gitignore(dockerignore.read_text(encoding="utf-8").splitlines()),
            encoding="utf-8",
        )
        ignored = _git_ignored(temp_root, [item["path"] for item in inventory])

    expected: list[dict[str, Any]] = []
    for item in inventory:
        control = item["path"] in CONTROL_FILES
        expected.append(
            {
                **item,
                "control": control,
                "included": control or item["path"] not in ignored,
            }
        )
    actual = report["files"]
    mismatches: list[dict[str, Any]] = []
    actual_by_path = {item.get("path"): item for item in actual if isinstance(item, dict)}
    expected_by_path = {item["path"]: item for item in expected}
    for path in sorted(set(actual_by_path) | set(expected_by_path)):
        if actual_by_path.get(path) != expected_by_path.get(path):
            mismatches.append(
                {
                    "path": path,
                    "actual": actual_by_path.get(path),
                    "expected": expected_by_path.get(path),
                }
            )
    counts = {
        "total_entries": len(expected),
        "included_entries": sum(item["included"] for item in expected),
        "excluded_entries": sum(not item["included"] for item in expected),
        "included_bytes": sum(item["size_bytes"] for item in expected if item["included"]),
        "excluded_bytes": sum(item["size_bytes"] for item in expected if not item["included"]),
    }
    reported_counts = report.get("counts", {})
    for key, value in counts.items():
        if reported_counts.get(key) != value:
            mismatches.append({"count": key, "actual": reported_counts.get(key), "expected": value})
    return {
        "schema_version": 1,
        "method": "git-check-ignore-no-index-with-docker-root-anchoring",
        "pass": not mismatches,
        "counts": counts,
        "mismatches": mismatches[:100],
        "mismatch_count": len(mismatches),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dockerignore", help="alternate .dockerignore rules file")
    parser.add_argument("--exclude-path", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        result = verify(
            args.root,
            report,
            exclude_paths=args.exclude_path,
            dockerignore_path=args.dockerignore,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (VerificationError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
