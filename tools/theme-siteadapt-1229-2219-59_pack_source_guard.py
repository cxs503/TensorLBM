#!/usr/bin/env python3
"""Deterministic fault-injection evidence for artifact source snapshot consistency.

The three cases mutate a real source tree between collection and archiving,
while a source file is open for archiving, or by replacing a source file with a
symbolic link.  No synthetic archive bytes are substituted for the production
packer: each case calls the production ``pack`` function and inspects what it
actually wrote.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
from typing import Any

_TOOL = Path(__file__).with_name("theme-siteadapt-1229-1538-54_artifact_pack.py")
_ORIGINAL = b"original-source"
_MUTATED = b"mutated--source"
_OUTSIDE = b"outside--secret"


def _load_tool():
    spec = importlib.util.spec_from_file_location("artifact_pack_source_guard", _TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load artifact packer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _archive_victim(archive: Path) -> tuple[bytes | None, dict[str, Any] | None]:
    try:
        with tarfile.open(archive, mode="r:*") as tf:
            manifest_member = tf.getmember("manifest.json")
            manifest_handle = tf.extractfile(manifest_member)
            victim_handle = tf.extractfile("victim.bin")
            if manifest_handle is None or victim_handle is None:
                return None, None
            manifest = json.loads(manifest_handle.read().decode("utf-8"))
            entry = next(item for item in manifest["files"] if item["path"] == "victim.bin")
            return victim_handle.read(), entry
    except (OSError, KeyError, StopIteration, tarfile.TarError, ValueError):
        return None, None


def _run_case(ap, case: str, root: Path) -> dict[str, Any]:
    work = root / case / "work"
    work.mkdir(parents=True)
    victim = work / "victim.bin"
    victim.write_bytes(_ORIGINAL)
    (work / "keep.bin").write_bytes(b"keep")

    archive = root / case / "out.tar"
    manifest = root / case / "out.tar.manifest.json"
    old_archive = b"old-archive-sentinel"
    old_manifest = b"old-manifest-sentinel"
    archive.write_bytes(old_archive)
    manifest.write_bytes(old_manifest)

    original_collect = ap.collect_files
    original_tarinfo = ap._tarinfo

    def collect_then_mutate(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        victim.write_bytes(_MUTATED)
        return result

    def collect_then_symlink(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        outside = root / case / "outside.bin"
        outside.write_bytes(_OUTSIDE)
        victim.unlink()
        victim.symlink_to(outside)
        return result

    def tarinfo_then_mutate(name: str, size: int):
        if name == "victim.bin":
            victim.write_bytes(_MUTATED)
        return original_tarinfo(name, size)

    pack_error: str | None = None
    pack_message = ""
    try:
        if case == "mutate_after_collect":
            ap.collect_files = collect_then_mutate
        elif case == "mutate_during_copy":
            ap._tarinfo = tarinfo_then_mutate
        elif case == "symlink_swap_after_collect":
            ap.collect_files = collect_then_symlink
        else:
            raise ValueError(case)
        ap.pack(str(work), str(archive))
    except Exception as exc:  # evidence records the production failure type
        pack_error = type(exc).__name__
        pack_message = str(exc)
    finally:
        ap.collect_files = original_collect
        ap._tarinfo = original_tarinfo

    archived, entry = _archive_victim(archive)
    consistent = None
    if archived is not None and entry is not None:
        consistent = (
            len(archived) == entry["size"] and _md5(archived) == entry["md5"]
        )
    temp_leaks = sorted(
        path.name
        for path in archive.parent.iterdir()
        if path.name.startswith(".artifact-pack-")
    )
    return {
        "case": case,
        "pack_error": pack_error,
        "pack_message": pack_message,
        "archive_manifest_consistent": consistent,
        "archived_victim_equals_mutated": archived == _MUTATED,
        "outside_bytes_archived": archived == _OUTSIDE,
        "old_archive_unchanged": archive.read_bytes() == old_archive,
        "old_manifest_unchanged": manifest.read_bytes() == old_manifest,
        "temp_leaks": temp_leaks,
    }


def run(out_path: Path) -> dict[str, Any]:
    ap = _load_tool()
    cases = []
    with tempfile.TemporaryDirectory(prefix="artifact-source-guard-") as tmp:
        root = Path(tmp)
        for case in (
            "mutate_after_collect",
            "mutate_during_copy",
            "symlink_swap_after_collect",
        ):
            cases.append(_run_case(ap, case, root))
    return {
        "schema": 1,
        "tool": _TOOL.name,
        "cases": cases,
        "summary": {
            "cases": len(cases),
            "fail_closed": sum(row["pack_error"] is not None for row in cases),
            "old_outputs_preserved": sum(
                row["old_archive_unchanged"] and row["old_manifest_unchanged"]
                for row in cases
            ),
            "outside_bytes_archived": sum(
                row["outside_bytes_archived"] for row in cases
            ),
        },
    }


def check(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["cases"]
    assert len(rows) == 3
    assert data["summary"]["fail_closed"] == 3
    assert data["summary"]["old_outputs_preserved"] == 3
    assert data["summary"]["outside_bytes_archived"] == 0
    expected_errors = {
        "mutate_after_collect": "SourceChangedError",
        "mutate_during_copy": "SourceChangedError",
        "symlink_swap_after_collect": "PathTraversalError",
    }
    for row in rows:
        assert row["pack_error"] == expected_errors[row["case"]], row
        assert row["archive_manifest_consistent"] is not True, row
        assert row["old_archive_unchanged"] is True, row
        assert row["old_manifest_unchanged"] is True, row
        assert row["outside_bytes_archived"] is False, row
        assert row["temp_leaks"] == [], row


def _markdown(data: dict[str, Any]) -> str:
    lines = [
        "# Artifact source snapshot consistency evidence",
        "",
        "| case | pack error | old outputs preserved | outside bytes archived | temp leaks |",
        "|---|---|---:|---:|---:|",
    ]
    for row in data["cases"]:
        preserved = row["old_archive_unchanged"] and row["old_manifest_unchanged"]
        lines.append(
            f"| {row['case']} | {row['pack_error'] or 'none'} | "
            f"{'yes' if preserved else 'no'} | "
            f"{'yes' if row['outside_bytes_archived'] else 'no'} | "
            f"{len(row['temp_leaks'])} |"
        )
    lines.extend(
        [
            "",
            f"Fail-closed cases: {data['summary']['fail_closed']}/{data['summary']['cases']}.",
            "Old archive/manifest pairs preserved: "
            f"{data['summary']['old_outputs_preserved']}/{data['summary']['cases']}.",
            "The baseline file records the pre-fix behavior; "
            "the results file records the fixed behavior.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check is not None:
        check(args.check)
        print(f"PASS {args.check}")
        return 0
    if args.out is None:
        parser.error("--out is required unless --check is used")
    data = run(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(_markdown(data), encoding="utf-8")
    print(json.dumps(data["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
