#!/usr/bin/env python3
"""Reproduce and guard same-inode archive tampering between verify and extract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACK_TOOL = ROOT / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"
TASK_KEY = "theme-siteadapt-1230-0055-49"
SCHEMA_VERSION = 1
PAYLOAD_BYTES = 2 * 1024 * 1024
SENTINEL = b"destination-sentinel\n"


def _load_pack_tool():
    spec = importlib.util.spec_from_file_location("same_inode_pack_tool", PACK_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load artifact pack tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _payloads() -> tuple[bytes, bytes]:
    pattern = bytes(range(256))
    original = pattern * (PAYLOAD_BYTES // len(pattern))
    evil = bytes(reversed(range(256))) * (PAYLOAD_BYTES // len(pattern))
    return original, evil


def _tamper_in_place(archive: Path, original: bytes, evil: bytes) -> None:
    raw = archive.read_bytes()
    marker = original[:256]
    offset = raw.find(marker)
    if offset < 0:
        raise RuntimeError("payload marker not found in archive")
    with archive.open("r+b") as handle:
        handle.seek(offset)
        handle.write(evil)
    if archive.read_bytes()[offset : offset + len(original)] != evil:
        raise RuntimeError("in-place tamper did not persist")


def _make_archive(root: Path, ap, original: bytes) -> Path:
    work = root / "work"
    work.mkdir(parents=True)
    _write(work / "payload.bin", original)
    archive = root / "artifact.tar"
    ap.pack(str(work), str(archive))
    return archive


def _run_race(
    root: Path,
    ap,
    name: str,
    original: bytes,
    evil: bytes,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    archive = _make_archive(root, ap, original)
    dest = root / "dest"
    _write(dest / "sentinel.txt", SENTINEL)
    injection = {"called": False, "hook": None}
    if name == "after_verify":
        original_verify = ap._verify_archive_snapshot

        def verify_then_tamper(*args, **kwargs):
            result = original_verify(*args, **kwargs)
            if not injection["called"]:
                injection["called"] = True
                injection["hook"] = "after_verify"
                _tamper_in_place(archive, original, evil)
            return result

        ap._verify_archive_snapshot = verify_then_tamper
        restore = lambda: setattr(ap, "_verify_archive_snapshot", original_verify)
    elif name == "before_destination":
        original_prepare = ap._prepare_destination

        def prepare_then_tamper(*args, **kwargs):
            if not injection["called"]:
                injection["called"] = True
                injection["hook"] = "before_destination"
                _tamper_in_place(archive, original, evil)
            return original_prepare(*args, **kwargs)

        ap._prepare_destination = prepare_then_tamper
        restore = lambda: setattr(ap, "_prepare_destination", original_prepare)
    else:
        raise ValueError(name)

    error_type = None
    error_message = None
    summary = None
    try:
        try:
            summary = ap.unpack(str(archive), str(dest), strict=strict)
        except Exception as exc:
            error_type = type(exc).__name__
            error_message = str(exc)
    finally:
        restore()

    payload_path = dest / "payload.bin"
    extracted = payload_path.read_bytes() if payload_path.exists() else None
    if extracted is None:
        unverified_bytes = 0
    else:
        unverified_bytes = sum(a != b for a, b in zip(extracted, original))
        unverified_bytes += abs(len(extracted) - len(original))
    tree = _tree(dest)
    return {
        "name": name,
        "strict": strict,
        "status": "REJECTED" if error_type is not None else "ACCEPTED",
        "error_type": error_type,
        "error_message": error_message,
        "injection": injection,
        "extracted_bytes": None if extracted is None else len(extracted),
        "extracted_sha256": None if extracted is None else hashlib.sha256(extracted).hexdigest(),
        "original_extracted": extracted == original,
        "evil_extracted": extracted == evil,
        "unverified_bytes": unverified_bytes,
        "destination_preserved": tree == {"sentinel.txt": SENTINEL},
        "summary": summary,
    }


def _run_valid_roundtrips(root: Path, ap) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for suffix in (".tar", ".tar.gz"):
        for kind in ("empty", "single", "nested_unicode"):
            case = root / f"{kind}{suffix}"
            work = case / "work"
            work.mkdir(parents=True)
            if kind == "single":
                _write(work / "a.bin", bytes(range(256)))
            elif kind == "nested_unicode":
                _write(work / "nested" / "empty.dat", b"")
                _write(work / "nested" / "unicode-λ.txt", "verified-λ".encode())
            archive = case / ("artifact" + suffix)
            packed = ap.pack(str(work), str(archive))
            dest = case / "dest"
            summary = ap.unpack(str(archive), str(dest), strict=True)
            rows.append(
                {
                    "suffix": suffix,
                    "kind": kind,
                    "status": "PASS" if _tree(dest) == _tree(work) else "FAIL",
                    "files": summary["files"],
                    "bytes": summary["bytes"],
                    "packed_files": packed["files"],
                }
            )
    return rows


def run(label: str) -> dict[str, Any]:
    ap = _load_pack_tool()
    original, evil = _payloads()
    with tempfile.TemporaryDirectory(prefix="same-inode-guard-") as temporary:
        root = Path(temporary)
        races = [
            _run_race(root / "after_verify", ap, "after_verify", original, evil),
            _run_race(root / "before_destination", ap, "before_destination", original, evil),
        ]
        valid = _run_valid_roundtrips(root / "valid", ap)
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "label": label,
        "tool": PACK_TOOL.name,
        "tool_sha256": _sha256(PACK_TOOL),
        "script_sha256": _sha256(Path(__file__)),
        "payload_bytes": PAYLOAD_BYTES,
        "races": races,
        "valid_roundtrips": valid,
        "summary": {
            "race_cases": len(races),
            "rejected": sum(row["status"] == "REJECTED" for row in races),
            "accepted": sum(row["status"] == "ACCEPTED" for row in races),
            "unsafe_accepts": sum(row["evil_extracted"] for row in races),
            "unverified_bytes": sum(row["unverified_bytes"] for row in races),
            "destination_preserved": sum(row["destination_preserved"] for row in races),
            "valid_roundtrips_passed": sum(row["status"] == "PASS" for row in valid),
        },
    }


def check(path: Path) -> dict[str, Any]:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if evidence.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if evidence.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    if evidence.get("label") != "fixed":
        errors.append("label must be fixed")
    if evidence.get("tool_sha256") != _sha256(PACK_TOOL):
        errors.append("tool hash does not match current worktree")
    if evidence.get("script_sha256") != _sha256(Path(__file__)):
        errors.append("script hash does not match current worktree")
    if evidence.get("payload_bytes") != PAYLOAD_BYTES:
        errors.append("payload size mismatch")
    races = evidence.get("races", [])
    if [row.get("name") for row in races] != ["after_verify", "before_destination"]:
        errors.append("race order mismatch")
    for row in races:
        if row.get("strict") is not True:
            errors.append(f"{row.get('name')}: fixed evidence must use strict mode")
        if row.get("injection", {}).get("called") is not True:
            errors.append(f"{row.get('name')}: injection did not run")
        if row.get("unverified_bytes") != 0:
            errors.append(f"{row.get('name')}: unverified bytes were extracted")
    if races:
        after = races[0]
        before = races[1]
        if after.get("status") != "REJECTED" or after.get("error_type") != "IntegrityError":
            errors.append("after_verify must fail closed with IntegrityError")
        if after.get("destination_preserved") is not True:
            errors.append("after_verify changed the destination")
        if before.get("status") != "ACCEPTED" or before.get("original_extracted") is not True:
            errors.append("before_destination must extract the original verified bytes")
        if before.get("evil_extracted") is not False:
            errors.append("before_destination extracted tampered bytes")
    valid = evidence.get("valid_roundtrips", [])
    if len(valid) != 6 or any(row.get("status") != "PASS" for row in valid):
        errors.append("valid round trips must all pass")
    expected_summary = {
        "race_cases": len(races),
        "rejected": sum(row.get("status") == "REJECTED" for row in races),
        "accepted": sum(row.get("status") == "ACCEPTED" for row in races),
        "unsafe_accepts": sum(row.get("evil_extracted") is True for row in races),
        "unverified_bytes": sum(row.get("unverified_bytes", 0) for row in races),
        "destination_preserved": sum(row.get("destination_preserved") is True for row in races),
        "valid_roundtrips_passed": sum(row.get("status") == "PASS" for row in valid),
    }
    if evidence.get("summary") != expected_summary:
        errors.append("summary mismatch")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "summary": expected_summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--label", default="fixed")
    args = parser.parse_args(argv)
    if bool(args.out) == bool(args.check):
        parser.error("choose exactly one of --out or --check")
    if args.check is not None:
        result = check(args.check)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] == "PASS" else 2
    evidence = run(args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "WROTE", "out": str(args.out), "summary": evidence["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
