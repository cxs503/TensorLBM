#!/usr/bin/env python3
"""Deterministic archive-snapshot race cases for the artifact unpacker.

The script injects real path replacements into the production unpack call.  It
can record the pre-fix failure mode and, after remediation, verify that every
case fails closed while ordinary tar/tar.gz round trips remain byte-exact.

Usage:
    python tools/theme-siteadapt-1229-2353-26_archive_snapshot_guard.py --out evidence.json
    python tools/theme-siteadapt-1229-2353-26_archive_snapshot_guard.py --check evidence.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Any

TASK_KEY = "theme-siteadapt-1229-2353-26"
REPO = Path(__file__).resolve().parents[1]
PACK_TOOL = REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"
AUDITOR_TOOL = REPO / "tools" / "theme-siteadapt-1229-1835-83_artifact_contract_audit.py"
PAYLOAD = b"verified-payload"
EVIL_PAYLOAD = b"EVIL-unverified-payload"
SENTINEL = b"KEEP"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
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


def _manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode()


def _make_race_case(root: Path, ap) -> tuple[Path, Path, Path, Path]:
    work = root / "work"
    _write(work / "payload.bin", PAYLOAD)
    archive = root / "artifact.tar"
    packed = ap.pack(str(work), str(archive))
    external = Path(packed["manifest"])

    manifest = json.loads(external.read_text(encoding="utf-8"))
    evil_manifest = copy.deepcopy(manifest)
    for entry in evil_manifest["files"]:
        if entry["path"] == "payload.bin":
            entry["md5"] = hashlib.md5(EVIL_PAYLOAD).hexdigest()
            entry["size"] = len(EVIL_PAYLOAD)
    evil_manifest["total_bytes"] = sum(e["size"] for e in evil_manifest["files"])
    evil_manifest["manifest_sha256"] = ap.manifest_sha256(evil_manifest)
    evil_manifest_path = root / "evil-manifest.json"
    _write(evil_manifest_path, _manifest_bytes(evil_manifest))

    evil_archive = root / "evil.tar"
    with tarfile.open(evil_archive, "w") as handle:
        for entry in evil_manifest["files"]:
            data = EVIL_PAYLOAD if entry["path"] == "payload.bin" else b""
            info = tarfile.TarInfo(entry["path"])
            info.size = len(data)
            info.mtime = 0
            handle.addfile(info, io.BytesIO(data))
        raw = _manifest_bytes(evil_manifest)
        info = tarfile.TarInfo("manifest.json")
        info.size = len(raw)
        info.mtime = 0
        handle.addfile(info, io.BytesIO(raw))
    return archive, external, evil_archive, evil_manifest_path


def _replace_with_archive(archive: Path, replacement: Path, *, symlink: bool) -> None:
    if symlink:
        link = archive.with_name(archive.name + ".race-link")
        os.symlink(replacement, link)
        os.replace(link, archive)
    else:
        os.replace(replacement, archive)


def _run_race(root: Path, ap, name: str, *, strict: bool, symlink: bool, coordinated: bool) -> dict[str, Any]:
    archive, external, evil_archive, evil_manifest = _make_race_case(root, ap)
    dest = root / "dest"
    _write(dest / "sentinel.txt", SENTINEL)
    injection = {"called": False, "hook": None, "path_reads": None}
    original_validate = getattr(ap, "_validate_strict_contract", None)
    original_verify = getattr(ap, "_verify_archive_snapshot", None)
    original_tar_open = tarfile.open

    def swap() -> None:
        injection["called"] = True
        _replace_with_archive(archive, evil_archive, symlink=symlink)
        if coordinated:
            os.replace(evil_manifest, external)

    try:
        if coordinated:
            if original_validate is None:
                raise RuntimeError("strict validation hook is unavailable")

            def validate_then_swap(*args, **kwargs):
                result = original_validate(*args, **kwargs)
                injection["hook"] = "strict_validate"
                swap()
                return result

            ap._validate_strict_contract = validate_then_swap
        elif original_verify is not None:
            def verify_with_swap(*args, **kwargs):
                injection["hook"] = "verify_snapshot"
                swap()
                return original_verify(*args, **kwargs)

            ap._verify_archive_snapshot = verify_with_swap
        else:
            # Pre-fix fallback: replace the path immediately before the extraction
            # pass reopens it.  With an external manifest the read-open counts are
            # 2 for legacy mode and 3 for strict mode.
            reads = 0
            target_reads = 3 if strict else 2

            def open_with_swap(path, *args, **kwargs):
                nonlocal reads
                mode = kwargs.get("mode", args[0] if args else "r")
                if isinstance(path, (str, os.PathLike)) and os.fspath(path) == str(archive) and mode == "r:*":
                    reads += 1
                    if reads == target_reads:
                        injection["hook"] = "tarfile_open"
                        swap()
                return original_tar_open(path, *args, **kwargs)

            injection["path_reads"] = 0
            tarfile.open = open_with_swap

            def counting_open(path, *args, **kwargs):
                result = open_with_swap(path, *args, **kwargs)
                injection["path_reads"] = reads
                return result

            tarfile.open = counting_open

        error_type = None
        error_code = None
        error_message = None
        summary = None
        try:
            summary = ap.unpack(
                str(archive),
                str(dest),
                manifest_path=str(external),
                strict=strict,
            )
        except Exception as exc:  # evidence records the production exception type
            error_type = type(exc).__name__
            error_code = getattr(exc, "code", None)
            error_message = str(exc)
    finally:
        ap._validate_strict_contract = original_validate
        if original_verify is not None:
            ap._verify_archive_snapshot = original_verify
        elif hasattr(ap, "_verify_archive_snapshot"):
            del ap._verify_archive_snapshot
        tarfile.open = original_tar_open

    tree = _tree(dest)
    evil_extracted = any(EVIL_PAYLOAD in data for data in tree.values())
    destination_unchanged = tree == {"sentinel.txt": SENTINEL}
    if error_type is not None:
        status = "REJECTED"
    elif evil_extracted:
        status = "UNSAFE_ACCEPT"
    else:
        status = "SAFE_ACCEPT"
    return {
        "name": name,
        "strict": strict,
        "symlink_swap": symlink,
        "coordinated_manifest_swap": coordinated,
        "injection": injection,
        "status": status,
        "error_type": error_type,
        "error_code": error_code,
        "error_message": error_message,
        "evil_extracted": evil_extracted,
        "destination_unchanged": destination_unchanged,
        "destination_files": sorted(tree),
        "summary": summary,
    }


def _run_valid_roundtrips(root: Path, ap) -> list[dict[str, Any]]:
    rows = []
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
                    "manifest_sha256": summary["manifest_sha256"],
                    "packed_files": packed["files"],
                }
            )
    return rows


def run(label: str) -> dict[str, Any]:
    ap = _load("archive_snapshot_pack_tool", PACK_TOOL)
    with tempfile.TemporaryDirectory(prefix="artifact-snapshot-") as tmp:
        root = Path(tmp)
        races = [
            _run_race(root / "legacy", ap, "legacy_swap_after_verify", strict=False, symlink=False, coordinated=False),
            _run_race(root / "strict", ap, "strict_swap_after_verify", strict=True, symlink=False, coordinated=False),
            _run_race(root / "symlink", ap, "strict_symlink_swap_after_verify", strict=True, symlink=True, coordinated=False),
            _run_race(root / "coordinated", ap, "strict_coordinated_swap_after_audit", strict=True, symlink=False, coordinated=True),
        ]
        valid = _run_valid_roundtrips(root / "valid", ap)
    return {
        "schema": 1,
        "task_key": TASK_KEY,
        "label": label,
        "tool": PACK_TOOL.name,
        "tool_sha256": _sha256(PACK_TOOL),
        "auditor": AUDITOR_TOOL.name,
        "auditor_sha256": _sha256(AUDITOR_TOOL),
        "races": races,
        "valid_roundtrips": valid,
        "summary": {
            "race_cases": len(races),
            "rejected": sum(row["status"] == "REJECTED" for row in races),
            "unsafe_accepts": sum(row["status"] == "UNSAFE_ACCEPT" for row in races),
            "evil_extractions": sum(row["evil_extracted"] for row in races),
            "destination_preserved": sum(row["destination_unchanged"] for row in races),
            "valid_roundtrips_passed": sum(row["status"] == "PASS" for row in valid),
        },
    }


def check(path: Path) -> int:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if evidence.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    if evidence.get("tool_sha256") != _sha256(PACK_TOOL):
        errors.append("tool hash does not match current worktree")
    if evidence.get("auditor_sha256") != _sha256(AUDITOR_TOOL):
        errors.append("auditor hash does not match current worktree")
    for row in evidence.get("races", []):
        if row.get("status") != "REJECTED":
            errors.append(f"{row.get('name')}: status={row.get('status')}")
        if row.get("error_type") != "ArchiveChangedError":
            errors.append(f"{row.get('name')}: error_type={row.get('error_type')}")
        if row.get("evil_extracted") is not False:
            errors.append(f"{row.get('name')}: unverified bytes extracted")
        if row.get("destination_unchanged") is not True:
            errors.append(f"{row.get('name')}: destination changed")
        if row.get("injection", {}).get("called") is not True:
            errors.append(f"{row.get('name')}: injection did not run")
    for row in evidence.get("valid_roundtrips", []):
        if row.get("status") != "PASS":
            errors.append(f"valid round trip failed: {row.get('suffix')}/{row.get('kind')}")
    result = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "summary": evidence.get("summary"),
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if not errors else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--label", default="fixed")
    args = parser.parse_args(argv)
    if bool(args.out) == bool(args.check):
        parser.error("choose exactly one of --out or --check")
    if args.check:
        return check(args.check)
    evidence = run(args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "WROTE", "out": str(args.out), "summary": evidence["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
