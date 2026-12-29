#!/usr/bin/env python3
"""Generic artifact pack/unpack helper for remote job outputs.

Collects only a ``work`` directory, records a manifest (relative path, size,
md5), skips files above a size limit and symlinks, optionally emits a delta
against a baseline manifest, and verifies content on unpack without ever
writing a partially-validated destination tree.

Usage:
    python tools/..._artifact_pack.py pack work out.tar.gz --json
    python tools/..._artifact_pack.py unpack out.tar.gz dest --json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA = 1
DEFAULT_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB
MANIFEST_NAME = "manifest.json"
_CHUNK = 1 << 20


class ArtifactHygieneError(Exception):
    """Base error for artifact pack/unpack failures."""


class PathTraversalError(ArtifactHygieneError):
    """Raised when a member path escapes the destination root."""


class IntegrityError(ArtifactHygieneError):
    """Raised when unpacked content does not match the manifest md5."""


class ManifestError(ArtifactHygieneError):
    """Raised when a manifest is malformed or missing."""


def md5_file(path: str, chunk: int = _CHUNK) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _safe_relpath(path: str) -> str:
    """Normalize a relative member path and reject anything that escapes."""

    if not isinstance(path, str) or not path:
        raise PathTraversalError(f"invalid member path: {path!r}")
    if "\\" in path:
        raise PathTraversalError(f"backslash in member path: {path!r}")
    if path.startswith("/") or os.path.isabs(path):
        raise PathTraversalError(f"absolute member path rejected: {path!r}")
    if len(path) >= 2 and path[1] == ":":
        raise PathTraversalError(f"drive prefix in member path: {path!r}")
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise PathTraversalError(f"parent traversal in member path: {path!r}")
    if not parts:
        raise PathTraversalError(f"empty member path: {path!r}")
    return "/".join(parts)


def collect_files(
    root: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    baseline: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Walk ``root`` and return (entries, skipped, unchanged_count).

    Entries are sorted by relative path. Symlinks, files larger than
    ``max_bytes`` and special files are skipped with a reason. When a
    ``baseline`` mapping ``path -> md5`` is given, files whose md5 matches are
    counted as unchanged and omitted from the entries list (delta mode).
    """

    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise ArtifactHygieneError(f"not a directory: {root}")

    entries: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    unchanged = 0

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames + dirnames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if os.path.islink(full):
                skipped.append({"path": rel, "reason": "symlink"})
                continue
            if os.path.isdir(full):
                continue
            if not os.path.isfile(full):
                skipped.append({"path": rel, "reason": "special_file"})
                continue
            size = os.path.getsize(full)
            if size > max_bytes:
                skipped.append(
                    {"path": rel, "size": size, "reason": "too_large", "limit": max_bytes}
                )
                continue
            digest = md5_file(full)
            if baseline is not None and baseline.get(rel) == digest:
                unchanged += 1
                continue
            entries.append({"path": rel, "size": size, "md5": digest})

    entries.sort(key=lambda e: e["path"])
    skipped.sort(key=lambda e: e["path"])
    return entries, skipped, unchanged


def build_manifest(
    entries: List[Dict[str, Any]],
    skipped: List[Dict[str, Any]],
    max_bytes: int,
) -> Dict[str, Any]:
    manifest = {
        "schema": SCHEMA,
        "max_bytes": int(max_bytes),
        "files": sorted(entries, key=lambda e: e["path"]),
        "skipped": sorted(skipped, key=lambda e: e["path"]),
        "total_bytes": int(sum(e["size"] for e in entries)),
        "file_count": len(entries),
    }
    manifest["manifest_sha256"] = manifest_sha256(manifest)
    return manifest


def manifest_sha256(manifest: Dict[str, Any]) -> str:
    """Canonical hash over a manifest, ignoring any existing hash field."""

    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _open_deterministic_tar(out_path: str):
    """Open a tar (optionally gzip) writer with fixed mtime/ownership metadata."""

    if out_path.endswith((".gz", ".tgz")):
        raw = open(out_path, "wb")
        gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
        tf = tarfile.open(fileobj=gz, mode="w")
        return tf, gz, raw
    tf = tarfile.open(out_path, mode="w")
    return tf, None, None


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mtime = 0
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def pack(
    work_dir: str,
    out_path: str,
    manifest_path: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    baseline: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Pack ``work_dir`` into ``out_path`` and write a manifest next to it."""

    entries, skipped, unchanged = collect_files(work_dir, max_bytes=max_bytes, baseline=baseline)
    manifest = build_manifest(entries, skipped, max_bytes)
    manifest_bytes = (
        json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    ).encode("utf-8")

    tf, gz, raw = _open_deterministic_tar(out_path)
    try:
        for entry in manifest["files"]:
            src = os.path.join(work_dir, *entry["path"].split("/"))
            with open(src, "rb") as fh:
                tf.addfile(_tarinfo(entry["path"], entry["size"]), fh)
        tf.addfile(_tarinfo(MANIFEST_NAME, len(manifest_bytes)), io.BytesIO(manifest_bytes))
    finally:
        tf.close()
        if gz is not None:
            gz.close()
        if raw is not None:
            raw.close()

    if manifest_path is None:
        manifest_path = out_path + "." + MANIFEST_NAME
    with open(manifest_path, "wb") as fh:
        fh.write(manifest_bytes)

    return {
        "archive": os.path.abspath(out_path),
        "manifest": os.path.abspath(manifest_path),
        "files": manifest["file_count"],
        "bytes": manifest["total_bytes"],
        "skipped": len(manifest["skipped"]),
        "unchanged": unchanged,
        "manifest_sha256": manifest["manifest_sha256"],
    }


def _load_manifest(path: Optional[str], tar_path: str) -> Dict[str, Any]:
    if path:
        with open(path, "rb") as fh:
            raw = fh.read()
    else:
        try:
            with tarfile.open(tar_path, mode="r:*") as tf:
                member = tf.getmember(MANIFEST_NAME)
                fh = tf.extractfile(member)
                if fh is None:
                    raise ManifestError("manifest member is not a regular file")
                raw = fh.read()
        except KeyError as exc:
            raise ManifestError(f"no {MANIFEST_NAME} inside archive") from exc
        except OSError as exc:
            raise ArtifactHygieneError(f"cannot read archive: {type(exc).__name__}") from exc
        except tarfile.TarError as exc:
            raise ArtifactHygieneError(f"invalid archive: {type(exc).__name__}") from exc
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ManifestError(f"unparseable manifest: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ManifestError("manifest missing files list")
    if manifest.get("manifest_sha256") and manifest_sha256(manifest) != manifest["manifest_sha256"]:
        raise ManifestError("manifest hash mismatch")
    return manifest


def unpack(
    tar_path: str,
    dest: str,
    manifest_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify and extract an artifact archive into ``dest``.

    Validation is two-pass: every listed member is hashed before anything is
    written, so a corrupt archive never leaves a partial destination tree.
    """

    manifest = _load_manifest(manifest_path, tar_path)
    expected: Dict[str, Dict[str, Any]] = {}
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ManifestError("malformed manifest entry")
        rel = _safe_relpath(entry.get("path", ""))
        expected[rel] = entry

    # Pass 1: verify member paths and md5 without touching the destination.
    seen = set()
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            name = _safe_relpath(member.name)
            if name == MANIFEST_NAME:
                continue
            if member.isdir():
                continue
            if not member.isfile():
                raise ArtifactHygieneError(f"non-regular archive member: {name}")
            if name not in expected:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                raise ArtifactHygieneError(f"cannot read archive member: {name}")
            h = hashlib.md5()
            for chunk in iter(lambda: fh.read(_CHUNK), b""):
                h.update(chunk)
            if h.hexdigest() != expected[name]["md5"]:
                raise IntegrityError(f"md5 mismatch for {name}")
            seen.add(name)

    missing = sorted(set(expected) - seen)
    if missing:
        raise IntegrityError(f"archive missing {len(missing)} manifest member(s): {missing[:3]}")

    # Pass 2: extract verified content.
    dest = os.path.abspath(dest)
    os.makedirs(dest, exist_ok=True)
    written = 0
    total = 0
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            name = _safe_relpath(member.name)
            if name == MANIFEST_NAME or member.isdir() or name not in expected:
                continue
            target = os.path.join(dest, *name.split("/"))
            target_abs = os.path.abspath(target)
            if os.path.commonpath([dest, target_abs]) != dest:
                raise PathTraversalError(f"member escapes destination: {name}")
            os.makedirs(os.path.dirname(target_abs), exist_ok=True)
            fh = tf.extractfile(member)
            if fh is None:
                raise ArtifactHygieneError(f"cannot read archive member: {name}")
            with open(target_abs, "wb") as out:
                for chunk in iter(lambda: fh.read(_CHUNK), b""):
                    out.write(chunk)
            written += 1
            total += os.path.getsize(target_abs)

    return {
        "dest": dest,
        "files": written,
        "bytes": total,
        "manifest_sha256": manifest_sha256(manifest),
    }


def _read_baseline(path: str) -> Dict[str, str]:
    with open(path, "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, list):
        raise ManifestError("baseline manifest missing files list")
    return {e["path"]: e["md5"] for e in files}


def _cmd_pack(args: argparse.Namespace) -> Dict[str, Any]:
    baseline = _read_baseline(args.baseline) if args.baseline else None
    return pack(
        args.work_dir,
        args.archive,
        manifest_path=args.manifest,
        max_bytes=args.max_bytes,
        baseline=baseline,
    )


def _cmd_unpack(args: argparse.Namespace) -> Dict[str, Any]:
    return unpack(args.archive, args.dest, manifest_path=args.manifest)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack")
    p_pack.add_argument("work_dir")
    p_pack.add_argument("archive")
    p_pack.add_argument("--manifest", default=None)
    p_pack.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    p_pack.add_argument("--baseline", default=None)
    p_pack.add_argument("--json", action="store_true")
    p_pack.set_defaults(func=_cmd_pack)

    p_unpack = sub.add_parser("unpack")
    p_unpack.add_argument("archive")
    p_unpack.add_argument("dest")
    p_unpack.add_argument("--manifest", default=None)
    p_unpack.add_argument("--json", action="store_true")
    p_unpack.set_defaults(func=_cmd_unpack)

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = args.func(args)
    except ArtifactHygieneError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        for key, value in result.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
