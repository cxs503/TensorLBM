#!/usr/bin/env python3
"""Generic artifact pack/unpack helper for remote job outputs.

Collects only a ``work`` directory, records a manifest (relative path, size,
md5), skips files above a size limit and symlinks, optionally emits a delta
against a baseline manifest, verifies source stability while packing, and
verifies content on unpack without ever writing a partially-validated
destination tree.

Usage:
    python tools/..._artifact_pack.py pack work out.tar.gz --json
    python tools/..._artifact_pack.py unpack out.tar.gz dest --json
    python tools/..._artifact_pack.py unpack out.tar.gz dest --strict-contract --json
"""

from __future__ import annotations

import argparse
import errno
import gzip
import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA = 1
DEFAULT_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB
MANIFEST_NAME = "manifest.json"
_CHUNK = 1 << 20
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_HAS_SAFE_DIR_FD = (
    hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and os.open in getattr(os, "supports_dir_fd", set())
)


class ArtifactHygieneError(Exception):
    """Base error for artifact pack/unpack failures."""


class PathTraversalError(ArtifactHygieneError):
    """Raised when a member path escapes the destination root."""


class IntegrityError(ArtifactHygieneError):
    """Raised when unpacked content does not match the manifest md5."""


class SourceChangedError(ArtifactHygieneError):
    """Raised when a source file changes while it is being collected or packed."""


class ArchiveChangedError(ArtifactHygieneError):
    """Raised when an archive path no longer identifies the verified snapshot."""


class ManifestError(ArtifactHygieneError):
    """Raised when a manifest is malformed or missing."""


class OutputPathError(ArtifactHygieneError):
    """Raised when a pack output would be written inside the source tree."""


class BaselineManifestError(ManifestError):
    """Raised when a delta baseline violates the manifest contract."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class StrictContractError(ArtifactHygieneError):
    """Raised when opt-in strict manifest/archive validation fails."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


_STRICT_AUDITOR = None


def _load_strict_auditor():
    """Load the independent schema-1 contract auditor next to this tool."""

    global _STRICT_AUDITOR
    if _STRICT_AUDITOR is None:
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "theme-siteadapt-1229-1835-83_artifact_contract_audit.py",
        )
        try:
            spec = importlib.util.spec_from_file_location(
                "_tensorlbm_artifact_contract_audit", path
            )
            if spec is None or spec.loader is None:
                raise ImportError("cannot create module spec")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:
            raise ArtifactHygieneError(
                f"cannot load strict contract auditor: {type(exc).__name__}"
            ) from exc
        _STRICT_AUDITOR = module
    return _STRICT_AUDITOR


def _validate_strict_contract(archive_file, manifest_path: Optional[str]) -> None:
    auditor = _load_strict_auditor()
    try:
        auditor.audit_archive_fileobj(archive_file, manifest_path)
    except auditor.ContractError as exc:
        raise StrictContractError(exc.code, exc.message) from exc


def _open_archive_snapshot(tar_path: str, *, strict: bool):
    """Open one archive snapshot and retain its identity for later checks."""

    try:
        fd = os.open(
            tar_path,
            os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0),
        )
    except OSError as exc:
        message = f"cannot open archive: {type(exc).__name__}"
        if strict:
            raise StrictContractError("invalid_archive", message) from exc
        raise ArtifactHygieneError(message) from exc
    try:
        opened_stat = os.fstat(fd)
        if not stat.S_ISREG(opened_stat.st_mode):
            message = "archive is not a regular file"
            if strict:
                raise StrictContractError("invalid_archive", message)
            raise ArtifactHygieneError(message)
        return os.fdopen(fd, "rb"), opened_stat
    except Exception:
        os.close(fd)
        raise


def _stat_identity(value) -> Tuple[int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        getattr(value, "st_mtime_ns", int(value.st_mtime * 1_000_000_000)),
        getattr(value, "st_ctime_ns", int(value.st_ctime * 1_000_000_000)),
    )


def _assert_archive_snapshot(tar_path: str, opened_stat) -> None:
    """Fail closed if the path no longer names the opened archive inode."""

    try:
        current = os.stat(tar_path)
    except OSError as exc:
        raise ArchiveChangedError(
            f"archive path changed after verification: {type(exc).__name__}"
        ) from exc
    if not stat.S_ISREG(current.st_mode) or _stat_identity(current) != _stat_identity(opened_stat):
        raise ArchiveChangedError("archive path changed after verification")


def _assert_open_archive_snapshot(archive_file, opened_stat) -> None:
    """Fail closed if an open private snapshot changed during verification."""

    if _stat_identity(os.fstat(archive_file.fileno())) != _stat_identity(opened_stat):
        raise ArchiveChangedError("private archive snapshot changed during verification")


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


def _hash_stream(fh) -> Tuple[str, int]:
    digest = hashlib.md5()
    size = 0
    while True:
        chunk = fh.read(_CHUNK)
        if not chunk:
            break
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _open_source_fd(root: str, rel: str) -> int:
    """Open a collected source file without following symbolic links.

    The directory-descriptor path walks every component with ``O_NOFOLLOW``.
    This closes the race where a collected regular file or one of its parents
    is replaced by a symlink before ``pack`` reopens it.
    """

    rel = _safe_relpath(rel)
    if _HAS_SAFE_DIR_FD:
        try:
            parent_fd = os.open(root, _DIR_FLAGS)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PathTraversalError("source root symlink rejected") from exc
            raise ArtifactHygieneError(
                f"cannot open source root: {type(exc).__name__}"
            ) from exc
        try:
            parts = rel.split("/")
            for part in parts[:-1]:
                next_fd = os.open(part, _DIR_FLAGS, dir_fd=parent_fd)
                os.close(parent_fd)
                parent_fd = next_fd
            file_fd = os.open(
                parts[-1],
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
                dir_fd=parent_fd,
            )
        except OSError as exc:
            os.close(parent_fd)
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PathTraversalError(f"source symlink rejected: {rel}") from exc
            raise ArtifactHygieneError(
                f"cannot open source file {rel}: {type(exc).__name__}"
            ) from exc
        os.close(parent_fd)
    else:
        if os.path.islink(root):
            raise PathTraversalError("source root symlink rejected")
        root_real = os.path.realpath(root)
        current = root
        for part in rel.split("/"):
            current = os.path.join(current, part)
            if os.path.islink(current):
                raise PathTraversalError(f"source symlink rejected: {rel}")
        target_real = os.path.realpath(current)
        if os.path.commonpath([root_real, target_real]) != root_real:
            raise PathTraversalError(f"source escapes root: {rel}")
        try:
            file_fd = os.open(
                current,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
            )
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise PathTraversalError(f"source symlink rejected: {rel}") from exc
            raise ArtifactHygieneError(
                f"cannot open source file {rel}: {type(exc).__name__}"
            ) from exc

    st = os.fstat(file_fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(file_fd)
        raise ArtifactHygieneError(f"source is not a regular file: {rel}")
    return file_fd


class _HashingReader:
    """File-like wrapper used by tarfile to hash exactly the archived bytes."""

    def __init__(self, fh):
        self._fh = fh
        self.digest = hashlib.md5()
        self.size = 0

    def read(self, size: int = -1) -> bytes:
        data = self._fh.read(size)
        self.digest.update(data)
        self.size += len(data)
        return data


def _backup_existing(path: str) -> Optional[str]:
    """Create a same-directory recovery link/copy for an existing output."""

    if not os.path.lexists(path):
        return None
    directory = os.path.dirname(path) or "."
    fd, backup = tempfile.mkstemp(prefix=".artifact-pack-backup-", dir=directory)
    os.close(fd)
    os.unlink(backup)
    try:
        try:
            os.link(path, backup, follow_symlinks=False)
        except (OSError, AttributeError, NotImplementedError):
            shutil.copy2(path, backup, follow_symlinks=False)
    except Exception:
        try:
            os.unlink(backup)
        except FileNotFoundError:
            pass
        raise
    return backup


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


def _open_dir_nofollow(path: str, *, dir_fd: int | None = None) -> int:
    """Open a directory without following a final-component symlink."""

    try:
        return os.open(path, _DIR_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise PathTraversalError(f"destination symlink rejected: {path}") from exc
        raise ArtifactHygieneError(
            f"cannot open destination directory {path}: {type(exc).__name__}"
        ) from exc


def _preflight_destination_posix(dest: str, paths: list[str]) -> int:
    """Reject existing symlinks before extraction and return an open root fd."""

    root_fd = _open_dir_nofollow(dest)
    try:
        for rel in paths:
            fd = os.dup(root_fd)
            try:
                parts = rel.split("/")
                missing_parent = False
                for part in parts[:-1]:
                    try:
                        st = os.stat(part, dir_fd=fd, follow_symlinks=False)
                    except FileNotFoundError:
                        missing_parent = True
                        break
                    if stat.S_ISLNK(st.st_mode):
                        raise PathTraversalError(f"destination symlink rejected: {rel}")
                    if not stat.S_ISDIR(st.st_mode):
                        raise ArtifactHygieneError(
                            f"destination parent is not a directory: {rel}"
                        )
                    next_fd = _open_dir_nofollow(part, dir_fd=fd)
                    os.close(fd)
                    fd = next_fd
                if missing_parent:
                    continue
                try:
                    st = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    raise PathTraversalError(f"destination symlink rejected: {rel}")
                if not stat.S_ISREG(st.st_mode):
                    raise ArtifactHygieneError(
                        f"destination target is not a regular file: {rel}"
                    )
            finally:
                os.close(fd)
    except Exception:
        os.close(root_fd)
        raise
    return root_fd


def _preflight_destination_portable(dest: str, paths: list[str]) -> None:
    """Fallback for platforms without dir-fd/no-follow directory opens."""

    if os.path.islink(dest):
        raise PathTraversalError(f"destination symlink rejected: {dest}")
    for rel in paths:
        current = dest
        for part in rel.split("/"):
            current = os.path.join(current, part)
            if os.path.islink(current):
                raise PathTraversalError(f"destination symlink rejected: {rel}")


def _prepare_destination(
    dest: str, expected: dict[str, dict[str, Any]]
) -> tuple[str, int | None]:
    dest = os.path.abspath(dest)
    try:
        os.makedirs(dest, exist_ok=True)
    except OSError as exc:
        raise ArtifactHygieneError(
            f"cannot create destination {dest}: {type(exc).__name__}"
        ) from exc
    paths = sorted(expected)
    if _HAS_SAFE_DIR_FD:
        return dest, _preflight_destination_posix(dest, paths)
    _preflight_destination_portable(dest, paths)
    return dest, None


def _extract_member_posix(
    tf: tarfile.TarFile, member: tarfile.TarInfo, rel: str, root_fd: int
) -> None:
    """Extract one member through dir fds, never following destination links."""

    parts = rel.split("/")
    parent_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, 0o755, dir_fd=parent_fd)
            except FileExistsError:
                pass
            next_fd = _open_dir_nofollow(part, dir_fd=parent_fd)
            os.close(parent_fd)
            parent_fd = next_fd

        name = parts[-1]
        try:
            st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISLNK(st.st_mode):
                raise PathTraversalError(f"destination symlink rejected: {rel}")
            if not stat.S_ISREG(st.st_mode):
                raise ArtifactHygieneError(
                    f"destination target is not a regular file: {rel}"
                )
            # Unlink first so an existing hard link cannot mutate another file.
            os.unlink(name, dir_fd=parent_fd)

        fh = tf.extractfile(member)
        if fh is None:
            raise ArtifactHygieneError(f"cannot read archive member: {rel}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        try:
            out_fd = os.open(name, flags, 0o644, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PathTraversalError(f"destination symlink rejected: {rel}") from exc
            raise
        try:
            with os.fdopen(out_fd, "wb") as out:
                for chunk in iter(lambda: fh.read(_CHUNK), b""):
                    out.write(chunk)
        except Exception:
            try:
                os.unlink(name, dir_fd=parent_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(parent_fd)


def _extract_member_portable(
    tf: tarfile.TarFile, member: tarfile.TarInfo, rel: str, dest: str
) -> None:
    """Portable fallback with link checks and realpath containment."""

    target = os.path.join(dest, *rel.split("/"))
    dest_real = os.path.realpath(dest)
    target_real = os.path.realpath(target)
    if os.path.commonpath([dest_real, target_real]) != dest_real:
        raise PathTraversalError(f"member escapes destination: {rel}")
    current = dest
    for part in rel.split("/")[:-1]:
        current = os.path.join(current, part)
        if os.path.islink(current):
            raise PathTraversalError(f"destination symlink rejected: {rel}")
        os.makedirs(current, exist_ok=True)
    if os.path.islink(target):
        raise PathTraversalError(f"destination symlink rejected: {rel}")
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactHygieneError(f"destination target is not a regular file: {rel}")
        os.unlink(target)
    fh = tf.extractfile(member)
    if fh is None:
        raise ArtifactHygieneError(f"cannot read archive member: {rel}")
    with open(target, "xb") as out:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            out.write(chunk)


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
    Files are opened without following symlinks and their size is checked
    again after hashing, so a changing source fails closed during collection.
    """

    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    root = os.path.abspath(root)
    if os.path.islink(root):
        raise PathTraversalError("source root symlink rejected")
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
            file_fd = _open_source_fd(root, rel)
            with os.fdopen(file_fd, "rb") as fh:
                st = os.fstat(fh.fileno())
                size = st.st_size
                if size > max_bytes:
                    skipped.append(
                        {"path": rel, "size": size, "reason": "too_large", "limit": max_bytes}
                    )
                    continue
                digest, hashed_size = _hash_stream(fh)
            if hashed_size != size:
                raise SourceChangedError(
                    f"source changed while collecting {rel}: size {size} -> {hashed_size}"
                )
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


def _assert_outputs_outside_source(
    work_dir: str, out_path: str, manifest_path: str
) -> None:
    """Reject outputs whose resolved paths are the source tree or below it."""

    source = os.path.realpath(work_dir)
    archive = os.path.realpath(out_path)
    manifest = os.path.realpath(manifest_path)
    if archive == manifest:
        raise OutputPathError(
            "archive and manifest outputs must resolve to different paths"
        )
    for label, path, resolved in (
        ("archive", out_path, archive),
        ("manifest", manifest_path, manifest),
    ):
        try:
            inside = os.path.commonpath([source, resolved]) == source
        except ValueError:
            inside = False
        if inside:
            raise OutputPathError(
                f"{label} output must be outside the source tree: {path}"
            )


def pack(
    work_dir: str,
    out_path: str,
    manifest_path: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    baseline: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Pack ``work_dir`` into ``out_path`` and write a manifest next to it.

    Archive and manifest outputs must resolve outside ``work_dir`` and to
    distinct paths. Collection and archiving are separate reads. Every archived
    byte is therefore hashed again and checked against the collected size and
    MD5.
    Outputs are built under temporary names and published only after all
    source checks pass.  Existing outputs are backed up so a failed second
    publish rolls the archive back instead of leaving a mixed pair.
    """

    work_dir = os.path.abspath(work_dir)
    out_path = os.path.abspath(out_path)
    if manifest_path is None:
        manifest_path = out_path + "." + MANIFEST_NAME
    else:
        manifest_path = os.path.abspath(manifest_path)
    _assert_outputs_outside_source(work_dir, out_path, manifest_path)

    entries, skipped, unchanged = collect_files(work_dir, max_bytes=max_bytes, baseline=baseline)
    manifest = build_manifest(entries, skipped, max_bytes)
    manifest_bytes = (
        json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    ).encode("utf-8")

    archive_dir = os.path.dirname(out_path) or "."
    manifest_dir = os.path.dirname(manifest_path) or "."
    archive_suffix = ".tar.gz" if out_path.endswith((".gz", ".tgz")) else ".tar"
    archive_fd, tmp_archive = tempfile.mkstemp(
        prefix=".artifact-pack-", suffix=archive_suffix, dir=archive_dir
    )
    os.close(archive_fd)
    tmp_manifest: Optional[str] = None
    try:
        tf, gz, raw = _open_deterministic_tar(tmp_archive)
        try:
            for entry in manifest["files"]:
                rel = entry["path"]
                file_fd = _open_source_fd(work_dir, rel)
                with os.fdopen(file_fd, "rb") as fh:
                    st = os.fstat(fh.fileno())
                    if st.st_size != entry["size"]:
                        raise SourceChangedError(
                            f"source changed before packing {rel}: "
                            f"size {entry['size']} -> {st.st_size}"
                        )
                    reader = _HashingReader(fh)
                    try:
                        tf.addfile(_tarinfo(rel, entry["size"]), reader)
                    except OSError:
                        if reader.size != entry["size"]:
                            raise SourceChangedError(
                                f"source changed while packing {rel}: archived "
                                f"{reader.size} of {entry['size']} bytes"
                            ) from None
                        raise
                    if reader.size != entry["size"] or reader.digest.hexdigest() != entry["md5"]:
                        raise SourceChangedError(
                            f"source changed while packing {rel}: archived "
                            f"{reader.size} bytes with md5 {reader.digest.hexdigest()}"
                        )
                    if os.fstat(fh.fileno()).st_size != entry["size"]:
                        raise SourceChangedError(
                            f"source changed while packing {rel}: size changed after read"
                        )
            tf.addfile(_tarinfo(MANIFEST_NAME, len(manifest_bytes)), io.BytesIO(manifest_bytes))
        finally:
            tf.close()
            if gz is not None:
                gz.close()
            if raw is not None:
                raw.close()

        manifest_fd, tmp_manifest = tempfile.mkstemp(
            prefix=".artifact-pack-", suffix=".manifest.json", dir=manifest_dir
        )
        with os.fdopen(manifest_fd, "wb") as fh:
            fh.write(manifest_bytes)

        backup_archive: Optional[str] = None
        backup_manifest: Optional[str] = None
        archive_published = False
        try:
            backup_archive = _backup_existing(out_path)
            backup_manifest = _backup_existing(manifest_path)
            os.replace(tmp_archive, out_path)
            tmp_archive = ""
            archive_published = True
            os.replace(tmp_manifest, manifest_path)
            tmp_manifest = ""
        except Exception:
            if archive_published:
                if backup_archive:
                    recovery = backup_archive
                    backup_archive = ""
                    os.replace(recovery, out_path)
                else:
                    os.unlink(out_path)
            raise
        finally:
            for path in (tmp_archive, tmp_manifest, backup_archive, backup_manifest):
                if path:
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass
    finally:
        for path in (tmp_archive, tmp_manifest):
            if path:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass

    return {
        "archive": out_path,
        "manifest": manifest_path,
        "files": manifest["file_count"],
        "bytes": manifest["total_bytes"],
        "skipped": len(manifest["skipped"]),
        "unchanged": unchanged,
        "manifest_sha256": manifest["manifest_sha256"],
    }


def _load_manifest(path: Optional[str], archive_file) -> Dict[str, Any]:
    if path:
        with open(path, "rb") as fh:
            raw = fh.read()
    else:
        try:
            archive_file.seek(0)
            with tarfile.open(fileobj=archive_file, mode="r:*") as tf:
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


def _verify_archive_members(
    archive_file,
    expected: Dict[str, Dict[str, Any]],
) -> None:
    """Verify every expected member in an open archive file object."""

    seen = set()
    archive_file.seek(0)
    with tarfile.open(fileobj=archive_file, mode="r:*") as tf:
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


def _verify_archive_snapshot(
    tar_path: str,
    archive_file,
    expected: Dict[str, Dict[str, Any]],
    opened_stat,
) -> None:
    """Verify every expected member, then confirm the path still names it."""

    _verify_archive_members(archive_file, expected)
    _assert_archive_snapshot(tar_path, opened_stat)


def _copy_verified_snapshot(
    archive_file,
    expected: Dict[str, Dict[str, Any]],
) -> Any:
    """Copy to an unnamed private file and re-verify that exact copy."""

    snapshot_file = tempfile.TemporaryFile(mode="w+b")
    try:
        archive_file.seek(0)
        shutil.copyfileobj(archive_file, snapshot_file, _CHUNK)
        snapshot_file.flush()
        opened_stat = os.fstat(snapshot_file.fileno())
        snapshot_file.seek(0)
        _verify_archive_members(snapshot_file, expected)
        _assert_open_archive_snapshot(snapshot_file, opened_stat)
        snapshot_file.seek(0)
        return snapshot_file
    except Exception:
        snapshot_file.close()
        raise


def unpack(
    tar_path: str,
    dest: str,
    manifest_path: Optional[str] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Verify and extract an artifact archive into ``dest``.

    Validation is two-pass: every listed member is hashed before anything is
    written, so a corrupt archive never leaves a partial destination tree.
    ``strict=True`` first enforces the complete schema-1 manifest/archive
    contract through the independent auditor; the default preserves legacy
    behavior for existing callers.  After verification, a private snapshot is
    copied and re-verified before extraction so later same-inode writes cannot
    change the bytes that are written to the destination.
    """

    tar_path = os.path.abspath(tar_path)
    archive_file, opened_stat = _open_archive_snapshot(tar_path, strict=strict)
    try:
        if strict:
            _validate_strict_contract(archive_file, manifest_path)
            # The strict auditor already compared any external manifest with the
            # embedded one.  Read the embedded copy from the same snapshot so a
            # later external-manifest replacement cannot change verification.
            manifest = _load_manifest(None, archive_file)
        else:
            manifest = _load_manifest(manifest_path, archive_file)
        expected: Dict[str, Dict[str, Any]] = {}
        for entry in manifest["files"]:
            if not isinstance(entry, dict):
                raise ManifestError("malformed manifest entry")
            rel = _safe_relpath(entry.get("path", ""))
            expected[rel] = entry

        _verify_archive_snapshot(tar_path, archive_file, expected, opened_stat)
        snapshot_file = _copy_verified_snapshot(archive_file, expected)

        try:
            # Pass 2: extract verified content. Preflight every destination path
            # before writing so an existing symlink cannot cause a partial extraction.
            dest, root_fd = _prepare_destination(dest, expected)
            written = 0
            total = 0
            try:
                snapshot_file.seek(0)
                with tarfile.open(fileobj=snapshot_file, mode="r:*") as tf:
                    for member in tf.getmembers():
                        name = _safe_relpath(member.name)
                        if name == MANIFEST_NAME or member.isdir() or name not in expected:
                            continue
                        if root_fd is None:
                            _extract_member_portable(tf, member, name, dest)
                        else:
                            _extract_member_posix(tf, member, name, root_fd)
                        written += 1
                        total += member.size
            finally:
                if root_fd is not None:
                    os.close(root_fd)

            return {
                "dest": dest,
                "files": written,
                "bytes": total,
                "manifest_sha256": manifest_sha256(manifest),
            }
        finally:
            snapshot_file.close()
    finally:
        archive_file.close()


def _read_baseline(path: str) -> Dict[str, str]:
    """Load a delta baseline only after full schema-1 contract validation.

    A baseline controls which current files are omitted from a delta archive.
    Ignoring its self-hash or path constraints can therefore silently drop a
    changed artifact.  Reuse the independent strict auditor so baseline reads
    and strict unpack share one fail-closed manifest contract.
    """

    auditor = _load_strict_auditor()
    try:
        raw = auditor._read_capped(path, auditor.DEFAULT_MAX_MANIFEST_BYTES)
        manifest = auditor._parse_json(raw, source="baseline manifest")
        summary = auditor.validate_manifest(manifest)
    except auditor.ContractError as exc:
        raise BaselineManifestError(exc.code, exc.message) from exc
    return {name: entry["md5"] for name, entry in summary["files"].items()}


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
    return unpack(
        args.archive,
        args.dest,
        manifest_path=args.manifest,
        strict=args.strict_contract,
    )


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
    p_unpack.add_argument(
        "--strict-contract",
        action="store_true",
        help="enforce the complete schema-1 manifest/archive contract before extraction",
    )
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
